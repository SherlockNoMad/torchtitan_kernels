# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Freeze a torchtitan ``local_compile`` region into a kernel's ``generated/``.

For each specialization in ``<kernel package>/dump.py``, this compiles the
region through torchtitan's ``local_compile`` (so with the region's own
torch.compile options), runs its forward and backward once, and captures
Inductor's output: the forward and backward wrapper code, its Triton kernels,
and the launch config Inductor picked for each kernel. It writes them as one
standalone module per specialization, checks the frozen region bitwise against
the compiled one on the same inputs, and records the target and file hashes in
``manifest.json``.

Usage, on the GPU the kernel is for::

    python -m torchtitan_kernels.gpu.inductor.dump_local_compile torchtitan_kernels.gpu.inductor.swiglu

``dump.py`` defines ``LOCAL_COMPILE_REGION`` (the region name), ``KERNEL_OVERRIDE``
(the torchtitan ``@kernel_override`` name the kernel replaces),
``INDUCTOR_CONFIG`` (Inductor config applied while compiling),
``SPECIALIZATIONS`` (name -> kwargs), ``make_primals(**kwargs)`` (the region's
tensor inputs, in Inductor's forward order), ``call_region(primals)`` (runs the
compiled region), and ``call_eager(primals)`` (runs the eager reference). The
kernel package's ``NUMERICS.is_bitwise`` claim is checked here too.
"""

import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
import os
import pprint
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

import torchtitan
import triton
from torch._inductor.codecache import PyCodeCache
from torch._inductor.runtime.triton_heuristics import CachingAutotuner
from torch._inductor.utils import run_and_get_code
from torchtitan.distributed.local_compile import LocalCompileConfig

_ALLOWED_CALLS = {
    "assert_size_stride",
    "assert_size_stride_grouped",
    "empty_strided_cuda",
    "reinterpret_tensor",
}


class _Unsupported(Exception):
    pass


def _load_dump_recipe(package_dir: Path) -> ModuleType:
    # Load by path: importing the package would load its (possibly stale)
    # generated modules.
    spec = importlib.util.spec_from_file_location(
        "_dump_recipe", package_dir / "dump.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _new_autotuners(known: set[int]) -> dict[str, CachingAutotuner]:
    """Kernels loaded since ``known`` was taken, by their ``def`` source."""
    found = {}
    for module in PyCodeCache.modules:
        if id(module) in known:
            continue
        for obj in vars(module).values():
            if isinstance(obj, CachingAutotuner):
                found[obj.fn.src.strip()] = obj
    return found


def _launch_config(autotuner: CachingAutotuner) -> dict[str, Any]:
    if len(autotuner.launchers) != 1:
        raise _Unsupported(
            f"{autotuner.fn.__name__}: {len(autotuner.launchers)} launchers"
        )
    config = autotuner.launchers[0].config
    meta = autotuner.triton_meta
    if meta.get("constants") or getattr(config, "num_ctas", 1) != 1:
        raise _Unsupported(f"{autotuner.fn.__name__}: constants or num_ctas")
    options = {
        "enable_fp_fusion": meta.get("enable_fp_fusion", True),
        "launch_pdl": meta.get("launch_pdl", False),
    }
    if meta.get("disable_ftz", False):
        options["enable_reflect_ftz"] = False
    if getattr(config, "maxnreg", None) is not None:
        options["maxnreg"] = config.maxnreg
    return {
        "grid": autotuner.inductor_meta["grid_type"],
        "num_warps": config.num_warps,
        "num_stages": config.num_stages,
        "options": options,
        "constexprs": dict(config.kwargs),
    }


class _CallRewriter(ast.NodeTransformer):
    """Strip device pinning and stream plumbing from Inductor's ``call``.

    Inductor pins device 0 and passes raw stream handles; frozen kernels launch
    on the current device and stream instead.
    """

    def visit_With(self, node: ast.With) -> Any:  # noqa: N802
        expr = node.items[0].context_expr
        if (
            isinstance(expr, ast.Call)
            and ast.unparse(expr.func) == "torch.cuda._DeviceGuard"
        ):
            body = []
            for stmt in node.body:
                new = self.visit(stmt)
                body.extend(new if isinstance(new, list) else [new] if new else [])
            return body
        return self.generic_visit(node)

    def visit_Expr(self, node: ast.Expr) -> Any:  # noqa: N802
        if isinstance(node.value, ast.Call):
            func = ast.unparse(node.value.func)
            if func == "torch.cuda.set_device":
                return None
            if func.endswith(".run"):
                node.value.keywords = [
                    k for k in node.value.keywords if k.arg != "stream"
                ]
        return node

    def visit_Assign(self, node: ast.Assign) -> Any:  # noqa: N802
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
            if node.value.func.id in ("copy_if_misaligned", "get_raw_stream"):
                # Triton specializes on the actual alignment at launch, so
                # misaligned inputs need no copy.
                return None
        return node


def _return_entry(node: ast.expr, arg_names: list[str], bases: list[str]) -> Any:
    """Describe one returned expression as an ``(kind, index, view)`` entry."""
    if isinstance(node, ast.Constant) and node.value is None:
        return None
    view = None
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "reinterpret_tensor":
        base_node, size, stride, offset = node.args
        view = (
            ast.literal_eval(size),
            ast.literal_eval(stride),
            ast.literal_eval(offset),
        )
        node = base_node
    if not isinstance(node, ast.Name):
        raise _Unsupported(f"returned expression {ast.unparse(node)}")
    if node.id in arg_names:
        return ("arg", arg_names.index(node.id), view)
    if node.id not in bases:
        bases.append(node.id)
    return ("buffer", bases.index(node.id), view)


def _tangent_layouts(call: ast.FunctionDef, arg_names: list[str]) -> dict[str, Any]:
    """Layouts the backward asserts for its arguments."""
    layouts = {}
    for node in ast.walk(call):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        if node.func.id == "assert_size_stride":
            name, size, stride = node.args[0].id, node.args[1], node.args[2]
            layouts[name] = (ast.literal_eval(size), ast.literal_eval(stride))
        elif node.func.id == "assert_size_stride_grouped":
            names = [n.id for n in node.args[0].elts]
            sizes, strides = ast.literal_eval(node.args[1]), ast.literal_eval(
                node.args[2]
            )
            for name, size, stride in zip(names, sizes, strides):
                layouts[name] = (tuple(size), tuple(stride))
    return layouts


def _parse_inductor_module(
    code: str, autotuners: dict[str, CachingAutotuner]
) -> dict[str, Any]:
    """Pull kernels, launch configs, and the ``call`` function out of Inductor's code."""
    tree = ast.parse(code)
    lines = code.splitlines()
    kernels = []
    call = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(
            ast.unparse(d) == "triton.jit" for d in node.decorator_list
        ):
            src = ast.get_source_segment(code, node).strip()
            autotuner = autotuners.get(src)
            if autotuner is None:
                raise _Unsupported(f"no loaded kernel matches {node.name}")
            first_decorator = min(d.lineno for d in node.decorator_list)
            sources = [
                line[2:]
                for line in lines[max(0, first_decorator - 40) : first_decorator]
                if line.startswith("# Topologically Sorted Source Nodes")
            ]
            kernels.append(
                {
                    "name": node.name,
                    "src": src,
                    "comment": sources[-1] if sources else None,
                    "launch": _launch_config(autotuner),
                }
            )
        elif isinstance(node, ast.ClassDef) and node.name == "Runner":
            call = next(
                n
                for n in node.body
                if isinstance(n, ast.FunctionDef) and n.name == "call"
            )
    if call is None:
        raise _Unsupported("no Runner.call in Inductor output")
    unpack = call.body[0]
    target = unpack.targets[0]
    arg_names = (
        [e.id for e in target.elts] if isinstance(target, ast.Tuple) else [target.id]
    )
    call = _CallRewriter().visit(call)
    ret = call.body[-1]
    elts = ret.value.elts if isinstance(ret.value, ast.Tuple) else [ret.value]
    bases: list[str] = []
    entries = [_return_entry(e, arg_names, bases) for e in elts]
    ret.value = ast.Tuple(elts=[ast.Name(id=b) for b in bases], ctx=ast.Load())
    call.args = ast.arguments(
        posonlyargs=[],
        args=[ast.arg(arg="args")],
        kwonlyargs=[],
        kw_defaults=[],
        defaults=[],
    )
    kernel_names = {k["name"] for k in kernels}
    for node in ast.walk(call):
        if isinstance(node, ast.Call):
            func = ast.unparse(node.func)
            name = func.split(".")[0]
            if not (
                name in _ALLOWED_CALLS
                or name in kernel_names
                or func.startswith("torch.")
                or func == "args.clear"
            ):
                raise _Unsupported(f"call to {func} in Inductor wrapper")
    return {
        "kernels": kernels,
        "call": call,
        "arg_names": arg_names,
        "returns": entries,
        "tangent_layouts": _tangent_layouts(call, arg_names),
    }


def _rename_kernels(parsed: dict[str, Any], taken: set[str], suffix: str) -> None:
    for kernel in parsed["kernels"]:
        if kernel["name"] not in taken:
            continue
        old, new = kernel["name"], kernel["name"] + suffix
        kernel["src"] = re.sub(rf"\bdef {old}\(", f"def {new}(", kernel["src"])
        kernel["name"] = new
        for node in ast.walk(parsed["call"]):
            if isinstance(node, ast.Name) and node.id == old:
                node.id = new


def _render(
    recipe: ModuleType,
    spec: str,
    forward: dict[str, Any],
    backward: dict[str, Any],
    primals: list[torch.Tensor],
    forward_buffers: list[Any],
    backward_buffers: list[Any],
) -> str:
    num_outputs = len(forward["returns"]) - (
        len(backward["arg_names"])
        - sum(n.startswith("tangents_") for n in backward["arg_names"])
    )
    tangents = [
        backward["tangent_layouts"].get(name)
        for name in backward["arg_names"]
        if name.startswith("tangents_")
    ]
    body = "\n\n\n".join(
        [
            *(_render_kernel(k) for k in forward["kernels"] + backward["kernels"]),
            _render_call(forward["call"], "forward"),
            _render_call(backward["call"], "backward"),
        ]
    )
    imports = ["import torch", "import triton", "import triton.language as tl"]
    if "libdevice." in body:
        imports.append("from triton.language.extra import libdevice")
    if "triton_helpers." in body:
        raise _Unsupported("kernels use torch._inductor triton_helpers")
    meta = {
        "INPUTS": [(tuple(p.shape), tuple(p.stride()), p.dtype) for p in primals],
        "NUM_OUTPUTS": num_outputs,
        "FORWARD_BUFFERS": forward_buffers,
        "FORWARD_RETURNS": forward["returns"],
        "TANGENTS": tangents,
        "BACKWARD_BUFFERS": backward_buffers,
        "BACKWARD_RETURNS": backward["returns"],
    }
    meta_src = "\n".join(
        f"{k} = {pprint.pformat(v, width=88)}" for k, v in meta.items()
    )
    header = f"""# @generated by torchtitan_kernels.gpu.inductor.dump_local_compile; regenerate instead of editing.
#
# torchtitan local_compile region {recipe.LOCAL_COMPILE_REGION!r} at specialization {spec!r}:
# Inductor's forward and backward wrapper code and Triton kernels, each kernel
# pinned to the launch config Inductor chose. See
# torchtitan_kernels/gpu/inductor/runtime.py for the metadata format.
# ruff: noqa
# fmt: off
"""
    tl_math = "\ntl_math = tl.math\n" if "tl_math." in body else ""
    return (
        header
        + "\n".join(imports)
        + "\n\nfrom torchtitan_kernels.gpu.inductor.runtime import (\n"
        + "    assert_size_stride,\n    assert_size_stride_grouped,\n"
        + "    empty_strided_cuda,\n    frozen_kernel,\n    reinterpret_tensor,\n)\n"
        + tl_math
        + "\n"
        + meta_src
        + "\n\n\n"
        + body
        + "\n"
    )


def _render_kernel(kernel: dict[str, Any]) -> str:
    launch = kernel["launch"]
    args = ", ".join(
        [
            f"grid={launch['grid']!r}",
            f"num_warps={launch['num_warps']}",
            f"num_stages={launch['num_stages']}",
            f"options={launch['options']!r}",
            *(f"{k}={v!r}" for k, v in launch["constexprs"].items()),
        ]
    )
    comment = f"# {kernel['comment']}\n" if kernel["comment"] else ""
    return f"{comment}@frozen_kernel({args})\n@triton.jit\n{kernel['src']}"


def _render_call(call: ast.FunctionDef, name: str) -> str:
    call.name = name
    return ast.unparse(ast.fix_missing_locations(call))


def _layouts(tensors: list[torch.Tensor]) -> list[Any]:
    return [(tuple(t.shape), tuple(t.stride()), t.dtype) for t in tensors]


def _check_unaliased(tensors: list[torch.Tensor], what: str) -> None:
    ptrs = [t.untyped_storage().data_ptr() for t in tensors]
    if len(set(ptrs)) != len(ptrs):
        raise _Unsupported(f"{what} returns buffers that share storage")


def _dump_specialization(
    recipe: ModuleType, spec: str, kwargs: dict[str, Any], out_dir: Path
) -> dict[str, Any]:
    torch._dynamo.reset()
    torch.manual_seed(0)
    primals = recipe.make_primals(**kwargs)
    known = {id(m) for m in PyCodeCache.modules}

    def run() -> Any:
        outputs = recipe.call_region(primals)
        tangents = [torch.randn_like(o) for o in outputs]
        grads = torch.autograd.grad(outputs, primals, tangents)
        return outputs, tangents, grads

    (outputs, tangents, grads), codes = run_and_get_code(run)
    by_kind = {}
    for code in codes:
        kind = "forward" if "_forward']" in code.splitlines()[0] else "backward"
        if kind in by_kind:
            raise _Unsupported(f"more than one {kind} graph; the region graph-broke")
        by_kind[kind] = code
    autotuners = _new_autotuners(known)
    forward = _parse_inductor_module(by_kind["forward"], autotuners)
    backward = _parse_inductor_module(by_kind["backward"], autotuners)
    _rename_kernels(backward, {k["name"] for k in forward["kernels"]}, "_bwd")

    # Run the frozen wrapper code once to record the layouts its fake impls
    # return, then render the final module.
    path = out_dir / f"{spec}.py"
    # @triton.jit reads the kernel source back from the defining file.
    path.write_text(_render(recipe, spec, forward, backward, primals, [], []))
    module_spec = importlib.util.spec_from_file_location(f"_draft_{spec}", path)
    draft = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(draft)
    namespace = vars(draft)
    from torchtitan_kernels.gpu.inductor.runtime import _Returns, _view

    forward_buffers = list(namespace["forward"](list(primals)))
    forward_returns = _Returns.of(
        namespace["FORWARD_RETURNS"], _layouts(forward_buffers)
    )
    _check_unaliased(forward_returns.select(forward_buffers), "forward")
    saved = [
        _view(primals[e[1]] if e[0] == "arg" else forward_buffers[e[1]], e[2])
        for e in namespace["FORWARD_RETURNS"][namespace["NUM_OUTPUTS"] :]
    ]
    backward_buffers = list(namespace["backward"](saved + list(tangents)))
    backward_returns = _Returns.of(
        namespace["BACKWARD_RETURNS"], _layouts(backward_buffers)
    )
    _check_unaliased(backward_returns.select(backward_buffers), "backward")
    source = _render(
        recipe,
        spec,
        forward,
        backward,
        primals,
        _layouts(forward_buffers),
        _layouts(backward_buffers),
    )
    path.write_text(source)
    return {
        "file": f"generated/{spec}.py",
        "sha256": hashlib.sha256(source.encode()).hexdigest(),
        "reference": {
            "outputs": [o.detach().clone() for o in outputs],
            "tangents": tangents,
            "grads": grads,
            "primals": [p.detach().clone() for p in primals],
        },
    }


def _torchtitan_revision() -> str:
    repo = Path(torchtitan.__file__).parent.parent
    rev = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return rev + ("-dirty" if dirty else "")


def _verify(
    package: str, recipe: ModuleType, results: dict[str, dict[str, Any]]
) -> None:
    """Check the frozen region against the compiled one, and the eager claim."""
    kernel = importlib.import_module(package)
    for spec, result in results.items():
        ref = result["reference"]
        frozen = _forward_backward(kernel.REGION, ref["primals"], ref["tangents"])
        if not _bitwise(frozen, ref["outputs"] + list(ref["grads"])):
            raise SystemExit(f"{spec}: frozen region differs from the compiled region")
        eager = _forward_backward(
            lambda *p: recipe.call_eager(list(p)), ref["primals"], ref["tangents"]
        )
        with_eager = _bitwise(frozen, eager)
        if kernel.NUMERICS.is_bitwise and not with_eager:
            raise SystemExit(f"{spec}: NUMERICS declares is_bitwise, but it differs")
        print(
            f"  {spec}: bitwise with the compiled region; bitwise with eager: {with_eager}"
        )


def _forward_backward(
    fn: Any, primals: list[torch.Tensor], tangents: list[torch.Tensor]
) -> list[torch.Tensor]:
    primals = [p.clone().requires_grad_(True) for p in primals]
    outputs = fn(*primals)
    return list(outputs) + list(torch.autograd.grad(outputs, primals, tangents))


def _bitwise(got: list[torch.Tensor], want: list[torch.Tensor]) -> bool:
    return all(torch.equal(g, w) for g, w in zip(got, want, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "package", help="kernel package, e.g. torchtitan_kernels.gpu.inductor.swiglu"
    )
    args = parser.parse_args()

    # An empty Inductor cache, so every kernel is compiled and loaded in this
    # process (where its launch config can be read). Disabling caches instead
    # stops Inductor from tracking the loaded kernel modules.
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp(
        prefix="dump_local_compile_"
    )
    # find_spec doesn't run the kernel package, whose generated modules may be stale.
    package_dir = Path(
        *importlib.util.find_spec(args.package).submodule_search_locations
    )
    recipe = _load_dump_recipe(package_dir)
    out_dir = package_dir / "generated"
    for stale in out_dir.glob("*.py"):
        if stale.name != "__init__.py":
            stale.unlink()
    (out_dir / "__init__.py").touch()

    # A second specialization must compile static, as a fixed-shape training
    # run does, instead of recompiling with dynamic sizes.
    torch._dynamo.config.automatic_dynamic_shapes = False
    LocalCompileConfig(regions=[recipe.LOCAL_COMPILE_REGION]).apply()

    results = {}
    with torch._inductor.config.patch(recipe.INDUCTOR_CONFIG):
        for spec, kwargs in recipe.SPECIALIZATIONS.items():
            print(f"dumping {spec}")
            results[spec] = _dump_specialization(recipe, spec, kwargs, out_dir)

    manifest = {
        "region": recipe.LOCAL_COMPILE_REGION,
        "kernel_override": recipe.KERNEL_OVERRIDE,
        "torchtitan_revision": _torchtitan_revision(),
        "inductor_config": recipe.INDUCTOR_CONFIG,
        "target": {
            "gpu": torch.cuda.get_device_name(),
            "compute_capability": list(torch.cuda.get_device_capability()),
            "triton": triton.__version__,
            "torch": torch.__version__,
        },
        "specializations": {
            spec: {"file": r["file"], "sha256": r["sha256"]}
            for spec, r in results.items()
        },
    }
    (package_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("verifying")
    _verify(args.package, recipe, results)


if __name__ == "__main__":
    try:
        main()
    except _Unsupported as e:
        sys.exit(f"unsupported Inductor output: {e}")

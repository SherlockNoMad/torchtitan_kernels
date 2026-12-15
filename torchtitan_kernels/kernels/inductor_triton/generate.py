# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generate a kernel's ``generated/`` by freezing Inductor's output.

The reference is an op's native backend (``interfaces/<op>.py``). For each
specialization in ``<kernel package>/recipe.py``, this compiles the reference
with ``torch.compile`` and Inductor (with the recipe's ``INDUCTOR_CONFIG`` and
``DECOMPOSITIONS``), with every input dim dynamic (except ``STATIC_DIMS``), and
runs its forward and backward once. It captures Inductor's output -- the
forward and backward wrapper code, its Triton kernels, and the shape guards the
compile recorded -- and writes one standalone module per specialization (format
in ``runtime.py``). It then tunes each kernel's launch configs: at every shape
in ``TUNE_CASES``, it times the configs that give the kernel's exact output and
records the fastest for each range of problem sizes in the module, where the
runtime looks them up. It checks the frozen module bitwise
against the compiled reference on the same inputs, checks that every shape in
``VERIFY_CASES`` dispatches to a specialization and (if the backend declares
``is_bitwise``) is bitwise identical to the native reference, and records the
target and file hashes in ``manifest.json``.

Usage, on the GPU the kernel is for::

    python -m torchtitan_kernels.kernels.inductor_triton.generate \\
        torchtitan_kernels.kernels.inductor_triton.attn_output_gate

``recipe.py`` defines ``REFERENCE`` (the op's native reference), ``NUMERICS``
(what the interface declares for this backend), ``INDUCTOR_CONFIG``,
``DECOMPOSITIONS`` (aten op -> decomposition, on top of Inductor's),
``SPECIALIZATIONS`` (name -> ``make_primals`` kwargs: the size hints a
specialization compiles at), ``TUNE_CASES`` (``make_primals`` kwargs to tune
launch configs at: the models' shapes, at the token counts they run),
``VERIFY_CASES`` (``make_primals`` kwargs to check at), ``make_primals(**kwargs)`` (the reference's tensor inputs, in order), and
optionally ``STATIC_DIMS`` (``(input index, dim)`` pairs to compile as
constants; default none) and ``MODEL_SPECIALIZATIONS`` with ``TOKEN_DIMS``:
candidates compiled with one model's dims fixed, only ``TOKEN_DIMS`` (``(input
index, dim)`` pairs: the token counts) dynamic, each kept only if its models'
``TUNE_CASES`` shapes run at least 3% faster on it than on the generic
specializations.
"""

import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
import math
import os
import pprint
import re
import statistics
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import sympy
import torch
import torch.fx.experimental._config
import triton
from torch._guards import TracingContext
from torch._inductor.codecache import PyCodeCache
from torch._inductor.compile_fx import compile_fx
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.output_code import CompiledFxGraph
from torch._inductor.runtime.triton_heuristics import CachingAutotuner
from torch._inductor.utils import run_and_get_code
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils._sympy.printers import PythonPrinter

from torchtitan_kernels.kernels.inductor_triton import runtime

_HELPERS = {
    "as_layout",
    "assert_size_stride",
    "assert_size_stride_grouped",
    "empty_strided_cuda",
    "reinterpret_tensor",
}
_SYMBOL = re.compile(r"^[su]\d+$")


class _Unsupported(Exception):
    pass


# ---------------------------------------------------------------------------
# Kernels and launch configs.
# ---------------------------------------------------------------------------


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
    # One config for every size until _tune replaces it.
    return {
        "grid": autotuner.inductor_meta["grid_type"],
        "options": options,
        "configs": [
            (
                None,
                {
                    "num_warps": config.num_warps,
                    "num_stages": config.num_stages,
                    **config.kwargs,
                },
            )
        ],
    }


# ---------------------------------------------------------------------------
# Parsing Inductor's wrapper code.
# ---------------------------------------------------------------------------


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
            if func in ("torch.cuda.set_device", "args.clear"):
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


@dataclass
class _Graph:
    """One of Inductor's compiled graphs (forward or backward), parsed."""

    kernels: list[dict[str, Any]]
    arg_names: list[str]  # Inductor's argument order, symbolic ints included
    tensor_args: list[str]
    layouts: dict[str, tuple[list[str], list[str]]]  # tensor -> asserted sizes, strides
    derivations: dict[str, str]  # symbol -> expression on a tensor argument
    body: list[ast.stmt]
    returns: list[Any]  # ("sym",), None, ("arg", name, expr), or ("out", expr)


def _tensor_args(tree: ast.Module) -> set[str]:
    """Tensor (not symbolic int) arguments, from Inductor's ``get_args``."""
    get_args = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_args"
    )
    return {
        stmt.targets[0].id
        for stmt in get_args.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and not (
            isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, int)
        )
    }


def _asserted_layouts(body: list[ast.stmt]) -> dict[str, tuple[list[str], list[str]]]:
    layouts = {}
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        if node.func.id == "assert_size_stride":
            names, sizes, strides = [node.args[0]], [node.args[1]], [node.args[2]]
        elif node.func.id == "assert_size_stride_grouped":
            names, sizes, strides = (
                node.args[0].elts,
                node.args[1].elts,
                node.args[2].elts,
            )
        else:
            continue
        for name, size, stride in zip(names, sizes, strides):
            layouts.setdefault(
                name.id,
                (
                    [ast.unparse(e) for e in size.elts],
                    [ast.unparse(e) for e in stride.elts],
                ),
            )
    return layouts


def _derive(
    symbol: str, layouts: dict[str, tuple[list[str], list[str]]], tangents: set[str]
) -> str | None:
    """An expression for ``symbol`` from an argument's shape (sizes first)."""
    ordered = sorted(layouts, key=lambda name: name in tangents)
    for name in ordered:
        if symbol in layouts[name][0]:
            return f"{name}.size({layouts[name][0].index(symbol)})"
    for name in ordered:
        # A tangent's strides come from upstream, not from the forward.
        if name not in tangents and symbol in layouts[name][1]:
            return f"{name}.stride({layouts[name][1].index(symbol)})"
    return None


def _parse(code: str, autotuners: dict[str, CachingAutotuner]) -> _Graph:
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
            first = min(d.lineno for d in node.decorator_list)
            comments = [
                line[2:]
                for line in lines[max(0, first - 40) : first]
                if line.startswith("# Topologically Sorted Source Nodes")
            ]
            kernels.append(
                {
                    "name": node.name,
                    "src": src,
                    "comment": comments[-1] if comments else None,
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

    target = call.body[0].targets[0]
    arg_names = (
        [e.id for e in target.elts] if isinstance(target, ast.Tuple) else [target.id]
    )
    tensor_names = _tensor_args(tree)
    tensor_args = [a for a in arg_names if a in tensor_names]
    tangents = {a for a in tensor_args if a.startswith("tangents_")}
    call = _CallRewriter().visit(call)
    body = call.body[1:-1]
    ret = call.body[-1]

    # Symbolic ints arrive as arguments (``s47 = primals_1``); recompute them
    # from tensor shapes instead, so the generated functions take tensors only.
    layouts = _asserted_layouts(body)
    int_args = {a for a in arg_names if a not in tensor_names}
    symbols = set(int_args)
    derivations: dict[str, str] = {}
    kept = []
    for stmt in body:
        is_name_assign = (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Name)
        )
        if is_name_assign and stmt.value.id in int_args:
            symbol = stmt.targets[0].id
            symbols.add(symbol)
            expr = _derive(symbol, layouts, tangents)
            if expr is not None:
                derivations[symbol] = expr
            continue
        if is_name_assign and stmt.value.id in symbols:
            symbols.add(stmt.targets[0].id)  # an alias such as ``s89 = s47``
        kept.append(stmt)
    used = {n.id for stmt in kept for n in ast.walk(stmt) if isinstance(n, ast.Name)}
    missing = sorted(
        s for s in used & symbols if s not in derivations and not _is_alias(s, kept)
    )
    if missing:
        raise _Unsupported(
            f"symbolic sizes {missing} are not readable from any input shape"
        )

    kernel_names = {k["name"] for k in kernels}
    for stmt in kept:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                func = ast.unparse(node.func)
                if not (
                    func.split(".")[0] in _HELPERS | kernel_names
                    or func.startswith("torch.")
                ):
                    raise _Unsupported(f"call to {func} in Inductor wrapper")

    elts = ret.value.elts if isinstance(ret.value, ast.Tuple) else [ret.value]
    returns = [_return_entry(e, tensor_args, symbols) for e in elts]
    return _Graph(kernels, arg_names, tensor_args, layouts, derivations, kept, returns)


def _is_alias(symbol: str, body: list[ast.stmt]) -> bool:
    return any(
        isinstance(s, ast.Assign)
        and isinstance(s.targets[0], ast.Name)
        and s.targets[0].id == symbol
        for s in body
    )


def _return_entry(node: ast.expr, tensor_args: list[str], symbols: set[str]) -> Any:
    if isinstance(node, ast.Constant) and node.value is None:
        return None
    if isinstance(node, ast.Name) and (node.id in symbols or _SYMBOL.match(node.id)):
        return ("sym",)
    base = node
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "reinterpret_tensor":
        base = node.args[0]
    if isinstance(base, ast.Name) and base.id in tensor_args:
        return ("arg", base.id, ast.unparse(node))
    if not isinstance(base, ast.Name):
        raise _Unsupported(f"returned expression {ast.unparse(node)}")
    return ("out", ast.unparse(node))


def _rename_kernels(graph: _Graph, taken: set[str], suffix: str) -> None:
    for kernel in graph.kernels:
        if kernel["name"] not in taken:
            continue
        old, new = kernel["name"], kernel["name"] + suffix
        kernel["src"] = re.sub(rf"\bdef {old}\(", f"def {new}(", kernel["src"])
        kernel["name"] = new
        for stmt in graph.body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name) and node.id == old:
                    node.id = new


# ---------------------------------------------------------------------------
# Rendering a generated module.
# ---------------------------------------------------------------------------


def _unique(exprs: list[str]) -> tuple[list[str], list[int]]:
    unique: list[str] = []
    index = []
    for expr in exprs:
        if expr not in unique:
            unique.append(expr)
        index.append(unique.index(expr))
    return unique, index


def _int_or_expr(expr: str) -> int | str:
    try:
        return int(expr)
    except ValueError:
        return expr


def _render(
    recipe: ModuleType,
    spec: str,
    forward: _Graph,
    backward: _Graph,
    primal_names: list[str],
    primals: list[torch.Tensor],
    shape_env: ShapeEnv,
) -> str:
    """Render a generated module; ``primal_names`` are the forward's tensor
    arguments in the order the kernel passes the inputs."""
    entries = [e for e in forward.returns if e != ("sym",)]
    saved_names = [a for a in backward.tensor_args if not a.startswith("tangents_")]
    tangent_names = [a for a in backward.tensor_args if a.startswith("tangents_")]
    num_outputs = len(entries) - len(saved_names)
    if num_outputs != len(tangent_names):
        raise _Unsupported("reference outputs without a gradient")
    if any(e is None or e[0] != "out" for e in entries[:num_outputs]):
        raise _Unsupported("reference outputs that alias inputs")
    forward_outs, forward_index = _unique(
        [e[1] for e in entries if e is not None and e[0] == "out"]
    )
    out_position = {
        i: forward_index[k]
        for k, i in enumerate(
            i for i, e in enumerate(entries) if e is not None and e[0] == "out"
        )
    }
    outputs = [out_position[i] for i in range(num_outputs)]

    grad_entries = [
        backward.returns[forward.arg_names.index(name)] for name in primal_names
    ]
    if any(e is not None and e[0] != "out" for e in grad_entries):
        raise _Unsupported("gradients that alias the backward's inputs")
    grad_outs, grad_index = _unique([e[1] for e in grad_entries if e is not None])
    grads, k = [], 0
    for e in grad_entries:
        grads.append(None if e is None else grad_index[k])
        k += e is not None

    def derivation_lines(graph: _Graph) -> list[str]:
        return [f"{s} = {e}" for s, e in graph.derivations.items()]

    fwd = ["def forward(primals):", f"    {', '.join(primal_names)}, = primals"]
    fwd += [f"    {line}" for line in derivation_lines(forward)]
    fwd += [
        f"    {line}"
        for stmt in forward.body
        for line in ast.unparse(stmt).splitlines()
    ]
    fwd.append(f"    return [{', '.join(forward_outs)}]")

    saved_exprs = []
    for i, e in enumerate(entries[num_outputs:], start=num_outputs):
        saved_exprs.append(
            e[2] if e[0] == "arg" else f"forward_outputs[{out_position[i]}]"
        )
    bwd = [
        "def backward(primals, forward_outputs, tangents):",
        f"    {', '.join(primal_names)}, = primals",
    ]
    bwd += [f"    {line}" for line in derivation_lines(forward)]
    if saved_names:
        bwd.append(f"    {', '.join(saved_names)}, = [{', '.join(saved_exprs)}]")
    bwd.append(f"    {', '.join(tangent_names)}, = tangents")
    bwd += [f"    {line}" for line in derivation_lines(backward)]
    for name in tangent_names:
        if name in backward.layouts:
            sizes, strides = backward.layouts[name]
            bwd.append(
                f"    {name} = as_layout({name}, ({', '.join(sizes)},), ({', '.join(strides)},))"
            )
    bwd += [
        f"    {line}"
        for stmt in backward.body
        for line in ast.unparse(stmt).splitlines()
    ]
    bwd.append(f"    return [{', '.join(grad_outs)}]")

    inputs = []
    for name, p in zip(primal_names, primals):
        sizes, strides = forward.layouts.get(
            name, ([str(s) for s in p.shape], [str(s) for s in p.stride()])
        )
        inputs.append(
            (
                tuple(_int_or_expr(s) for s in sizes),
                tuple(_int_or_expr(s) for s in strides),
                p.dtype,
            )
        )

    body = "\n\n\n".join(
        [
            *(_render_kernel(k) for k in forward.kernels + backward.kernels),
            "\n".join(fwd),
            "\n".join(bwd),
        ]
    )
    if "triton_helpers." in body:
        raise _Unsupported("kernels use torch._inductor triton_helpers")
    imports = ["import torch", "import triton", "import triton.language as tl"]
    if "libdevice." in body:
        imports.append("from triton.language.extra import libdevice")
    helpers = sorted(_HELPERS | {"frozen_kernel"})
    # The symbols the runtime binds from the inputs (other entries are
    # expressions of them).
    symbols = {
        e
        for sizes, strides, _ in inputs
        for e in (*sizes, *strides)
        if isinstance(e, str) and e.isidentifier()
    }
    meta = {
        "INPUTS": inputs,
        "OUTPUTS": outputs,
        "GRADS": grads,
        "GUARDS": _guards(shape_env, symbols),
    }
    meta_src = "\n".join(
        f"{k} = {pprint.pformat(v, width=88)}" for k, v in meta.items()
    )
    header = f"""# @generated by torchtitan_kernels.kernels.inductor_triton.generate; regenerate instead of editing.
#
# {_qualname(recipe.REFERENCE)} at specialization {spec!r}:
# Inductor's Triton kernels, each with its tuned launch configs, and its
# forward and backward wrapper code. See
# torchtitan_kernels/kernels/inductor_triton/runtime.py for the format.
# ruff: noqa
# fmt: off
"""
    tl_math = "\ntl_math = tl.math\n" if "tl_math." in body else ""
    return (
        header
        + "\n".join(imports)
        + "\n\nfrom torchtitan_kernels.kernels.inductor_triton.runtime import (\n"
        + "".join(f"    {h},\n" for h in helpers)
        + ")\n"
        + tl_math
        + "\n"
        + meta_src
        + "\n\n\n"
        + body
        + "\n"
    )


def _guards(shape_env: ShapeEnv, symbols: set[str]) -> list[str]:
    """The compile's shape guards, as Python expressions of the input symbols.

    Each guard with symbol replacements applied but not simplified:
    simplifying uses facts the guards themselves establish (a divisibility,
    say) and would prove them true.
    """
    guards: list[str] = []
    for guard in shape_env.guards:
        expr = shape_env.replace(guard.expr)
        if expr == sympy.true:
            continue
        unbound = {str(s) for s in expr.free_symbols} - symbols
        if unbound:
            raise _Unsupported(f"guard {expr} uses sizes no input binds: {unbound}")
        source = PythonPrinter().doprint(expr)
        if source not in guards:
            guards.append(source)
    return guards


def _render_kernel(kernel: dict[str, Any]) -> str:
    launch = kernel["launch"]
    configs = "".join(
        f"    ({bound!r}, {config!r}),\n" for bound, config in launch["configs"]
    )
    args = (
        f"grid={launch['grid']!r}, options={launch['options']!r}, configs=[\n{configs}]"
    )
    comment = f"# {kernel['comment']}\n" if kernel["comment"] else ""
    return f"{comment}@frozen_kernel({args})\n@triton.jit\n{kernel['src']}"


# ---------------------------------------------------------------------------
# Dumping and verifying.
# ---------------------------------------------------------------------------


def _qualname(fn: Any) -> str:
    return f"{fn.__module__}.{fn.__qualname__}"


def _as_tuple(outputs: Any) -> tuple[torch.Tensor, ...]:
    return (outputs,) if isinstance(outputs, torch.Tensor) else tuple(outputs)


def _run_module(path: Path) -> ModuleType:
    # @triton.jit reads the kernel source back from the defining file.
    spec = importlib.util.spec_from_file_location(f"_draft_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _frozen_forward_backward(
    module: ModuleType, primals: list[torch.Tensor], tangents: list[torch.Tensor]
) -> list[torch.Tensor]:
    outputs = module.forward(list(primals))
    grad_outs = module.backward(list(primals), outputs, list(tangents))
    return [outputs[i] for i in module.OUTPUTS] + [
        grad_outs[i] for i in module.GRADS if i is not None
    ]


def _check_unaliased(tensors: list[torch.Tensor], what: str) -> None:
    ptrs = [t.untyped_storage().data_ptr() for t in tensors]
    if len(set(ptrs)) != len(ptrs):
        raise _Unsupported(f"{what} returns tensors that share storage")


def _generate_specialization(
    recipe: ModuleType,
    compiled: Any,
    shape_envs: list[ShapeEnv],
    spec: str,
    kwargs: dict[str, Any],
    out_dir: Path,
    dynamic_dims: set[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Compile and freeze one specialization: with ``dynamic_dims`` (``(input
    index, dim)`` pairs) dynamic and every other dim fixed, or by default every
    dim dynamic but the recipe's ``STATIC_DIMS``."""
    torch._dynamo.reset()
    shape_envs.clear()
    torch.manual_seed(0)
    primals = recipe.make_primals(**kwargs)
    # maybe_mark_dynamic lets Dynamo keep a dim static where the code needs
    # its value.
    static = set(getattr(recipe, "STATIC_DIMS", ()))
    for index, primal in enumerate(primals):
        for dim in range(primal.dim()):
            if (
                (index, dim) not in static
                if dynamic_dims is None
                else (index, dim) in dynamic_dims
            ):
                torch._dynamo.maybe_mark_dynamic(primal, dim)
    known = {id(m) for m in PyCodeCache.modules}

    # Record each compiled graph's inputs, to map Inductor's argument order
    # back to the order the kernel passes its inputs.
    graph_inputs: list[list[Any]] = []
    original_call = CompiledFxGraph.__call__

    def recording_call(self: CompiledFxGraph, inputs: Any) -> Any:
        graph_inputs.append(list(inputs))
        return original_call(self, inputs)

    def run() -> Any:
        outputs = _as_tuple(compiled(*primals))
        tangents = [torch.randn_like(o) for o in outputs]
        grads = torch.autograd.grad(outputs, primals, tangents)
        return outputs, tangents, grads

    CompiledFxGraph.__call__ = recording_call
    try:
        (outputs, tangents, grads), codes = run_and_get_code(run)
    finally:
        CompiledFxGraph.__call__ = original_call

    if len(shape_envs) != 1:
        raise _Unsupported(f"{len(shape_envs)} Dynamo compiles; expected one")
    by_kind = {}
    for code in codes:
        kind = "forward" if "_forward']" in code.splitlines()[0] else "backward"
        if kind in by_kind:
            raise _Unsupported(f"more than one {kind} graph; the reference graph-broke")
        by_kind[kind] = code
    autotuners = _new_autotuners(known)
    forward = _parse(by_kind["forward"], autotuners)
    backward = _parse(by_kind["backward"], autotuners)
    _rename_kernels(backward, {k["name"] for k in forward.kernels}, "_bwd")

    forward_inputs = graph_inputs[0]
    primal_names = []
    for p in primals:
        matches = [
            name
            for name, value in zip(forward.arg_names, forward_inputs)
            if isinstance(value, torch.Tensor)
            and value.data_ptr() == p.data_ptr()
            and value.shape == p.shape
            and value.stride() == p.stride()
        ]
        if len(matches) != 1:
            raise _Unsupported(
                f"can't match an input of shape {tuple(p.shape)} to the graph"
            )
        primal_names.append(matches[0])
    if sorted(primal_names) != sorted(forward.tensor_args):
        raise _Unsupported("the graph has tensor inputs make_primals doesn't return")

    path = out_dir / f"{spec}.py"
    shape_env = shape_envs[0]

    def render() -> str:
        return _render(
            recipe, spec, forward, backward, primal_names, primals, shape_env
        )

    source = render()
    path.write_text(source)
    module = _run_module(path)
    frozen = _frozen_forward_backward(module, primals, tangents)
    _check_unaliased(module.forward(list(primals)), "forward")
    want = list(outputs) + [g for g in grads if g is not None]
    if not all(torch.equal(f, w) for f, w in zip(frozen, want, strict=True)):
        raise SystemExit(
            f"{spec}: generated module differs from the compiled reference"
        )
    return {
        "file": f"generated/{spec}.py",
        "sha256": hashlib.sha256(source.encode()).hexdigest(),
        "kwargs": kwargs,
        "kernels": forward.kernels + backward.kernels,
        "render": render,
        "reference": {
            "primals": [p.detach() for p in primals],
            "tangents": tangents,
            "values": [w.detach().clone() for w in want],
        },
    }


# ---------------------------------------------------------------------------
# Tuning launch configs.
# ---------------------------------------------------------------------------

# Tiles tried for pointwise kernels, whose elements are each computed alone, so
# a config changes only speed (each is checked bitwise anyway). A kernel with
# other constexprs keeps Inductor's config: a reduction's R0_BLOCK sets its
# summation order.
_BLOCKS_1D = (128, 256, 512, 1024, 2048, 4096)
_TILES_2D = [
    {"XBLOCK": x, "YBLOCK": y}
    for x in (32, 64, 128, 256, 512)
    for y in (1, 2, 4, 8, 16, 32)
    if 512 <= x * y <= 8192
]
_NUM_WARPS_1D = (1, 2, 4, 8, 16)
_NUM_WARPS_2D = (2, 4, 8)
# Configs within this factor of the fastest at a size count as tied there.
_TIE = 1.03


def _candidates(config: dict[str, int]) -> list[dict[str, int]]:
    """Launch configs to try for a kernel Inductor launched with ``config``."""
    blocks = set(config) - {"num_warps", "num_stages"}
    if blocks == {"XBLOCK"}:
        tiles, warps = [{"XBLOCK": x} for x in _BLOCKS_1D], _NUM_WARPS_1D
    elif blocks == {"XBLOCK", "YBLOCK"}:
        tiles, warps = _TILES_2D, _NUM_WARPS_2D
    else:
        return [config]
    found = [config]
    for tile in tiles:
        elements = math.prod(tile.values())
        for num_warps in warps:
            # 1 to 32 elements per thread.
            if 32 * num_warps <= elements <= 1024 * num_warps:
                candidate = {"num_warps": num_warps, "num_stages": 1, **tile}
                if candidate != config:
                    found.append(candidate)
    return found


# Zeroed before each timed launch, so every launch reads its inputs from DRAM;
# bigger than any current GPU's L2.
_L2_FLUSH_BYTES = 512 * 2**20
_TIMED_LAUNCHES = 50
# Fraction of the fastest and of the slowest launches left out of the mean.
_TRIM = 0.1


def _gpu_ms(fn: Any, flush: torch.Tensor) -> float:
    """Mean GPU milliseconds of ``fn`` (compiled already) over CUDA-graph
    replays with L2 flushed before each, the fastest and slowest ``_TRIM``
    left out. Replaying a graph leaves out the host's launch overhead, whose
    jitter would swamp kernels of ~10 us. Not the median: a launch after a
    flush takes one of a few times about 2 us apart, and the median jumps
    between them as their mix shifts from run to run, by 20% of a 10 us
    kernel."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    times = []
    for _ in range(_TIMED_LAUNCHES):
        flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    trim = int(_TRIM * len(times))
    return statistics.fmean(times[trim : len(times) - trim])


def _exact_copy(t: torch.Tensor) -> torch.Tensor:
    """A copy with ``t``'s exact strides, dense or not (a kernel indexes it by them)."""
    copy = torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device)
    return copy.copy_(t)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(
        a.contiguous().view(torch.uint8).reshape(-1),
        b.contiguous().view(torch.uint8).reshape(-1),
    )


def _launches(module: ModuleType, primals: list[torch.Tensor]) -> list[Any]:
    """Every kernel launch of ``module``'s forward and backward on ``primals``:
    the kernel, copies of its arguments before the launch, and of its outputs
    after."""
    launches = []
    original_run = runtime.FrozenTritonKernel.run

    def recording_run(self: runtime.FrozenTritonKernel, *args: Any) -> None:
        before = [_exact_copy(a) if isinstance(a, torch.Tensor) else a for a in args]
        original_run(self, *args)
        outputs = {
            i: _exact_copy(args[i])
            for i, name in enumerate(self.fn.arg_names[: len(args)])
            if name.startswith(("out_ptr", "in_out_ptr"))
        }
        launches.append((self, before, outputs))

    runtime.FrozenTritonKernel.run = recording_run
    try:
        outputs = module.forward(list(primals))
        tangents = [torch.randn_like(outputs[i]) for i in module.OUTPUTS]
        module.backward(list(primals), outputs, tangents)
    finally:
        runtime.FrozenTritonKernel.run = original_run
    return launches


def _time_configs(
    kernel: runtime.FrozenTritonKernel,
    args: list[Any],
    outputs: dict[int, torch.Tensor],
) -> dict[tuple, float]:
    """Milliseconds per launch on ``args``, for each candidate config that
    reproduces ``outputs`` bit for bit."""
    times = {}
    flush = torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    for config in _candidates(kernel.configs[0][1]):
        trial = runtime.FrozenTritonKernel(
            kernel.fn,
            grid=kernel.grid,
            options=kernel.options,
            configs=[(None, config)],
        )
        trial_args = [
            _exact_copy(a) if isinstance(a, torch.Tensor) else a for a in args
        ]
        trial.run(*trial_args)
        if not all(_same_bits(trial_args[i], out) for i, out in outputs.items()):
            continue
        times[tuple(config.items())] = _gpu_ms(lambda: trial.run(*trial_args), flush)
    return times


def _config_table(
    samples: dict[int, dict[tuple, float]],
) -> list[tuple[int | None, dict[str, int]]]:
    """``(max_numel, config)`` pairs from each sampled size's config times.

    Splits the sizes into as few ranges as possible such that one config is
    tied (within ``_TIE`` of the fastest) at every size of a range, and gives
    each range its first tied config in candidate order (Inductor's first).
    Picking by candidate order among tied configs, not the fastest, keeps
    near-equal configs from trading places on timing noise.
    """
    # (first numel, last numel, configs tied at every size of the range)
    ranges: list[tuple[int, int, list[tuple]]] = []
    for numel in sorted(samples):
        times = samples[numel]  # in candidate order
        fastest = min(times.values())
        tied = [config for config, ms in times.items() if ms <= _TIE * fastest]
        if ranges:
            first, _, configs = ranges[-1]
            common = [config for config in configs if config in tied]
            if common:
                ranges[-1] = (first, numel, common)
                continue
        ranges.append((numel, numel, tied))
    table = []
    for (_, last, configs), following in zip(ranges, ranges[1:] + [None]):
        # Halfway (geometrically) to the next range's first sampled size.
        bound = None if following is None else math.isqrt(last * following[0])
        table.append((bound, dict(configs[0])))
    return table


def _kernel_tables(source: str) -> dict[str, tuple[str, list[Any]]]:
    """Each frozen kernel in a generated module's ``source``, by name: its code
    and launch grid (the definition without its config table), and the table."""
    kernels = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            if (
                isinstance(decorator, ast.Call)
                and ast.unparse(decorator.func) == "frozen_kernel"
            ):
                (configs,) = [k for k in decorator.keywords if k.arg == "configs"]
                decorator.keywords.remove(configs)
                kernels[node.name] = (
                    ast.unparse(node),
                    ast.literal_eval(configs.value),
                )
    return kernels


def _tune(
    package: str,
    recipe: ModuleType,
    results: dict[str, Any],
    previous: dict[str, dict[str, tuple[str, list[Any]]]],
) -> None:
    """Tune every kernel's launch configs at ``recipe.TUNE_CASES``, rewriting the
    generated modules (``results`` gets their new hashes). A tuned kernel whose
    code is unchanged keeps its table from ``previous`` (spec -> kernel name ->
    ``_kernel_tables`` entry) instead: retuning would rewrite tables on timing
    noise alone."""
    region = importlib.import_module(package).REGION
    region.load()
    # (spec, kernel name) of the kernels to time. Untuned kernels (one
    # candidate) always take this compile's config.
    to_tune = set()
    for spec, result in results.items():
        current = _kernel_tables(result["render"]())
        for kernel in result["kernels"]:
            if len(_candidates(kernel["launch"]["configs"][0][1])) == 1:
                continue
            code, _ = current[kernel["name"]]
            old = previous.get(spec, {}).get(kernel["name"])
            if old is not None and old[0] == code:
                kernel["launch"]["configs"] = old[1]
                print(f"  {spec} {kernel['name']}: code unchanged, table kept")
            else:
                to_tune.add((spec, kernel["name"]))
    # spec -> kernel -> numel -> config -> summed milliseconds, and the number
    # of launches summed, to keep configs that ran at every one.
    samples: dict[str, dict[str, dict[int, dict[tuple, list[float]]]]] = {
        spec: {} for spec in results
    }
    for case in recipe.TUNE_CASES if to_tune else ():
        torch.manual_seed(0)
        primals = recipe.make_primals(**case)
        # Every specialization that runs the case, not only the one the
        # runtime would pick: a model specialization may be dropped later.
        fits = region.fitting(primals)
        if not fits:
            print(f"  {case}: not tuned, no specialization fits")
            continue
        for spec in fits:
            if not any(s == spec for s, _ in to_tune):
                continue
            launches = _launches(region.specializations[spec], primals)
            for kernel, args, outputs in launches:
                if (spec, kernel.fn.__name__) not in to_tune:
                    continue
                per_numel = samples[spec].setdefault(kernel.fn.__name__, {})
                by_config = per_numel.setdefault(kernel.numel(args), {})
                for config, ms in _time_configs(kernel, args, outputs).items():
                    total = by_config.setdefault(config, [0.0, 0])
                    total[0] += ms
                    total[1] += 1
        print(f"  {case} -> {', '.join(fits)}")
    for spec, result in results.items():
        for kernel in result["kernels"]:
            per_numel = samples[spec].get(kernel["name"])
            if (spec, kernel["name"]) not in to_tune or not per_numel:
                continue
            inductor = tuple(kernel["launch"]["configs"][0][1].items())
            # Summed over the launches at each size; configs that ran at all.
            times, launches = {}, {}
            for numel, by_config in per_numel.items():
                launches[numel] = max(count for _, count in by_config.values())
                times[numel] = {
                    config: ms
                    for config, (ms, count) in by_config.items()
                    if count == launches[numel]
                }
            table = _config_table(times)
            kernel["launch"]["configs"] = table
            print(f"  {spec} {kernel['name']}:")
            for numel in sorted(times):
                config = next(c for b, c in table if b is None or numel <= b)
                us = 1e3 / launches[numel]
                print(
                    f"    numel {numel:>11}: {config} "
                    f"{times[numel][tuple(config.items())] * us:8.1f} us, Inductor's "
                    f"config {times[numel][inductor] * us:8.1f} us"
                )
        source = result["render"]()
        (
            Path(importlib.import_module(package).__file__).parent / result["file"]
        ).write_text(source)
        result["sha256"] = hashlib.sha256(source.encode()).hexdigest()
        # The next load imports the rewritten module.
        sys.modules.pop(f"{package}.generated.{spec}", None)


# A model specialization is kept if its models' shapes run at least this much
# faster on it than on the generic specializations: each one adds a module to
# load and kernels for Triton to build.
_MODEL_SPECIALIZATION_GAIN = 0.03


def _kernel_codes_sha256(*results: dict[str, Any]) -> str:
    """Hash of the kernels' code (without their config tables) in ``results``."""
    codes = [
        code
        for result in results
        for code, _ in _kernel_tables(result["render"]()).values()
    ]
    return hashlib.sha256(json.dumps(codes).encode()).hexdigest()


def _table_ms(module: ModuleType, primals: list[torch.Tensor]) -> float:
    """GPU milliseconds of ``module``'s forward and backward kernels on
    ``primals``, each launched with its table's config."""
    flush = torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    total = 0.0
    for kernel, args, _ in _launches(module, primals):
        copies = [_exact_copy(a) if isinstance(a, torch.Tensor) else a for a in args]
        total += _gpu_ms(lambda: kernel.run(*copies), flush)
    return total


def _model_specialization_ratios(
    package: str, recipe: ModuleType, candidates: set[str], model_specs: set[str]
) -> dict[str, float]:
    """For each of ``candidates``, its kernels' time on the ``TUNE_CASES`` shapes
    it runs, over the generic specializations' time on the same shapes."""
    region = importlib.import_module(package).REGION
    region.load()
    times = {spec: [0.0, 0.0] for spec in candidates}
    for case in recipe.TUNE_CASES:
        torch.manual_seed(0)
        primals = recipe.make_primals(**case)
        fits = region.fitting(primals)
        for spec in candidates.intersection(fits):
            generic = next(s for s in fits if s not in model_specs)
            times[spec][0] += _table_ms(region.specializations[spec], primals)
            times[spec][1] += _table_ms(region.specializations[generic], primals)
    unused = sorted(spec for spec, (ms, _) in times.items() if ms == 0.0)
    if unused:
        raise SystemExit(f"no TUNE_CASES shape runs model specializations {unused}")
    return {spec: ms / generic_ms for spec, (ms, generic_ms) in times.items()}


def _forward_backward(
    fn: Any, primals: list[torch.Tensor], tangents: list[torch.Tensor] | None = None
) -> list[torch.Tensor]:
    # detach, not clone: a clone of a strided view (a chunked gate) is contiguous.
    primals = [p.detach().requires_grad_(True) for p in primals]
    outputs = _as_tuple(fn(*primals))
    if tangents is None:
        tangents = [torch.randn_like(o) for o in outputs]
    return [o.detach() for o in outputs] + list(
        torch.autograd.grad(outputs, primals, tangents)
    )


def _verify(
    package: str, recipe: ModuleType, results: dict[str, dict[str, Any]]
) -> None:
    """Check the kernel against the compiled reference, and its bitwise claim."""
    kernel = importlib.import_module(package)
    kernel.REGION.load()  # the manifest this run wrote
    for spec, result in results.items():
        ref = result["reference"]
        frozen = _forward_backward(kernel.REGION, ref["primals"], ref["tangents"])
        if not all(
            torch.equal(f, w) for f, w in zip(frozen, ref["values"], strict=True)
        ):
            raise SystemExit(f"{spec}: kernel differs from the compiled reference")
        print(f"  {spec}: bitwise with the compiled reference")
    cases = [r["kwargs"] for r in results.values()] + list(recipe.VERIFY_CASES)
    mismatches = []
    for i, case in enumerate(cases):
        torch.manual_seed(i)
        primals = recipe.make_primals(**case)
        spec = kernel.REGION.specialization(primals)  # raises if none fits
        torch.manual_seed(1)
        got = _forward_backward(kernel.REGION, primals)
        torch.manual_seed(1)
        want = _forward_backward(recipe.REFERENCE, primals)
        bitwise = all(torch.equal(g, w) for g, w in zip(got, want, strict=True))
        print(f"  {case} -> {spec}: {'bitwise' if bitwise else 'DIFFERS'} with native")
        if not bitwise:
            mismatches.append(case)
    if recipe.NUMERICS.is_bitwise and mismatches:
        raise SystemExit(
            f"the interface declares is_bitwise, but these differ: {mismatches}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "package",
        help="kernel package, e.g. torchtitan_kernels.kernels.inductor_triton.attn_output_gate",
    )
    parser.add_argument(
        "--retune",
        action="store_true",
        help="tune every kernel, even one whose code and TUNE_CASES are unchanged "
        "(after changing how generate tunes)",
    )
    args = parser.parse_args()

    # An empty Inductor cache, so every kernel is compiled and loaded in this
    # process (where its launch config can be read), and no cached graph was
    # compiled with other DECOMPOSITIONS (the cache key doesn't include them).
    # Disabling caches instead stops Inductor from tracking the loaded kernel
    # modules.
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp(
        prefix="torchtitan_kernels_generate_"
    )
    # Remove the previous output before anything imports the kernel package
    # (find_spec doesn't): with no manifest, its region loads nothing.
    package_dir = Path(
        *importlib.util.find_spec(args.package).submodule_search_locations
    )
    out_dir = package_dir / "generated"
    manifest_path = package_dir / "manifest.json"
    # The previous output's tables, kept for kernels whose code is unchanged,
    # and its model specialization decisions.
    previous_manifest, previous_sources = {}, {}
    if manifest_path.exists() and not args.retune:
        previous_manifest = json.loads(manifest_path.read_text())
        previous_sources = {
            path.stem: path.read_text()
            for path in out_dir.glob("*.py")
            if path.name != "__init__.py"
        }
    manifest_path.unlink(missing_ok=True)
    for stale in out_dir.glob("*.py"):
        if stale.name != "__init__.py":
            stale.unlink()
    (out_dir / "__init__.py").touch()
    recipe = importlib.import_module(f"{args.package}.recipe")
    tune_cases_sha256 = hashlib.sha256(repr(recipe.TUNE_CASES).encode()).hexdigest()
    previous, previous_decisions = {}, {}
    # None from a manifest of untuned kernels; else tuned at other shapes.
    if previous_manifest.get("tune_cases_sha256") == tune_cases_sha256:
        previous = {
            spec: _kernel_tables(source) for spec, source in previous_sources.items()
        }
        previous_decisions = previous_manifest.get("model_specializations", {})

    # Dims are dynamic exactly as marked (a second specialization doesn't
    # recompile the first's), and two dims with equal size hints still get
    # separate symbols.
    torch._dynamo.config.automatic_dynamic_shapes = False
    torch.fx.experimental._config.use_duck_shape = False
    decompositions = {**select_decomp_table(), **recipe.DECOMPOSITIONS}
    shape_envs: list[ShapeEnv] = []

    def backend(gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Any:
        # The shape env collects the guards Dynamo and Inductor (forward and
        # backward) add; generated modules check them at run time.
        shape_envs.append(TracingContext.get().fake_mode.shape_env)
        return compile_fx(
            gm,
            example_inputs,
            config_patches=recipe.INDUCTOR_CONFIG,
            decompositions=decompositions,
        )

    compiled = torch.compile(recipe.REFERENCE, fullgraph=True, backend=backend)

    results = {}
    for spec, kwargs in recipe.SPECIALIZATIONS.items():
        print(f"generating {spec}")
        results[spec] = _generate_specialization(
            recipe, compiled, shape_envs, spec, kwargs, out_dir
        )
    model_specs = getattr(recipe, "MODEL_SPECIALIZATIONS", {})
    for spec, kwargs in model_specs.items():
        print(f"generating {spec} (model dims fixed)")
        results[spec] = _generate_specialization(
            recipe,
            compiled,
            shape_envs,
            spec,
            kwargs,
            out_dir,
            dynamic_dims=set(recipe.TOKEN_DIMS),
        )

    # A model specialization's decision stands while its kernels and the
    # generic ones are unchanged: remeasuring would flip decisions near the
    # threshold on timing noise alone.
    decisions, undecided = {}, {}
    for spec in model_specs:
        kernels_sha256 = _kernel_codes_sha256(
            results[spec], *(results[s] for s in recipe.SPECIALIZATIONS)
        )
        decision = previous_decisions.get(spec)
        if decision is None or decision["kernels_sha256"] != kernels_sha256:
            undecided[spec] = kernels_sha256
            continue
        decisions[spec] = decision
        print(
            f"  {spec}: kernels unchanged, {'kept' if decision['kept'] else 'dropped'} again"
        )
        if not decision["kept"]:
            (package_dir / results.pop(spec)["file"]).unlink()

    manifest = {
        "reference": _qualname(recipe.REFERENCE),
        "inductor_config": recipe.INDUCTOR_CONFIG,
        "decompositions": sorted(str(op) for op in recipe.DECOMPOSITIONS),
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
    print("tuning launch configs")
    _tune(args.package, recipe, results, previous)
    for spec, r in results.items():
        manifest["specializations"][spec]["sha256"] = r["sha256"]
    (package_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if undecided:
        print("timing model specializations against the generic ones")
        ratios = _model_specialization_ratios(
            args.package, recipe, set(undecided), set(model_specs)
        )
        for spec, kernels_sha256 in undecided.items():
            kept = ratios[spec] <= 1 - _MODEL_SPECIALIZATION_GAIN
            decisions[spec] = {
                "kept": kept,
                "time_vs_generic": round(ratios[spec], 3),
                "kernels_sha256": kernels_sha256,
            }
            print(
                f"  {spec}: {ratios[spec]:.3f}x the generic specializations' time; "
                f"{'kept' if kept else 'dropped'}"
            )
            if not kept:
                (package_dir / results.pop(spec)["file"]).unlink()
                sys.modules.pop(f"{args.package}.generated.{spec}", None)
        manifest["specializations"] = {
            spec: manifest["specializations"][spec] for spec in results
        }
    if model_specs:
        manifest["model_specializations"] = {
            spec: decisions[spec] for spec in model_specs
        }
    # Only now: a run that stops before here leaves untuned tables and
    # unmade decisions, which the next run must not keep.
    manifest["tune_cases_sha256"] = tune_cases_sha256
    (package_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("verifying")
    _verify(args.package, recipe, results)


if __name__ == "__main__":
    try:
        main()
    except _Unsupported as e:
        sys.exit(f"unsupported Inductor output: {e}")

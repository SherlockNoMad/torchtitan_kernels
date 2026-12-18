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
runs its forward and backward once (forward only if no output requires grad,
e.g. no input does). It captures Inductor's output -- the
forward and backward wrapper code, its Triton kernels, and the shape guards the
compile recorded -- and writes one standalone module per specialization (format
in ``runtime.py``). The reference's non-tensor arguments compile as
constants, so a specialization holds one set of their values. It then tunes
each pointwise kernel's launch config: at every shape in ``TUNE_CASES``, and
at each specialization's own compile case if ``TUNE_CASES`` doesn't list it,
it times the configs that give the kernel's exact output, and writes the one
closest to the fastest at every shape into the module. It checks the frozen module bitwise
against the compiled reference on the same inputs, checks that every shape in
``VERIFY_CASES`` dispatches to a specialization and (if that specialization
declares ``is_bitwise``) is bitwise identical to the native reference, and records the
target and file hashes in ``manifest.json``.

Usage, on the GPU the kernel is for::

    python -m torchtitan_kernels.kernels.inductor_triton.generate \\
        torchtitan_kernels.kernels.inductor_triton.attn_output_gate

``recipe.py`` defines ``REFERENCE`` (the op's native reference), ``NUMERICS``
(what the interface declares for this backend, which every specialization
guarantees), ``INDUCTOR_CONFIG``,
``SPECIALIZATIONS`` (name -> case: the size hints and scalar values a
specialization compiles at), ``TUNE_CASES`` (cases to tune
launch configs at: the models' shapes, at the token counts they run),
``VERIFY_CASES`` (cases to check at), ``make_primals(**kwargs)`` (the reference's
positional arguments, in order: tensors, and any non-tensor ones; tensors that
take a gradient require grad), and
optionally ``SPECIALIZATION_NUMERICS`` (specialization name -> the
``Numerics`` that specialization declares, for every input it can run, when
it guarantees more than ``NUMERICS``; default none), ``STATIC_DIMS``
(``(input index, dim)`` pairs to compile as
constants, indexing the tensor arguments; default none),
``SPECIALIZATION_STATIC_DIMS`` (specialization name -> more such pairs for that
specialization alone, e.g. a dim every model fixes, next to a dynamic
specialization for the rest; default none), ``SPECIALIZATION_MIN_SIZES``
(specialization name -> ``{(input index, dim): size}``: that specialization
compiles knowing those dims are at least this large, and runs only such
inputs; default none), ``SPECIALIZATION_MULTIPLE_OF`` (the same, for dims
that are multiples of a size, e.g. 16 so that Triton vectorizes the loads
along a symbolic row; a key ``(input index, "stride", dim)`` makes it a
stride, e.g. a view's row stride; default none) and
``DECOMPOSITIONS`` (aten op ->
decomposition, on top of Inductor's and ``_SCALAR_DECOMPOSITIONS``, e.g. to
round as an eager kernel does; default none) and ``REDUCTION_ORDER``
(``"inductor"``, the default, or ``"aten"``: every reduction is a row
reduction over a static size that adds in the order ATen's CUDA reduction
does at 16 rows or more, launched in ATen's layout, tuned only over knobs
that keep that order, and checked against native instead of the compiled
reference, on several draws; see ``_make_aten_order``). A case is ``make_primals``
kwargs, plus ``scalars``, the reference's keyword arguments, if it takes any
(e.g. ``scalars={"alpha": 1.702, "limit": 7.0}``).

Inductor splits a reduction with few outputs over many rows (a weight
gradient's sum over tokens) into partial sums, as many as suit the
specialization's size hint, and the frozen kernels keep that count at every
size. For large token counts a recipe can add a copy compiled at one, with
``SPECIALIZATION_MIN_SIZES`` on the token dim, listed before the
specialization it takes those inputs from: of the fitting specializations
with the fewest symbols, the runtime runs the first listed. Its sums over
tokens add in another order, so they change across the boundary; each
token's outputs must not if the backend claims batch invariance, which the
op's batch-invariance test checks given a case above the boundary.
"""

import argparse
import ast
import builtins
import gc
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import pprint
import re
import statistics
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import sympy
import torch
import torch._functorch.config
import torch._inductor.config
import torch.fx.experimental._config
import triton
import triton.language as tl
from torch._decomp import decompositions as aten_decompositions
from torch._guards import TracingContext
from torch._higher_order_ops.associative_scan import associative_scan_op
from torch._inductor.codecache import PyCodeCache
from torch._inductor.compile_fx import compile_fx
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.output_code import CompiledFxGraph
from torch._inductor.runtime import triton_helpers
from torch._inductor.runtime.triton_heuristics import CachingAutotuner
from torch._inductor.utils import run_and_get_code
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._sympy.printers import PythonPrinter
from triton.language.extra import libdevice

from torchtitan_kernels.kernels.inductor_triton import runtime

_HELPERS = {
    "as_layout",
    "assert_size_stride",
    "assert_size_stride_grouped",
    "empty_strided_cuda",
    "reinterpret_tensor",
}
_SYMBOL = re.compile(r"^[su]\d+$")
# How Inductor's wrapper reads a complex input (see "Complex tensors").
_VIEW_AS_REAL = "torch.ops.aten.view_as_real.default"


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
    # Triton's launch specializes an int argument equal to 1 as a constant, as
    # Inductor does for a full reduction's xnumel; other constants it doesn't.
    constants = meta.get("constants", {}).values()
    if any(v != 1 for v in constants) or getattr(config, "num_ctas", 1) != 1:
        raise _Unsupported(f"{autotuner.fn.__name__}: constants or num_ctas")
    # The runtime launches a mix-order reduction's grid of one program per
    # RSPLIT_SIZE rows, not the one over row groups.
    if autotuner.inductor_meta.get("mix_order_row_groups"):
        raise _Unsupported(f"{autotuner.fn.__name__}: mix-order row groups")
    options = {
        "enable_fp_fusion": meta.get("enable_fp_fusion", True),
        "launch_pdl": meta.get("launch_pdl", False),
    }
    if meta.get("disable_ftz", False):
        options["enable_reflect_ftz"] = False
    if getattr(config, "maxnreg", None) is not None:
        options["maxnreg"] = config.maxnreg
    if "tl.device_assert(" in autotuner.fn.src:
        # Inductor's bounds checks on indices loaded from an input. Triton
        # compiles them only with debug on, as Inductor does.
        options["debug"] = True
    return {
        "grid": autotuner.inductor_meta["grid_type"],
        "num_warps": config.num_warps,
        "num_stages": config.num_stages,
        "options": options,
        "constexprs": dict(config.kwargs),
    }


def _jit_options(autotuner: CachingAutotuner) -> dict[str, list[str]]:
    """``@triton.jit`` options that make Triton specialize the kernel's
    arguments as Inductor compiled them.

    At launch, Triton specializes an int argument on its value (a multiple of
    16, or 1) and a pointer on its alignment, unless told not to; Inductor
    compiled only the specializations its ``triton_meta`` lists. Another
    specialization can change the kernel's layout, and with it the order in
    which a reduction adds.
    """
    meta = autotuner.triton_meta
    specialized = set(meta.get("constants", {}))
    names = list(meta["signature"])
    for path, attrs in meta["configs"][0].items():
        if len(path) != 1 or attrs != [["tt.divisibility", 16]]:
            raise _Unsupported(f"{autotuner.fn.__name__}: argument attributes {attrs}")
        specialized.add(names[path[0]])
    unspecialized = [n for n in names if n not in specialized]
    options = {
        "do_not_specialize": [
            n for n in unspecialized if meta["signature"][n][0] in "iu"
        ],
        "do_not_specialize_on_alignment": [
            n for n in unspecialized if meta["signature"][n].startswith("*")
        ],
    }
    return {k: v for k, v in options.items() if v}


_NUMEL_ARG = re.compile(r"[xyz]numel|r\d+_numel")


def _with_int64_args(src: str, autotuner: CachingAutotuner) -> str:
    """``src`` with each int argument Inductor compiled as int64 annotated
    ``tl.int64``, if the kernel is int64-indexed.

    At launch, Triton types an unannotated int argument by its value: int32
    below 2^31. An int64-indexed kernel's index math then wraps where
    Inductor's int64 size didn't: ple_gate's ``(r0_2 + 2560*x3) % (10240*ks0)``
    with ``ks0`` 209716 tokens.

    An int32-indexed kernel (Inductor types its numel arguments with the
    kernel's index dtype) keeps its int arguments int32, although Inductor
    types its ``ks*`` arguments int64 too, in case a product of them passes
    2^31. Its specialization's guards keep every numel below 2^31, so its sizes
    and their products in the index math fit, and int64 math costs:
    grouped_offset_rmsnorm's D = 2560 forward indexes ``(r0_1 + 2560*x0) %
    (10240*ks0)``, 501 us at 64k tokens with ``ks0`` int64, 417 us int32.
    TODO: Inductor keeps that modulo with T dynamic, though ``x0 < 4*ks0``
    bounds the dividend (static shapes drop it: 382 us); simplifying
    ModularIndexing with the index variables' ranges would drop it.
    """
    signature = autotuner.triton_meta["signature"]
    numel_types = {ty for name, ty in signature.items() if _NUMEL_ARG.fullmatch(name)}
    if not numel_types:
        raise _Unsupported(f"{autotuner.fn.__name__}: no numel argument")
    if numel_types == {"i32"}:
        return src
    names = [n for n, ty in signature.items() if ty == "i64"]
    header, sep, body = src.partition("\n")
    if not header.endswith("):"):
        raise _Unsupported(f"{autotuner.fn.__name__}: a multi-line def")
    for name in names:
        header, found = re.subn(rf"\b{name}(?=[,)])", f"{name}: tl.int64", header)
        if found != 1:
            raise _Unsupported(f"{autotuner.fn.__name__}: no argument {name}")
    return header + sep + body


# ---------------------------------------------------------------------------
# Complex tensors.
# ---------------------------------------------------------------------------

# Inductor generates no code for complex tensors: every op on one, views
# included, runs as an ATen fallback. These decompositions rewrite the complex
# ops the references use as the same op on the tensor's float view
# (``view_as_real``, a trailing dim of 2), and _cancel_complex_views then
# drops the ``view_as_complex`` / ``view_as_real`` pairs they leave between
# ops, so the graph computes on float tensors only. A complex input is read
# through its ``view_as_real``, the one ATen call left in the wrapper.
# TODO: Inductor should lower complex ops to Triton itself (upstream); then
# drop these.


def _complex_mul(a: torch.Tensor, b: Any) -> Any:
    if not (a.is_complex() and isinstance(b, torch.Tensor) and b.is_complex()):
        return NotImplemented
    a_real, b_real = torch.view_as_real(a), torch.view_as_real(b)
    ar, ai = a_real[..., 0], a_real[..., 1]
    br, bi = b_real[..., 0], b_real[..., 1]
    # c10::complex's (ar*br - ai*bi) + (ar*bi + ai*br)i, contracted as nvcc
    # compiles it for eager CUDA: fma(ar, br, -(ai*bi)) and fma(ai, br, ar*bi);
    # any other rounding differs from eager. Written as addcmul, which Inductor
    # lowers to that FMA and, unlike its fma prim, its partitioner can
    # recompute in the backward instead of saving.
    real = torch.ops.aten.addcmul(-(ai * bi), ar, br)
    imag = torch.ops.aten.addcmul(ar * bi, ai, br)
    return torch.view_as_complex(torch.stack([real, imag], dim=-1))


def _complex_conj(c: torch.Tensor) -> Any:
    # Also in the backward of a complex mul (grad * other.conj()).
    if not c.is_complex():
        return NotImplemented
    c_real = torch.view_as_real(c)
    return torch.view_as_complex(torch.stack([c_real[..., 0], -c_real[..., 1]], -1))


def _complex_index(c: torch.Tensor, indices: list[Any]) -> Any:
    if not c.is_complex():
        return NotImplemented
    c_real = torch.view_as_real(c)
    return torch.view_as_complex(torch.ops.aten.index.Tensor(c_real, indices))


def _complex_view(c: torch.Tensor, size: list[Any]) -> Any:
    if not c.is_complex():
        return NotImplemented
    return torch.view_as_complex(torch.view_as_real(c).view(*size, 2))


def _complex_slice(
    c: torch.Tensor, dim: int = 0, start: Any = None, end: Any = None, step: int = 1
) -> Any:
    if not c.is_complex():
        return NotImplemented
    c_real = torch.view_as_real(c)
    return torch.view_as_complex(
        torch.ops.aten.slice.Tensor(c_real, dim % c.dim(), start, end, step)
    )


_COMPLEX_DECOMPOSITIONS = {
    torch.ops.aten.mul.Tensor: _complex_mul,
    torch.ops.aten._conj.default: _complex_conj,
    torch.ops.aten.index.Tensor: _complex_index,
    torch.ops.aten.view.default: _complex_view,
    torch.ops.aten.slice.Tensor: _complex_slice,
}


def _cancel_complex_views(graph: torch.fx.Graph) -> None:
    """Replace ``view_as_real(view_as_complex(x))`` by ``x`` (same sizes and
    strides). Runs on the joint graph, so the partitioner saves no complex
    tensor for backward."""
    for node in graph.find_nodes(
        op="call_function", target=torch.ops.aten.view_as_real.default
    ):
        (source,) = node.args
        if source.target is torch.ops.aten.view_as_complex.default:
            node.replace_all_uses_with(source.args[0])
    graph.eliminate_dead_code()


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
            # Inductor's checks on a complex input's float view: its layout
            # follows from the input's, and Triton specializes on alignment.
            if func in ("assert_tensor_metadata", "assert_alignment") and ast.unparse(
                node.value.args[-1]
            ) == repr(_VIEW_AS_REAL):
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
    helpers: dict[str, str]  # name -> source of a function a kernel calls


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


def _parse(
    code: str,
    autotuners: dict[str, CachingAutotuner],
    bound: frozenset[str] = frozenset(),
) -> _Graph:
    """``bound``: symbols set before the graph runs (for the backward, those
    the forward derives from the inputs)."""
    tree = ast.parse(code)
    lines = code.splitlines()
    kernels = []
    helpers = {}
    call = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(
            ast.unparse(d) == "triton.jit" for d in node.decorator_list
        ):
            src = ast.get_source_segment(code, node).strip()
            if node.name.startswith("_triton_helper_fn"):
                # A function Inductor lifted out of a kernel (a scan's
                # combine function); the kernel calls it.
                helpers[node.name] = src
                continue
            # Inductor's wrapper suffixes a kernel's helpers with the kernel's
            # name; the loaded kernel calls them by their own names.
            key = re.sub(rf"\b(_triton_helper_fn\w*)_{node.name}\b", r"\1", src)
            autotuner = autotuners.get(key)
            if autotuner is None:
                raise _Unsupported(f"no loaded kernel matches {node.name}")
            # Inductor's heuristic for the kernel: pointwise, reduction,
            # persistent_reduction, ...
            (heuristic,) = [
                ast.unparse(d.func)
                for d in node.decorator_list
                if isinstance(d, ast.Call)
                and ast.unparse(d.func).startswith("triton_heuristics.")
            ]
            kind = heuristic.removeprefix("triton_heuristics.")
            first = min(d.lineno for d in node.decorator_list)
            comments = [
                line[2:]
                for line in lines[max(0, first - 40) : first]
                if line.startswith("# Topologically Sorted Source Nodes")
            ]
            kernels.append(
                {
                    "name": node.name,
                    "src": _with_int64_args(src, autotuner),
                    "comment": comments[-1] if comments else None,
                    "kind": kind,
                    "launch": _launch_config(autotuner),
                    # A pointwise kernel computes each element alone, so
                    # Triton's extra specializations change only its vector
                    # width, not its bits; Inductor's (none for a dynamic size)
                    # made attn_output_gate's kernels 1.3-1.4x slower.
                    "jit": {} if kind == "pointwise" else _jit_options(autotuner),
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
        s
        for s in used & symbols
        if s not in derivations and s not in bound and not _is_alias(s, kept)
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
                # max: sympy's Max in a size, such as max(1, s0 // 2) for a
                # dim halved by view_as_complex; math.floor: sympy's floor, such
                # as a mix-order reduction's number of row splits.
                if not (
                    func.split(".")[0] in _HELPERS | kernel_names | {"max"}
                    or func.startswith("torch.")
                    or func == "math.floor"
                    # The zero-filled scratch of a split scan.
                    or re.fullmatch(r"workspace_\d+\.zero_", func)
                    or _is_workspace_sum(node.func)
                ):
                    raise _Unsupported(f"call to {func} in Inductor wrapper")

    elts = ret.value.elts if isinstance(ret.value, ast.Tuple) else [ret.value]
    # A complex input's float view, saved for backward: returned, it would
    # alias the input, so the backward rebuilds it from the input instead.
    input_views = {
        stmt.targets[0].id: stmt.value
        for stmt in kept
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func) == _VIEW_AS_REAL
    }
    elts = [input_views.get(e.id, e) if isinstance(e, ast.Name) else e for e in elts]
    returns = [_return_entry(e, tensor_args, symbols) for e in elts]
    return _Graph(
        kernels, arg_names, tensor_args, layouts, derivations, kept, returns, helpers
    )


def _is_workspace_sum(func: ast.expr) -> bool:
    """Whether ``func`` is a view or sum of a workspace buffer: a mix-order
    reduction's wrapper adds the kernel's per-split partial sums with
    ``workspace_0[a:b].view(n, d).sum(dim=0).view([1, d])``, an eager ATen
    sum, deterministic for a given shape."""
    while isinstance(func, ast.Attribute) and func.attr in ("view", "sum"):
        func = func.value
        if isinstance(func, ast.Call):
            func = func.func
        elif isinstance(func, ast.Subscript):
            func = func.value
    return isinstance(func, ast.Name) and bool(re.fullmatch(r"workspace_\d+", func.id))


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
    # A symbolic size, or an expression of them (``s2 // 2``) saved for
    # backward. Neither is passed on: the backward recomputes what it uses from
    # tensor shapes, and _parse rejects a saved size it would read instead.
    names = [n.id for n in ast.walk(node) if isinstance(n, ast.Name)]
    if names and all(n in symbols or _SYMBOL.match(n) for n in names):
        return ("sym",)
    base = node
    if isinstance(node, ast.Call) and ast.unparse(node.func) in (
        "reinterpret_tensor",
        _VIEW_AS_REAL,
    ):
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


def _reinterpret_view(expr: str) -> tuple[str, tuple, tuple, int | str] | None:
    """``(base, sizes, strides, storage_offset)`` if ``expr`` is a
    ``reinterpret_tensor`` view, the offset counted from ``base``'s."""
    node = ast.parse(expr, mode="eval").body
    if not (
        isinstance(node, ast.Call) and ast.unparse(node.func) == "reinterpret_tensor"
    ):
        return None
    base, sizes, strides, offset = node.args
    return (
        ast.unparse(base),
        tuple(_int_or_expr(ast.unparse(s)) for s in sizes.elts),
        tuple(_int_or_expr(ast.unparse(s)) for s in strides.elts),
        _int_or_expr(ast.unparse(offset)),
    )


# ---------------------------------------------------------------------------
# REDUCTION_ORDER "aten": row reductions that add in ATen's order.
# ---------------------------------------------------------------------------

# ATen's CUDA reduction (Reduce.cuh) of a contiguous row of N elements, at 16
# rows or more (setReduceConfig): a row has 32 lanes (one warp; a block holds 16
# rows), or 512 (16 warps) once ceil(N / 32) >= 256. Rows of 128 elements or
# more load vectors of 16 bytes (VEC = 4 fp32 or 8 bf16/fp16 values), keeping
# one accumulator per vector element: lane x of a row reads vectors x,
# x + lanes, x + 2 * lanes, ..., and at the end adds its VEC accumulators in a
# chain, ((a0 + a1) + a2) + a3; then the lanes combine in a tree. Shorter rows
# aren't vectorized (VEC 1). A looped Triton reduction with R0_BLOCK =
# lanes * VEC, one warp per row, adds in the same order, except that tl.sum
# adds a thread's VEC elements as a tree; aten_order_sum_vec{VEC} chains them.
_ATEN_ROW_LANES = 32
_ATEN_SPLIT_ROW_LANES = 512
# setReduceConfig's max_values_per_thread: past it, 16 warps share a row.
_ATEN_MAX_VALUES_PER_LANE = 256
# setReduceConfig vectorizes a row of at least this many elements.
_ATEN_MIN_VECTORIZED_ROW = 128
_ATEN_VECTOR_BYTES = 16
# Below 16 rows a block holds fewer rows and gives each more lanes; such
# calls get no specialization (the caller runs native).
_ATEN_MIN_ROWS = 16
# A reduction over a strided dim of fewer than 256 elements: each thread adds
# one output's elements into 4 accumulators in turn (Reduce.cuh's vt0), then
# chains them; how many outputs a program or warp holds doesn't matter.
_ATEN_ROUND_ROBIN = 4
_ATEN_STRIDED_ROWS = (64, 128, 256, 512, 1024)
_ATEN_STRIDED_WARPS = (4, 8)
# Order-preserving knobs the tuner varies: rows per program (one warp each),
# the epilogue loop's block (R0_BLOCK2) and the reduction loop's unroll factor.
_ATEN_ROWS = (1, 2, 4, 8, 16)
_ATEN_EPILOGUE_BLOCKS = (512, 1024, 2048, 4096)
_ATEN_SPLIT_EPILOGUE_BLOCKS = (2048, 4096, 8192)
_ATEN_UNROLLS = (1, 8)

# Input seeds of the draws, besides generation's, that each specialization must
# match native on: with ATen's layout before tuning, and with the tuned configs.
_ATEN_VERIFY_SEEDS = (2, 4)

_R0_LOOP = "for r0_offset in tl.range(0, r0_numel, R0_BLOCK):"
_STATIC_R0_NUMEL = re.compile(r"^\s*r0_numel = (\d+)$", re.M)
_ACCUMULATED_SUM = re.compile(r"^(\s*)(tmp\d+) = tl\.sum\((_tmp\d+), 1\)\[:, None\]$")
_ACCUMULATOR_UPDATE = re.compile(r"^\s*_tmp\d+ = ")


def _aten_order(recipe: ModuleType) -> bool:
    """Whether ``recipe`` asks for row reductions in ATen's order."""
    order = getattr(recipe, "REDUCTION_ORDER", "inductor")
    if order not in ("inductor", "aten"):
        raise SystemExit(f"REDUCTION_ORDER must be 'inductor' or 'aten', not {order!r}")
    return order == "aten"


def _aten_order_sum_src(vec: int) -> str:
    """A ``@triton.jit`` helper: the row sums of an ``[XBLOCK, R0_BLOCK]``
    accumulator, each lane's ``vec`` adjacent elements added in a chain, then
    ``tl.sum`` across lanes."""
    levels = vec.bit_length() - 1
    lines = [
        f"a = tl.reshape(acc, [acc.shape[0], acc.shape[1] // {vec}{', 2' * levels}])"
    ]
    parts: dict[int, str] = {}

    def split(name: str, bit: int, position: int) -> None:
        # tl.split takes the last dim, the lowest position bit left.
        if bit == levels:
            parts[position] = name
            return
        lines.append(f"{name}_0, {name}_1 = tl.split({name})")
        split(f"{name}_0", bit + 1, position)
        split(f"{name}_1", bit + 1, position + 2**bit)

    split("a", 0, 0)
    chain = parts[0]
    for position in range(1, vec):
        chain = f"({chain} + {parts[position]})"
    body = "".join(f"    {line}\n" for line in [*lines, f"return tl.sum({chain}, 1)"])
    return (
        "# TODO: a workaround for Triton's missing sequential in-thread reduction\n"
        "# ordering (tl.sum adds a thread's elements as a tree; no upstream issue\n"
        "# yet): chain each lane's elements as ATen does, then sum across lanes.\n"
        f"@triton.jit\ndef aten_order_sum_vec{vec}(acc):\n{body.rstrip()}"
    )


class _EagerReductions(TorchDispatchMode):
    """Records the sums and means an eager run dispatches: ``found`` maps a
    reduced size to the (input element size, whether it reduces the input's
    contiguous last dims, output dtype) of each reduction over that many
    elements."""

    def __init__(self) -> None:
        super().__init__()
        self.found: dict[int, set[tuple[int, bool, torch.dtype]]] = {}

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        out = func(*args, **(kwargs or {}))
        if func in (torch.ops.aten.sum.dim_IntList, torch.ops.aten.mean.dim):
            x, dims = args[0], args[1]
            dims = sorted(range(x.dim()) if not dims else {d % x.dim() for d in dims})
            size = math.prod(x.shape[d] for d in dims)
            inner = dims == list(range(x.dim() - len(dims), x.dim())) and all(
                x.stride(d) == math.prod(x.shape[d + 1 :]) for d in dims
            )
            self.found.setdefault(size, set()).add((x.element_size(), inner, out.dtype))
        return out


def _make_aten_order(
    kernel: dict[str, Any], eager: dict[int, set[tuple[int, bool, torch.dtype]]]
) -> None:
    """Rewrite ``kernel`` (a looped row reduction over a static size) to add in
    ATen's order, and set ATen's launch layout (one row per warp). ``eager``:
    ``_EagerReductions.found`` from native's run, which tells the dtype and
    layout ATen reduced each size in."""
    name, src = kernel["name"], kernel["src"]
    if kernel["kind"] != "reduction" or set(kernel["launch"]["constexprs"]) != {
        "XBLOCK",
        "R0_BLOCK",
    }:
        raise _Unsupported(
            f"{name}: a {kernel['kind']} kernel; REDUCTION_ORDER 'aten' takes looped "
            "row reductions (INDUCTOR_CONFIG triton.persistent_reductions False, "
            "no mix-order reduction)"
        )
    numel = _STATIC_R0_NUMEL.search(src)
    if numel is None:
        raise _Unsupported(
            f"{name}: reduces over a dynamic dim (a sum over tokens, such as a "
            "weight gradient); ATen's order there changes with the size, so the "
            "interface computes it natively"
        )
    size = int(numel.group(1))
    layouts = eager.get(size, set())
    if len(layouts) != 1:
        raise _Unsupported(
            f"{name}: native runs {len(layouts)} kinds of reduction over {size} "
            "elements; their ATen layout can't be told apart"
        )
    ((itemsize, inner, out_dtype),) = layouts
    if not inner:
        if size >= _ATEN_MAX_VALUES_PER_LANE:
            raise _Unsupported(f"{name}: native splits a strided dim of {size}")
        # One thread per output (lanes 1), at any number of outputs.
        vec, lanes, min_rows = _ATEN_ROUND_ROBIN, 1, 1
    else:
        vec = _ATEN_VECTOR_BYTES // itemsize
        if size < _ATEN_MIN_VECTORIZED_ROW:
            vec = 1
        elif size % vec:
            raise _Unsupported(
                f"{name}: rows of {size} x {itemsize} bytes aren't whole 16-byte "
                "vectors, which ATen shifts per row; leave them to native"
            )
        lanes, min_rows = _ATEN_ROW_LANES, _ATEN_MIN_ROWS
        if -(-size // _ATEN_ROW_LANES) >= _ATEN_MAX_VALUES_PER_LANE:
            lanes = _ATEN_SPLIT_ROW_LANES
            if -(-size // _ATEN_SPLIT_ROW_LANES) >= _ATEN_MAX_VALUES_PER_LANE:
                # ATen also splits such a row across CTAs while its blocks
                # don't fill the GPU: rows <= SMs x (max threads per SM / 512).
                device = torch.cuda.get_device_properties(torch.cuda.current_device())
                blocks_per_sm = device.max_threads_per_multi_processor // lanes
                min_rows = device.multi_processor_count * blocks_per_sm + 1
        if size < lanes:
            raise _Unsupported(f"{name}: rows of {size} use fewer than 32 lanes")
    r0_block = lanes * vec
    lines = src.split("\n")
    sums = [i for i, line in enumerate(lines) if _ACCUMULATED_SUM.match(line)]
    accumulators = [_ACCUMULATED_SUM.match(lines[i]).group(3) for i in sums]
    if not sums or any(
        f"{a} = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)" not in src
        for a in accumulators
    ):
        raise _Unsupported(f"{name}: not a sum of fp32 accumulators")
    for i in sums:
        indent, out, acc = _ACCUMULATED_SUM.match(lines[i]).groups()
        if vec > 1:
            lines[i] = f"{indent}{out} = aten_order_sum_vec{vec}({acc})[:, None]"
        if out_dtype in (torch.bfloat16, torch.float16):
            # Eager's sum returns bf16 (fp16); strict_pointwise keeps a fused
            # sum in fp32 for its consumers.
            low = "tl.bfloat16" if out_dtype == torch.bfloat16 else "tl.float16"
            lines = [
                re.sub(
                    rf"^(\s*tmp\d+) = {out}\.to\(tl\.float32\)$",
                    rf"\1 = {out}.to({low}).to(tl.float32)",
                    line,
                )
                for line in lines
            ]
    # Each loop over the row: one that accumulates gets unrolled (its adds stay
    # in order); one after the last sum (the epilogue, which only reads the
    # sums) gets its own block, R0_BLOCK2.
    epilogue = False
    for start in reversed(range(len(lines))):
        header = lines[start]
        if header.strip() != _R0_LOOP:
            continue
        indent = header[: len(header) - len(header.lstrip())]
        end = start + 1
        while end < len(lines) and (
            not lines[end].strip() or lines[end].startswith(indent + " ")
        ):
            end += 1
        body = lines[start + 1 : end]
        if any(_ACCUMULATOR_UPDATE.match(line) for line in body):
            lines[start] = header.replace(
                "R0_BLOCK):", "R0_BLOCK, loop_unroll_factor=UNROLL):"
            )
        elif start > sums[-1]:
            epilogue = True
            renamed = [
                re.sub(
                    r"\br0_base\b", "r0_base2", re.sub(r"\bR0_BLOCK\b", "R0_BLOCK2", s)
                )
                for s in lines[start:end]
            ]
            lines[start:end] = [
                f"{indent}r0_base2 = tl.arange(0, R0_BLOCK2)[None, :]",
                *renamed,
            ]
    params = "R0_BLOCK : tl.constexpr, UNROLL : tl.constexpr"
    if epilogue:
        params = (
            "R0_BLOCK : tl.constexpr, R0_BLOCK2 : tl.constexpr, UNROLL : tl.constexpr"
        )
    signature = "R0_BLOCK : tl.constexpr):"
    if signature not in lines[0]:
        raise _Unsupported(f"{name}: unexpected signature {lines[0]}")
    lines[0] = lines[0].replace(signature, f"{params}):")
    kernel["src"] = "\n".join(lines)
    kernel["aten_order"] = {
        "size": size,
        "lanes": lanes,
        "epilogue": epilogue,
        "min_rows": min_rows,
    }
    strided = lanes == 1
    kernel["launch"]["num_warps"] = (
        _ATEN_STRIDED_WARPS[0] if strided else max(1, lanes // 32)
    )
    kernel["launch"]["num_stages"] = 1
    kernel["launch"]["constexprs"] = {
        "XBLOCK": _ATEN_STRIDED_ROWS[0] if strided else 1,
        "R0_BLOCK": r0_block,
        **({"R0_BLOCK2": r0_block} if epilogue else {}),
        "UNROLL": 1,
    }


def _kernel_xnumel(graph: _Graph, kernel: dict[str, Any]) -> str:
    """The expression ``graph``'s wrapper passes ``kernel`` as ``xnumel``."""
    params = [a.arg for a in ast.parse(kernel["src"]).body[0].args.args]
    calls = [
        node
        for stmt in graph.body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == f"{kernel['name']}.run"
    ]
    if len(calls) != 1:
        raise _Unsupported(f"{kernel['name']}: launched {len(calls)} times")
    xnumel = calls[0].args[params.index("xnumel")]
    # Inductor may name it first (``{kernel}_xnumel = 4*s33``).
    assigned = {
        stmt.targets[0].id: stmt.value
        for stmt in graph.body
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)
    }
    if isinstance(xnumel, ast.Name) and xnumel.id in assigned:
        xnumel = assigned[xnumel.id]
    return ast.unparse(xnumel)


def _aten_order_candidates(kernel: dict[str, Any]) -> list[dict[str, int]]:
    """``kernel``'s launch configs that keep ATen's order (as set by
    ``_make_aten_order``, first)."""
    config = _launch_config_of(kernel["launch"])
    layout = kernel["aten_order"]
    split = layout["lanes"] == _ATEN_SPLIT_ROW_LANES
    strided = layout["lanes"] == 1
    # (rows per program, warps): a warp per row, a row's 16 warps, or for a
    # strided dim any.
    if strided:
        tiles = [(r, w) for r in _ATEN_STRIDED_ROWS for w in _ATEN_STRIDED_WARPS]
    elif split:
        tiles = [(1, config["num_warps"])]
    else:
        tiles = [(r, r) for r in _ATEN_ROWS]
    blocks = [None]
    if layout["epilogue"]:
        whole_row = 1 << (layout["size"] - 1).bit_length()
        blocks = [
            b
            for b in (_ATEN_SPLIT_EPILOGUE_BLOCKS if split else _ATEN_EPILOGUE_BLOCKS)
            if b <= whole_row
        ] or [config["R0_BLOCK"]]
    found = [config]
    for r, warps in tiles:
        for block in blocks:
            for unroll in _ATEN_UNROLLS:
                candidate = {
                    "num_warps": warps,
                    "num_stages": 1,
                    "XBLOCK": r,
                    "R0_BLOCK": config["R0_BLOCK"],
                    **({} if block is None else {"R0_BLOCK2": block}),
                    "UNROLL": unroll,
                }
                if candidate not in found:
                    found.append(candidate)
    return found


# A use in Inductor's kernels of a helper from triton_helpers.
_TRITON_HELPER = re.compile(r"\btriton_helpers\.(\w+)")


def _copy_triton_helpers(names: set[str]) -> list[str]:
    """The source of the ``@triton.jit`` helpers ``names`` from Inductor's
    ``triton_helpers``, and of the helpers they use, each renamed
    ``triton_helpers_<name>``.

    Generated modules hold these copies instead of importing
    ``torch._inductor``, so their kernels don't change with the installed
    PyTorch. They may use ``tl``, ``libdevice`` and ``math`` (Triton's, which
    generated modules call ``tl_math``); a helper that uses another global
    raises ``_Unsupported``.
    """
    module = vars(triton_helpers)
    copies = {}
    pending = sorted(names)
    while pending:
        name = pending.pop()
        if name in copies:
            continue
        fn = module.get(name)
        if (
            not isinstance(fn, triton.runtime.JITFunction)
            or fn.__globals__ is not module
        ):
            raise _Unsupported(f"triton_helpers.{name} is not a @triton.jit function")
        node = ast.parse(fn.src).body[0]
        local = {n.arg for n in ast.walk(node) if isinstance(n, ast.arg)} | {
            n.id
            for n in ast.walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        uses = []  # (line, column, prefix) of each name to rename
        for n in ast.walk(node):
            if not isinstance(n, ast.Name) or n.id in local:
                continue
            value = module.get(n.id)
            if value is tl or (n.id == "libdevice" and value is libdevice):
                continue
            if value is tl.math:
                uses.append((n.lineno, n.col_offset, "tl_"))
            elif isinstance(value, triton.runtime.JITFunction):
                uses.append((n.lineno, n.col_offset, "triton_helpers_"))
                pending.append(n.id)
            elif n.id in module or not hasattr(builtins, n.id):
                raise _Unsupported(
                    f"triton_helpers.{name} uses {n.id}, which generate doesn't copy"
                )
        lines = fn.src.splitlines(keepends=True)
        for line, column, prefix in sorted(uses, reverse=True):
            text = lines[line - 1]
            lines[line - 1] = text[:column] + prefix + text[column:]
        src = re.sub(rf"\bdef {name}\(", f"def triton_helpers_{name}(", "".join(lines))
        copies[name] = (
            f"# torch._inductor.runtime.triton_helpers.{name}, copied.\n"
            f"@triton.jit\n{src.strip()}"
        )
    return [copies[name] for name in sorted(copies)]


def _render(
    recipe: ModuleType,
    spec: str,
    forward: _Graph,
    backward: _Graph | None,
    primal_names: list[str],
    args: list[Any],
    kwargs: dict[str, Any],
    outputs_require_grad: list[bool],
    shape_env: ShapeEnv,
) -> str:
    """Render a generated module; ``primal_names`` are the forward's tensor
    arguments in the order the kernel passes the inputs, ``args`` and
    ``kwargs`` the reference's arguments, and ``backward`` is None if no output
    requires grad."""
    entries = [e for e in forward.returns if e != ("sym",)]
    backward_args = [] if backward is None else backward.tensor_args
    saved_names = [a for a in backward_args if not a.startswith("tangents_")]
    tangent_names = [a for a in backward_args if a.startswith("tangents_")]
    num_outputs = len(outputs_require_grad)
    # The backward takes a tangent for each output that requires grad, in order.
    tangents = [i for i, requires in enumerate(outputs_require_grad) if requires]
    if len(tangents) != len(tangent_names):
        raise _Unsupported("a backward without one tangent per output requiring grad")
    # An output that is a view of an input (split's) can't be a custom op's
    # output: the runtime rebuilds it from the input, as AOTAutograd does.
    output_views = {}  # output index -> (input index, sizes, strides, offset)
    for i, e in enumerate(entries[:num_outputs]):
        if e is not None and e[0] == "out":
            continue
        view = None if e is None else _reinterpret_view(e[2])
        if view is None or view[0] != e[1]:
            raise _Unsupported(
                f"a reference output that aliases an input other than as its view: {e}"
            )
        output_views[i] = (primal_names.index(e[1]), *view[1:])
    forward_outs, forward_index = _unique(
        [e[1] for e in entries if e is not None and e[0] == "out"]
    )
    out_position = {
        i: forward_index[k]
        for k, i in enumerate(
            i for i, e in enumerate(entries) if e is not None and e[0] == "out"
        )
    }
    outputs = [
        ("view", *output_views[i]) if i in output_views else out_position[i]
        for i in range(num_outputs)
    ]

    grad_entries = [
        None if backward is None else backward.returns[forward.arg_names.index(name)]
        for name in primal_names
    ]
    # A gradient that is a tangent itself (x's in x + f(y)) can't be a custom
    # op's output; the runtime passes the tangent on, as eager autograd does.
    for i, e in enumerate(grad_entries):
        if e is not None and e[0] == "arg" and e[1] in tangent_names:
            if e[2] != e[1]:
                raise _Unsupported(f"a gradient that is a view of a tangent: {e[2]}")
            grad_entries[i] = ("tangent", tangent_names.index(e[1]))
    if any(e is not None and e[0] not in ("out", "tangent") for e in grad_entries):
        raise _Unsupported("gradients that alias the backward's inputs")
    # Gradients that are views of one buffer (cat's backward writes one
    # gradient and slices it into each input's) can't each be a custom op's
    # output: the backward returns the buffer once, and the runtime rebuilds
    # each view from it, so they alias as eager's do.
    views = {}  # input index -> (buffer, sizes, strides, storage offset)
    for i, e in enumerate(grad_entries):
        view = _reinterpret_view(e[1]) if e and e[0] == "out" else None
        if view is not None:
            views[i] = view
    # Buffers another gradient also reads, as a view or whole.
    bases = [view[0] for view in views.values()] + [
        e[1]
        for i, e in enumerate(grad_entries)
        if e and e[0] == "out" and i not in views
    ]
    views = {i: view for i, view in views.items() if bases.count(view[0]) > 1}
    # The runtime takes a view's storage offset from the buffer's start.
    allocated = {
        s.targets[0].id
        for s in ([] if backward is None else backward.body)
        if isinstance(s, ast.Assign)
        and isinstance(s.value, ast.Call)
        and ast.unparse(s.value.func) == "empty_strided_cuda"
    }
    if any(view[0] not in allocated for view in views.values()):
        raise _Unsupported("gradients that are views of a buffer's view")
    grad_outs, grad_index = _unique(
        [
            views[i][0] if i in views else e[1]
            for i, e in enumerate(grad_entries)
            if e is not None and e[0] == "out"
        ]
    )
    grads, k = [], 0
    for i, e in enumerate(grad_entries):
        if e is None or e[0] == "tangent":
            grads.append(e)
            continue
        grads.append(
            ("view", grad_index[k], *views[i][1:]) if i in views else grad_index[k]
        )
        k += 1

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

    # A forward-only op (no output requires grad) has no backward.
    kernels = forward.kernels + ([] if backward is None else backward.kernels)
    bwd = []
    if backward is not None:
        saved_exprs = []
        for i, e in enumerate(entries[num_outputs:], start=num_outputs):
            saved_exprs.append(
                e[2] if e[0] == "arg" else f"forward_outputs[{out_position[i]}]"
            )
        bwd += [
            "def backward(primals, forward_outputs, tangents):",
            f"    {', '.join(primal_names)}, = primals",
        ]
        bwd += [f"    {line}" for line in derivation_lines(forward)]
        if saved_names:
            bwd.append(f"    {', '.join(saved_names)}, = [{', '.join(saved_exprs)}]")
        bwd.append(f"    {', '.join(tangent_names)}, = tangents")
        bwd += [f"    {line}" for line in derivation_lines(backward)]
        for name in tangent_names:
            # A 0-d tangent (of a scalar output) has no layout to fix.
            if name in backward.layouts and backward.layouts[name][0]:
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

    # A storage offset Dynamo made symbolic (a view into a larger tensor, such
    # as the second half of a projection), by the reference's argument it
    # belongs to.
    offsets = {
        source.name: str(shape_env.replace(symbol))
        for symbol, sources in shape_env.var_to_sources.items()
        for source in sources
        if source.name.endswith(".storage_offset()")
    }
    params = [
        param
        for param, a in zip(inspect.signature(recipe.REFERENCE).parameters, args)
        if isinstance(a, torch.Tensor)
    ]
    primals = _tensors(args)
    inputs = []
    for param, name, p in zip(params, primal_names, primals):
        sizes, strides = forward.layouts.get(
            name, ([str(s) for s in p.shape], [str(s) for s in p.stride()])
        )
        offset = offsets.get(f"L['{param}'].storage_offset()")
        inputs.append(
            (
                tuple(_int_or_expr(s) for s in sizes),
                tuple(_int_or_expr(s) for s in strides),
                None if offset is None else _int_or_expr(offset),
                p.dtype,
            )
        )

    helpers = dict(forward.helpers)
    for name, src in ({} if backward is None else backward.helpers).items():
        if helpers.setdefault(name, src) != src:
            raise _Unsupported(f"forward and backward define different {name}")
    kernels = [_render_kernel(k) for k in kernels]
    body = "\n\n\n".join(
        [
            *(f"@triton.jit\n{src}" for src in helpers.values()),
            *_copy_triton_helpers(
                {n for k in kernels for n in _TRITON_HELPER.findall(k)}
            ),
            *(
                _aten_order_sum_src(vec)
                for vec in (4, 8)
                if any(f"aten_order_sum_vec{vec}(" in k for k in kernels)
            ),
            *(_TRITON_HELPER.sub(r"triton_helpers_\1", k) for k in kernels),
            "\n".join(fwd),
            *(["\n".join(bwd)] if bwd else []),
        ]
    )
    imports = ["import torch", "import triton", "import triton.language as tl"]
    if "math.floor(" in "\n".join(fwd + bwd):
        # Its own group: usort sorts the standard library before torch (and
        # ignores "# fmt: off").
        imports.insert(0, "import math\n")
    if "libdevice." in body:
        imports.append("from triton.language.extra import libdevice")
    helpers = sorted(_HELPERS | {"frozen_kernel"})
    # The symbols the runtime binds from the inputs (other entries are
    # expressions of them).
    symbols = {
        e
        for sizes, strides, offset, _ in inputs
        for e in (*sizes, *strides, offset)
        if isinstance(e, str) and e.isidentifier()
    }
    for what, g in [("an output", o) for o in outputs] + [
        ("a gradient", g) for g in grads
    ]:
        entries = (
            (*g[2], *g[3], g[4]) if isinstance(g, tuple) and g[0] == "view" else ()
        )
        names = {
            n.id
            for e in entries
            if isinstance(e, str)
            for n in ast.walk(ast.parse(e, mode="eval"))
            if isinstance(n, ast.Name)
        }
        if names - symbols:
            raise _Unsupported(f"{what} view uses sizes no input binds: {names}")
    guards = _guards(shape_env, symbols)
    # Also guarded by the compile (_with_size_facts), unless Dynamo found it
    # implied; the specialization runs only these inputs either way.
    min_sizes = getattr(recipe, "SPECIALIZATION_MIN_SIZES", {}).get(spec, {})
    for (index, dim), size in min_sizes.items():
        if (guard := f"{inputs[index][0][dim]} >= {size}") not in guards:
            guards.append(guard)
    # A row reduction in ATen's order matches ATen from its minimum row count
    # up (_make_aten_order); fewer rows get no specialization.
    for graph in [forward] + ([] if backward is None else [backward]):
        for kernel in graph.kernels:
            if "aten_order" not in kernel:
                continue
            rows = _kernel_xnumel(graph, kernel)
            names = {n.id for n in ast.walk(ast.parse(rows)) if isinstance(n, ast.Name)}
            if names - symbols:
                raise _Unsupported(f"{kernel['name']}: rows {rows} no input binds")
            guard = f"{rows} >= {kernel['aten_order']['min_rows']}"
            if kernel["aten_order"]["min_rows"] > 1 and guard not in guards:
                guards.append(guard)
    scalars = runtime.call_scalars(args, kwargs)
    if not all(_is_constant(v) for v in scalars.values()):
        raise _Unsupported(
            f"non-tensor arguments {scalars}: each must be None, an int, a finite "
            "float, a bool, or a list or tuple of them"
        )
    meta = {
        "INPUTS": inputs,
        "OUTPUTS": outputs,
        "TANGENTS": tangents,
        "GRADS": grads,
        "GUARDS": guards,
        "SCALARS": scalars,
    }
    meta_src = "\n".join(
        f"{k} = {pprint.pformat(v, width=88, sort_dicts=False)}"
        for k, v in meta.items()
    )
    header = f"""# @generated by torchtitan_kernels.kernels.inductor_triton.generate; regenerate instead of editing.
#
# {_qualname(recipe.REFERENCE)} at specialization {spec!r}:
# Inductor's Triton kernels, each with its tuned launch config, and its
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


def _is_constant(value: Any) -> bool:
    """Whether a generated module can record ``value`` as a literal."""
    if isinstance(value, (list, tuple)):
        return all(_is_constant(v) for v in value)
    return (
        value is None
        or isinstance(value, (bool, int))
        or (isinstance(value, float) and math.isfinite(value))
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
    args = ", ".join(
        [
            f"grid={launch['grid']!r}",
            f"num_warps={launch['num_warps']}",
            f"num_stages={launch['num_stages']}",
            f"options={launch['options']!r}",
            *(f"{k}={v!r}" for k, v in launch["constexprs"].items()),
        ]
    )
    jit = ", ".join(f"{k}={v!r}" for k, v in kernel["jit"].items())
    jit = f"({jit})" if jit else ""
    comment = f"# {kernel['comment']}\n" if kernel["comment"] else ""
    return f"{comment}@frozen_kernel({args})\n@triton.jit{jit}\n{kernel['src']}"


# ---------------------------------------------------------------------------
# Dumping and verifying.
# ---------------------------------------------------------------------------


def _qualname(fn: Any) -> str:
    return f"{fn.__module__}.{fn.__qualname__}"


def _as_tuple(outputs: Any) -> tuple[torch.Tensor, ...]:
    return (outputs,) if isinstance(outputs, torch.Tensor) else tuple(outputs)


def _reference_args(
    recipe: ModuleType, case: dict[str, Any]
) -> tuple[list[Any], dict[str, Any]]:
    """The reference's positional and keyword arguments at ``case``."""
    case = dict(case)
    kwargs = case.pop("scalars", {})
    return recipe.make_primals(**case), kwargs


def _tensors(args: list[Any]) -> list[torch.Tensor]:
    return [a for a in args if isinstance(a, torch.Tensor)]


def _with_size_facts(recipe: ModuleType, spec: str) -> Any:
    """``recipe.REFERENCE``, first checking each minimum size
    (``SPECIALIZATION_MIN_SIZES``) and each multiple of a size or stride
    (``SPECIALIZATION_MULTIPLE_OF``) the recipe declares for ``spec``.

    Dynamo resolves each branch with a guard of the compile, and Inductor
    compiles knowing the fact: a softmax over a row it knows is at least
    ``unroll_reductions_threshold`` long takes one pass, and a size or stride
    it knows is a multiple of 16 is divisible for Triton, which then
    vectorizes the loads along that row. (``torch._check`` would also leave a
    runtime assert in Inductor's wrapper, which a generated module can't hold;
    ``mark_dynamic(min=...)`` would reject the multiple's guard as narrowing
    the dim's range.)"""
    min_sizes = getattr(recipe, "SPECIALIZATION_MIN_SIZES", {}).get(spec, {})
    multiples = getattr(recipe, "SPECIALIZATION_MULTIPLE_OF", {}).get(spec, {})
    if not min_sizes and not multiples:
        return recipe.REFERENCE

    def reference(*args: Any, **kwargs: Any) -> Any:
        tensors = _tensors(list(args))
        for (index, dim), size in min_sizes.items():
            if tensors[index].size(dim) < size:
                raise ValueError(f"{spec}: input {index} dim {dim} must be >= {size}")
        for key, multiple in multiples.items():
            match key:
                case (index, dim):
                    value = tensors[index].size(dim)
                case (index, "stride", dim):
                    value = tensors[index].stride(dim)
                case _:
                    raise SystemExit(f"{spec}: SPECIALIZATION_MULTIPLE_OF key {key}")
            if value % multiple != 0:
                raise ValueError(f"{spec}: {key} must be a multiple of {multiple}")
        return recipe.REFERENCE(*args, **kwargs)

    return reference


def _run_module(path: Path) -> ModuleType:
    # @triton.jit reads the kernel source back from the defining file.
    spec = importlib.util.spec_from_file_location(f"_draft_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _grads(
    outputs: tuple[torch.Tensor, ...],
    primals: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The gradients of the primals that require grad, given a tangent per
    output that does; none for a forward-only op (no output requires grad)."""
    differentiable = [o for o in outputs if o.requires_grad]
    if not differentiable:
        return []
    inputs = [p for p in primals if p.requires_grad]
    return list(torch.autograd.grad(differentiable, inputs, tangents))


def _frozen_forward_backward(
    module: ModuleType, primals: list[torch.Tensor], tangents: list[torch.Tensor]
) -> list[torch.Tensor]:
    outputs = module.forward(list(primals))
    grad_outs = (
        module.backward(list(primals), outputs, list(tangents))
        if module.TANGENTS
        else []
    )
    views = runtime.compile_views(module)
    grads = runtime.gradients(module, views, primals, grad_outs, tangents)
    return runtime.function_outputs(module, views, primals, outputs) + [
        g for g in grads if g is not None
    ]


def _check_unaliased(
    tensors: list[torch.Tensor], what: str, inputs: list[torch.Tensor]
) -> None:
    """A custom op's outputs share no storage with each other or its inputs."""
    ptrs = [t.untyped_storage().data_ptr() for t in tensors]
    if len(set(ptrs)) != len(ptrs):
        raise _Unsupported(f"{what} returns tensors that share storage")
    if set(ptrs) & {t.untyped_storage().data_ptr() for t in inputs}:
        raise _Unsupported(f"{what} returns tensors that share storage with its inputs")


def _relocated(value: Any, device: str) -> Any:
    """``value`` on ``device`` if it is a tensor, with its sizes, strides,
    storage offset and requires_grad (a specialization matches all of them)."""
    if not isinstance(value, torch.Tensor):
        return value
    storage = torch.empty(0, dtype=value.dtype, device=value.device)
    base = storage.set_(value.untyped_storage()).to(device)
    view = base.as_strided(value.shape, value.stride(), value.storage_offset())
    return view.detach().requires_grad_(value.requires_grad)


def _seeded_randn_like(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """A standard normal tensor on the GPU like each of ``tensors``, the same
    for the same layouts: _verify rebuilds the tangents from theirs."""
    torch.manual_seed(1)
    return [torch.randn_like(t, device="cuda") for t in tensors]


# Bytes of a tensor _digest copies to the host at a time.
_DIGEST_CHUNK_BYTES = 256 * 2**20


def _digest(tensor: torch.Tensor) -> str:
    """sha256 of ``tensor``'s dtype, sizes and elements' bytes in row-major
    order, copied to the host a chunk at a time: equal digests mean bitwise
    equal tensors."""
    digest = hashlib.sha256(f"{tensor.dtype} {tuple(tensor.shape)}".encode())
    # reshape first: a reduction's [N, 1] output can have strides (1, N),
    # which contiguous() keeps and a byte view rejects.
    data = tensor.detach().reshape(-1).contiguous().view(torch.uint8)
    for chunk in data.split(_DIGEST_CHUNK_BYTES):
        digest.update(chunk.cpu().numpy())
    return digest.hexdigest()


def _generate_specialization(
    recipe: ModuleType,
    compiled: Any,
    shape_envs: list[ShapeEnv],
    spec: str,
    case: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    torch._dynamo.reset()
    shape_envs.clear()
    torch.manual_seed(0)
    args, kwargs = _reference_args(recipe, case)
    primals = _tensors(args)
    # Every dim dynamic unless the recipe pins it; maybe_mark_dynamic lets
    # Dynamo keep a dim static where the code needs its value.
    static = set(getattr(recipe, "STATIC_DIMS", ())) | set(
        getattr(recipe, "SPECIALIZATION_STATIC_DIMS", {}).get(spec, ())
    )
    min_sizes = getattr(recipe, "SPECIALIZATION_MIN_SIZES", {}).get(spec, {})
    multiples = getattr(recipe, "SPECIALIZATION_MULTIPLE_OF", {}).get(spec, {})
    if both := static & (set(min_sizes) | set(multiples)):
        raise SystemExit(f"{spec}: a minimum size or multiple for static dims {both}")
    for index, primal in enumerate(primals):
        for dim in range(primal.dim()):
            if (index, dim) not in static:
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
        outputs = _as_tuple(compiled(*args, **kwargs))
        tangents = _seeded_randn_like([o for o in outputs if o.requires_grad])
        return outputs, tangents, _grads(outputs, primals, tangents)

    CompiledFxGraph.__call__ = recording_call
    try:
        (outputs, tangents, grads), codes = run_and_get_code(run)
    finally:
        CompiledFxGraph.__call__ = original_call

    if len(shape_envs) != 1:
        raise _Unsupported(f"{len(shape_envs)} Dynamo compiles; expected one")
    by_kind = {}
    for code in codes:
        # A forward-only op compiles one graph, an inference graph.
        kind = "backward" if "_backward']" in code.splitlines()[0] else "forward"
        if kind in by_kind:
            raise _Unsupported(f"more than one {kind} graph; the reference graph-broke")
        by_kind[kind] = code
    autotuners = _new_autotuners(known)
    forward = _parse(by_kind["forward"], autotuners)
    backward = None
    if "backward" in by_kind:
        # The backward may use a size only the forward's inputs show (R where
        # its tangent's layout has 2 * (R // 2)); it binds the forward's first.
        backward = _parse(
            by_kind["backward"], autotuners, frozenset(forward.derivations)
        )
        _rename_kernels(backward, {k["name"] for k in forward.kernels}, "_bwd")
    want = list(outputs) + grads
    reference = "compiled"
    if _aten_order(recipe):
        # The frozen kernels must match native, not the compiled reference.
        # Native's run, on the same inputs and tangents, also shows which
        # reductions ATen runs (their dtype and layout pick each kernel's).
        del grads, want
        with _EagerReductions() as eager:
            want = _forward_backward(recipe.REFERENCE, args, kwargs, tangents)
        reference = "native"
        for kernel in forward.kernels + ([] if backward is None else backward.kernels):
            if kernel["kind"] != "pointwise":
                _make_aten_order(kernel, eager.found)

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

    # The reference's arguments as meta tensors, for render() (it reads their
    # layouts and scalars, and runs again after tuning) and main's dispatch
    # check. _verify rebuilds the inputs from the case and compares digests:
    # every specialization's tensors kept until then (tens of GB each for an
    # int64-indexed one) fit neither the GPU nor the host.
    layout_args = [_relocated(a, "meta") for a in args]
    outputs_require_grad = [o.requires_grad for o in outputs]

    def render() -> str:
        return _render(
            recipe,
            spec,
            forward,
            backward,
            primal_names,
            layout_args,
            kwargs,
            outputs_require_grad,
            shape_env,
        )

    source = render()
    path.write_text(source)
    module = _run_module(path)
    frozen = _frozen_forward_backward(module, primals, tangents)
    forward_outputs = module.forward(list(primals))
    _check_unaliased(forward_outputs, "forward", primals)
    if module.TANGENTS:  # not a forward-only op
        grad_outputs = module.backward(list(primals), forward_outputs, list(tangents))
        _check_unaliased(
            grad_outputs, "backward", [*primals, *forward_outputs, *tangents]
        )
    if not all(torch.equal(f, w) for f, w in zip(frozen, want, strict=True)):
        raise SystemExit(
            f"{spec}: generated module differs from the {reference} reference"
        )
    return {
        "file": f"generated/{spec}.py",
        "sha256": hashlib.sha256(source.encode()).hexdigest(),
        "case": case,
        "kernels": forward.kernels + ([] if backward is None else backward.kernels),
        "render": render,
        "reference": {
            "args": layout_args,
            "kwargs": kwargs,
            "tangents": [_relocated(t, "meta") for t in tangents],
            "digests": [_digest(w) for w in want],
        },
    }


# ---------------------------------------------------------------------------
# Tuning launch configs.
# ---------------------------------------------------------------------------

# Tiles tried for pointwise kernels, whose elements are each computed alone, so
# a config changes only speed (each is checked bitwise anyway).
_BLOCKS_1D = (128, 256, 512, 1024, 2048, 4096)
_TILES_2D = [
    {"XBLOCK": x, "YBLOCK": y}
    for x in (32, 64, 128, 256, 512)
    for y in (1, 2, 4, 8, 16, 32)
    if 512 <= x * y <= 8192
]
_NUM_WARPS_1D = (1, 2, 4, 8, 16)
_NUM_WARPS_2D = (2, 4, 8)
# Tiles tried for looped reductions (R0_BLOCK around Inductor's). XBLOCK,
# R0_BLOCK and num_warps can each change the order in which Triton adds, so
# only the configs bitwise with Inductor's at every tuned shape are kept: in
# practice those that keep its order. Persistent reductions, which hold each
# row whole (R0_BLOCK fixed in their code), try XBLOCK and num_warps the same
# way; a mix-order one keeps its RSPLIT_SIZE (rows per program, which sizes the
# wrapper's workspace) and NUM_STAGES, and XBLOCK must divide RSPLIT_SIZE.
# Scans keep Inductor's config.
_REDUCTION_XBLOCKS = (1, 2, 4, 8, 16, 32, 64)
_REDUCTION_R0_SCALES = (0.25, 0.5, 1, 2, 4)
_PERSISTENT_R0_BLOCK = re.compile(r"^\s*R0_BLOCK: tl.constexpr = (\d+)$", re.M)


def _candidates(kernel: dict[str, Any]) -> list[dict[str, int]]:
    """Launch configs to try for ``kernel``, Inductor's first."""
    if "aten_order" in kernel:
        return _aten_order_candidates(kernel)
    config = _launch_config_of(kernel["launch"])
    blocks = set(config) - {"num_warps", "num_stages"}
    # Elements per thread: 1 to 32, or 64 for a reduction's accumulators.
    per_thread = 32
    # Elements of a tile not in its launch config (a persistent R0_BLOCK).
    fixed = 1
    if kernel["kind"] == "pointwise" and blocks == {"XBLOCK"}:
        tiles, warps = [{"XBLOCK": x} for x in _BLOCKS_1D], _NUM_WARPS_1D
    elif kernel["kind"] == "pointwise" and blocks == {"XBLOCK", "YBLOCK"}:
        tiles, warps = _TILES_2D, _NUM_WARPS_2D
    elif kernel["kind"] == "reduction" and blocks == {"XBLOCK", "R0_BLOCK"}:
        tiles = [
            {"XBLOCK": x, "R0_BLOCK": int(config["R0_BLOCK"] * scale)}
            for x in _REDUCTION_XBLOCKS
            for scale in _REDUCTION_R0_SCALES
            if config["R0_BLOCK"] * scale >= 1
        ]
        warps, per_thread = _NUM_WARPS_1D, 64
    elif kernel["kind"] == "persistent_reduction" and blocks in (
        {"XBLOCK"},
        {"XBLOCK", "RSPLIT_SIZE", "NUM_STAGES"},
    ):
        r0_blocks = _PERSISTENT_R0_BLOCK.findall(kernel["src"])
        if len(r0_blocks) != 1 or "R1_BLOCK" in kernel["src"]:
            return [config]
        kept = {k: config[k] for k in blocks - {"XBLOCK"}}
        tiles = [
            {"XBLOCK": x, **kept}
            for x in _REDUCTION_XBLOCKS
            if config.get("RSPLIT_SIZE", x) % x == 0
        ]
        warps, per_thread, fixed = _NUM_WARPS_1D, 64, int(r0_blocks[0])
    else:
        return [config]
    found = [config]
    for tile in tiles:
        elements = math.prod(v for k, v in tile.items() if k.endswith("BLOCK"))
        elements *= fixed
        for num_warps in warps:
            if 32 * num_warps <= elements <= 32 * per_thread * num_warps:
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
    # reshape first: a reduction's [N, 1] output can have strides (1, N),
    # which contiguous() keeps and a byte view rejects.
    return torch.equal(
        a.reshape(-1).contiguous().view(torch.uint8),
        b.reshape(-1).contiguous().view(torch.uint8),
    )


def _time_launches(
    module: ModuleType,
    primals: list[torch.Tensor],
    kernels: dict[str, tuple[dict[str, Any], list[dict[str, int]]]],
) -> dict[str, list[dict[tuple, float]]]:
    """Run ``module``'s forward and backward on ``primals``, timing each launch
    of a kernel in ``kernels`` (name -> kernel and its candidate configs) just
    before it runs; returns per kernel, per launch, ``_time_configs``. Tuning
    holds copies of one launch's arguments at a time, on top of the live
    tensors: at 2^31-element shapes, copies of every launch's don't fit in GPU
    memory."""
    times: dict[str, list[dict[tuple, float]]] = {}
    frozen = [
        k for k in vars(module).values() if isinstance(k, runtime.FrozenTritonKernel)
    ]

    def timed(kernel: runtime.FrozenTritonKernel) -> Any:
        def run(*args: Any) -> None:
            name = kernel.fn.__name__
            if name in kernels:
                found = _time_configs(kernel, *kernels[name], args)
                times.setdefault(name, []).append(found)
            runtime.FrozenTritonKernel.run(kernel, *args)

        return run

    # An instance attribute shadows the method: this module's kernels are
    # timed, _time_configs' trial kernels just run.
    for kernel in frozen:
        kernel.run = timed(kernel)
    try:
        outputs = module.forward(list(primals))
        if module.TANGENTS:
            results = runtime.function_outputs(
                module, runtime.compile_views(module), primals, outputs
            )
            tangents = [torch.randn_like(results[i]) for i in module.TANGENTS]
            module.backward(list(primals), outputs, tangents)
    finally:
        for kernel in frozen:
            del kernel.run
    return times


def _launch_config_of(launch: dict[str, Any]) -> dict[str, int]:
    return {
        "num_warps": launch["num_warps"],
        "num_stages": launch["num_stages"],
        **launch["constexprs"],
    }


def _set_launch_config(launch: dict[str, Any], config: dict[str, int]) -> None:
    config = dict(config)
    launch["num_warps"] = config.pop("num_warps")
    launch["num_stages"] = config.pop("num_stages")
    launch["constexprs"] = config


def _time_configs(
    frozen: runtime.FrozenTritonKernel,
    kernel: dict[str, Any],
    candidates: list[dict[str, int]],
    args: tuple[Any, ...],
) -> dict[tuple, float]:
    """Milliseconds per launch on copies of ``args`` (a launch's arguments,
    before it runs), for each of ``kernel``'s ``candidates`` that writes what
    ``frozen`` (as loaded: Inductor's config) writes there, bit for bit."""
    expected = [_exact_copy(a) if isinstance(a, torch.Tensor) else a for a in args]
    runtime.FrozenTritonKernel.run(frozen, *expected)
    # ws_ptr: a mix-order reduction's workspace of partial sums, which the
    # wrapper adds after the kernel.
    expected = {
        i: expected[i]
        for i, name in enumerate(frozen.fn.arg_names[: len(args)])
        if name.startswith(("out_ptr", "in_out_ptr", "ws_ptr"))
    }
    times = {}
    flush = torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    launch = kernel["launch"]
    for config in candidates:
        trial_launch = dict(launch)
        _set_launch_config(trial_launch, config)
        trial = runtime.FrozenTritonKernel(
            frozen.fn,
            grid=launch["grid"],
            num_warps=trial_launch["num_warps"],
            num_stages=trial_launch["num_stages"],
            options=launch["options"],
            constexprs=trial_launch["constexprs"],
        )
        trial_args = [
            _exact_copy(a) if isinstance(a, torch.Tensor) else a for a in args
        ]
        try:
            trial.run(*trial_args)
        except triton.runtime.errors.OutOfResources:
            # Too much shared memory, say for a mix-order reduction's
            # pipelined loads at a larger XBLOCK.
            continue
        if all(_same_bits(trial_args[i], out) for i, out in expected.items()):
            times[tuple(config.items())] = _gpu_ms(
                lambda args=trial_args: trial.run(*args), flush
            )
        # Free this config's copies before the next config makes its own.
        del trial_args
    return times


def _kernel_configs(source: str) -> dict[str, tuple[str, dict[str, int]]]:
    """Each frozen kernel in a generated module's ``source``, by name: its code
    and launch grid (the definition without its launch config), and the
    config."""
    kernels = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            if (
                isinstance(decorator, ast.Call)
                and ast.unparse(decorator.func) == "frozen_kernel"
            ):
                kept = [k for k in decorator.keywords if k.arg in ("grid", "options")]
                config = {
                    k.arg: ast.literal_eval(k.value)
                    for k in decorator.keywords
                    if k not in kept
                }
                decorator.keywords = kept
                kernels[node.name] = (ast.unparse(node), config)
    return kernels


def _case_samples(
    recipe: ModuleType,
    region: Any,
    case: dict[str, Any],
    spec: str | None,
    to_tune: dict[tuple[str, str], list[dict[str, int]]],
    kernels: dict[tuple[str, str], dict[str, Any]],
) -> tuple[str, dict[str, dict[tuple, float]]] | None:
    """Milliseconds of each config of the kernels in ``to_tune`` at ``case``,
    summed over each kernel's launches there (configs bitwise at every
    launch), on ``spec`` (None: whichever specialization fits; None is
    returned if none does)."""
    torch.manual_seed(0)
    ref_args, ref_kwargs = _reference_args(recipe, case)
    try:
        spec = spec or region.specialization(ref_args, **ref_kwargs)
    except ValueError as e:
        print(f"  {case}: not tuned, no specialization fits ({str(e)[:60]}...)")
        return None
    per_kernel = _time_launches(
        region.specializations[spec],
        _tensors(ref_args),
        {
            name: (kernels[(s, name)], candidates)
            for (s, name), candidates in to_tune.items()
            if s == spec
        },
    )
    return spec, {
        name: {
            config: sum(times[config] for times in runs)
            for config in runs[0]
            if all(config in times for times in runs)
        }
        for name, runs in per_kernel.items()
    }


def _tune_samples(
    recipe: ModuleType,
    region: Any,
    to_tune: dict[tuple[str, str], list[dict[str, int]]],
    kernels: dict[tuple[str, str], dict[str, Any]],
    compile_cases: dict[str, dict[str, Any]],
) -> tuple[dict[tuple[str, str], list[dict[tuple, float]]], list[str | None]]:
    """Time the candidates in ``to_tune`` ((spec, kernel name) -> configs) at
    each TUNE_CASE, and at the compile case of each of their specializations
    that ``compile_cases`` lists. Returns per kernel, per tuned shape, config
    -> milliseconds summed over the kernel's launches there (configs bitwise
    at every launch); and the specs of the cases that ran out of GPU memory
    (None for a TUNE_CASE)."""
    samples: dict[tuple[str, str], list[dict[tuple, float]]] = {}
    # (case, None) runs whichever specialization fits; (case, spec) runs spec.
    cases = [(case, None) for case in recipe.TUNE_CASES] + [
        (case, spec)
        for spec, case in compile_cases.items()
        if any(s == spec for s, _ in to_tune)
    ]
    out_of_memory: list[str | None] = []
    for case, spec in cases if to_tune else ():
        oom = False
        try:
            found = _case_samples(recipe, region, case, spec, to_tune, kernels)
        except torch.OutOfMemoryError:
            oom = True
        if oom:
            # Free the case's tensors (the exception held their frames).
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  {case}: not tuned, out of memory")
            out_of_memory.append(spec)
            continue
        if found is None:
            continue
        spec, per_kernel = found
        for name, sample in per_kernel.items():
            samples.setdefault((spec, name), []).append(sample)
        print(f"  {case} -> {spec}")
    return samples, out_of_memory


def _tune(
    package: str,
    recipe: ModuleType,
    results: dict[str, Any],
    previous: dict[str, dict[str, tuple[str, dict[str, int]]]],
    compile_cases: dict[str, dict[str, Any]],
) -> list[str | None]:
    """Tune each pointwise kernel's launch config at ``recipe.TUNE_CASES``,
    and at ``compile_cases`` (spec -> its compile case, which TUNE_CASES
    doesn't list), rewriting the generated modules (``results`` gets their new
    hashes). A specialization no TUNE_CASE runs (an int64-indexed one, say)
    would otherwise keep Inductor's config, picked at its size hint.

    A kernel gets the config whose worst slowdown against the fastest at any
    tuned shape is smallest. A kernel whose code is unchanged keeps its config
    from ``previous`` (spec -> kernel name -> ``_kernel_configs`` entry)
    instead, as retuning would change configs on timing noise alone; but only
    if that config writes what this run's Inductor config writes at every
    tuned shape. Inductor picks a reduction's config (its block sizes, so its
    summation order) by timing too, so its pick can flip between runs; a kept
    config that no longer matches it is retuned, and so is one that differs
    from this compile's config where every candidate keeps it (a mix-order
    reduction's RSPLIT_SIZE, which sizes this compile's workspace).

    A case that runs out of GPU memory is skipped. Returns those cases' specs
    (None for a TUNE_CASE), which the manifest doesn't record as tuned.
    """
    region = importlib.import_module(package).REGION
    region.load()
    kernels = {
        (spec, kernel["name"]): kernel
        for spec, result in results.items()
        for kernel in result["kernels"]
    }
    # Kernels to time, with their candidate configs. Untuned ones (one
    # candidate) keep this compile's config. A kernel whose code is unchanged
    # times only its previous config, to check it against this run's Inductor
    # config (the generated module as loaded).
    to_tune: dict[tuple[str, str], list[dict[str, int]]] = {}
    kept: dict[tuple[str, str], dict[str, int]] = {}
    for spec, result in results.items():
        current = _kernel_configs(result["render"]())
        for kernel in result["kernels"]:
            candidates = _candidates(kernel)
            if len(candidates) == 1:
                continue
            code, _ = current[kernel["name"]]
            old = previous.get(spec, {}).get(kernel["name"])
            key = (spec, kernel["name"])
            if old is not None and old[0] == code:
                # Keys every candidate holds at this compile's value, such as
                # a mix-order reduction's RSPLIT_SIZE, which sized this
                # compile's workspace: a config that differs there can't run.
                held = {
                    k: v
                    for k, v in candidates[0].items()
                    if all(c.get(k) == v for c in candidates)
                }
                differs = {k: old[1].get(k) for k in held if old[1].get(k) != held[k]}
                if not differs:
                    kept[key] = old[1]
                    to_tune[key] = [old[1]]
                    continue
                this = {k: held[k] for k in differs}
                print(
                    f"  {spec} {kernel['name']}: code unchanged, but its kept "
                    f"config has {differs} where this compile has {this}, which "
                    "tuning holds fixed; retuning"
                )
            to_tune[key] = candidates
    samples, out_of_memory = _tune_samples(
        recipe, region, to_tune, kernels, compile_cases
    )
    checked = set()
    flipped = {}
    for (spec, name), config in sorted(kept.items()):
        shapes = samples.pop((spec, name), [])
        if not shapes:
            continue
        if all(shapes):
            _set_launch_config(kernels[(spec, name)]["launch"], config)
            print(f"  {spec} {name}: code unchanged, config kept")
            checked.add((spec, name))
        else:
            inductor = _launch_config_of(kernels[(spec, name)]["launch"])
            print(
                f"  {spec} {name}: code unchanged, but its kept config {config} "
                f"doesn't write what this run's Inductor config {inductor} writes "
                "at every tuned shape; retuning"
            )
            flipped[(spec, name)] = _candidates(kernels[(spec, name)])
    if flipped:
        retuned, more_out_of_memory = _tune_samples(
            recipe, region, flipped, kernels, compile_cases
        )
        samples.update(retuned)
        out_of_memory += more_out_of_memory
    for spec, name in sorted(set(to_tune) - checked - set(samples)):
        print(f"  {spec} {name}: no tuned case, Inductor's config kept")
    for (spec, name), shapes in sorted(samples.items()):
        launch = kernels[(spec, name)]["launch"]
        inductor = tuple(_launch_config_of(launch).items())

        def worst(config: tuple) -> float:
            return max(times[config] / min(times.values()) for times in shapes)

        # Candidate order breaks ties: Inductor's config first.
        best = min((c for c in shapes[0] if all(c in t for t in shapes)), key=worst)
        _set_launch_config(launch, dict(best))
        speedup = sum(t[inductor] for t in shapes) / sum(t[best] for t in shapes)
        base = (
            "ATen's layout"
            if "aten_order" in kernels[(spec, name)]
            else "Inductor's config"
        )
        print(
            f"  {spec} {name}: {dict(best)}, at most {worst(best) - 1:.1%} slower "
            f"than the fastest at each of {len(shapes)} shapes; {speedup:.2f}x "
            f"{base} in total"
        )
    for spec, result in results.items():
        source = result["render"]()
        (
            Path(importlib.import_module(package).__file__).parent / result["file"]
        ).write_text(source)
        result["sha256"] = hashlib.sha256(source.encode()).hexdigest()
        # The next load imports the rewritten module.
        sys.modules.pop(f"{package}.generated.{spec}", None)
    return out_of_memory


def _forward_backward(
    fn: Any,
    args: list[Any],
    kwargs: dict[str, Any],
    tangents: list[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    # detach, not clone: a clone of a strided view (a chunked gate) is contiguous.
    args = [
        a.detach().requires_grad_(a.requires_grad) if isinstance(a, torch.Tensor) else a
        for a in args
    ]
    primals = _tensors(args)
    outputs = _as_tuple(fn(*args, **kwargs))
    if tangents is None:
        tangents = [torch.randn_like(o) for o in outputs if o.requires_grad]
    return [o.detach() for o in outputs] + _grads(outputs, primals, tangents)


def _check_native_draws(
    region: Any, recipe: ModuleType, spec: str, case: dict[str, Any]
) -> None:
    """Raise unless ``region`` runs ``case`` (on ``spec``) bitwise with native
    on each of ``_ATEN_VERIFY_SEEDS``' draws: one draw can hide another order
    where rounding happens to agree."""
    for seed in _ATEN_VERIFY_SEEDS:
        torch.manual_seed(seed)
        args, kwargs = _reference_args(recipe, case)
        torch.manual_seed(seed + 1)
        got = _forward_backward(region, args, kwargs)
        torch.manual_seed(seed + 1)
        want = _forward_backward(recipe.REFERENCE, args, kwargs)
        if not all(torch.equal(g, w) for g, w in zip(got, want, strict=True)):
            raise SystemExit(f"{spec}: kernel differs from native (draw {seed})")
        del args, got, want
    print(f"  {spec}: bitwise with native on {len(_ATEN_VERIFY_SEEDS)} more draws")


def _verify(
    package: str, recipe: ModuleType, results: dict[str, dict[str, Any]]
) -> None:
    """Check the kernel against the compiled reference (native for
    REDUCTION_ORDER "aten", on more draws), and its bitwise claim."""
    kernel = importlib.import_module(package)
    kernel.REGION.load()  # the manifest this run wrote
    aten_order = _aten_order(recipe)
    reference = "native" if aten_order else "compiled"
    for spec, result in results.items():
        # One specialization's inputs at a time, rebuilt as
        # _generate_specialization built them.
        ref = result["reference"]
        torch.manual_seed(0)
        args, kwargs = _reference_args(recipe, result["case"])
        tangents = _seeded_randn_like(ref["tangents"])
        frozen = _forward_backward(kernel.REGION, args, kwargs, tangents)
        if [_digest(f) for f in frozen] != ref["digests"]:
            raise SystemExit(f"{spec}: kernel differs from the {reference} reference")
        del args, tangents, frozen
        print(f"  {spec}: bitwise with the {reference} reference")
        if aten_order:
            _check_native_draws(kernel.REGION, recipe, spec, result["case"])
    cases = [r["case"] for r in results.values()] + list(recipe.VERIFY_CASES)
    mismatches = []
    for i, case in enumerate(cases):
        torch.manual_seed(i)
        args, kwargs = _reference_args(recipe, case)
        spec = kernel.REGION.specialization(args, **kwargs)  # raises if none fits
        torch.manual_seed(1)
        got = _forward_backward(kernel.REGION, args, kwargs)
        torch.manual_seed(1)
        want = _forward_backward(recipe.REFERENCE, args, kwargs)
        bitwise = all(torch.equal(g, w) for g, w in zip(got, want, strict=True))
        print(f"  {case} -> {spec}: {'bitwise' if bitwise else 'DIFFERS'} with native")
        if not bitwise and kernel.REGION.numerics(spec).is_bitwise:
            mismatches.append((case, spec))
        # Free this case before the next one's inputs.
        del args, got, want
    if mismatches:
        raise SystemExit(
            f"these differ from native on a specialization that declares "
            f"is_bitwise: {mismatches}"
        )


# Eager CUDA multiplies or divides a bf16 or fp16 tensor by a Python scalar in
# fp32 (ATen's opmath) and rounds once; under strict_pointwise, Inductor rounds
# the scalar to the tensor's dtype first (alpha = 1.702 to 1.703125 in bf16), so
# 13% of ``x * 1.702`` and 51% of ``x / 1.702`` differ from eager. These
# decompositions compute in fp32, as eager does, for every recipe; a recipe's
# DECOMPOSITIONS go on top.
# TODO: Inductor should keep scalar operands in opmath under strict_pointwise:
# its add and sub lowerings do (preserve_scalar_precision), but mul's, which
# division by a constant also takes, doesn't. Drop these then.


def _fp32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def _mul_by_scalar_in_fp32(a: torch.Tensor, b: Any) -> Any:
    if isinstance(b, (int, float)) and a.dtype in (torch.bfloat16, torch.float16):
        return (a.float() * b).to(a.dtype)
    return NotImplemented


def _div_by_scalar_in_fp32(a: torch.Tensor, b: Any) -> Any:
    # ATen multiplies by the scalar's fp32 reciprocal.
    if isinstance(b, (int, float)) and a.dtype in (torch.bfloat16, torch.float16):
        return (a.float() * _fp32(1.0 / _fp32(b))).to(a.dtype)
    return NotImplemented


_SCALAR_DECOMPOSITIONS = {
    torch.ops.aten.mul.Tensor: _mul_by_scalar_in_fp32,
    torch.ops.aten.div.Tensor: _div_by_scalar_in_fp32,
}


def _mul_decomposition(a: torch.Tensor, b: Any) -> Any:
    """``aten.mul.Tensor``, which both _COMPLEX_DECOMPOSITIONS (complex x
    complex) and _SCALAR_DECOMPOSITIONS (bf16/fp16 tensor x Python scalar)
    decompose, for disjoint inputs: merged as dicts, one would drop the other."""
    result = _complex_mul(a, b)
    return _mul_by_scalar_in_fp32(a, b) if result is NotImplemented else result


def _mean_as_aten(
    x: torch.Tensor,
    dim: list[int] | None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
) -> Any:
    """``aten.mean.dim`` over static dims as ATen's CUDA mean computes it: the
    fp32 sum times an fp32 factor (MeanOps' float(outputs) / numel, 1/N rounded
    wherever the sizes are exact in fp32), cast to the output dtype. Inductor's
    lowering divides by N instead, which differs in 20-33% of rows at N = 2560
    to 5120. For REDUCTION_ORDER "aten"."""
    floats = (torch.float32, torch.bfloat16, torch.float16)
    out_dtype = dtype or x.dtype
    if x.dtype not in floats or out_dtype not in floats:
        return NotImplemented
    dims = range(x.dim()) if not dim else [d % x.dim() for d in dim]
    n = math.prod(x.shape[d] for d in dims)
    if not isinstance(n, int):
        return NotImplemented
    # Rounding 1 / n to double, then to fp32, is the correctly rounded fp32
    # quotient (53 >= 2 * 24 + 2 bits).
    total = torch.sum(x, dim, keepdim, dtype=torch.float32) * _fp32(1.0 / n)
    return total.to(out_dtype)


def _cummax(x: torch.Tensor, dim: int) -> Any:
    """``aten.cummax`` of an integer tensor as max scans of one output each.

    Inductor lowers cummax to one scan over (value, index) pairs, which it
    can't split across programs (SplitScan takes one output): at a large size
    hint it calls ATen's cummax instead (one thread block for a 1-D input, 2 ms
    at 2^20 elements on a GB300), and at a small one it scans serially. A max
    scan splits, and when the indices are unused (document starts) dead code
    elimination drops their scan.
    """
    # TODO: drop once Inductor drops cummax's unused indices before lowering,
    # or splits scans of several outputs.
    if x.dim() == 0 or x.dtype.is_floating_point or x.dtype == torch.bool:
        return NotImplemented
    dim = dim % x.dim()

    def max_scan(t: torch.Tensor) -> torch.Tensor:
        (out,) = associative_scan_op(
            lambda a, b: (torch.maximum(a, b),), [t.movedim(dim, 0)], ()
        )
        return out.movedim(0, dim)

    values = max_scan(x)
    # cummax's index at i is the last j <= i with x[j] == values[i]; for
    # integers, that is the last j <= i with x[j] == values[j].
    positions = torch.arange(x.shape[dim], device=x.device)
    positions = positions.view(-1, *[1] * (x.dim() - 1 - dim))
    return values, max_scan(torch.where(x == values, positions, 0))


# Eager's CUDA kernels compute these fp32 backward ops in a fixed order, with
# nvcc contracting a * b + c into an fma; under strict_pointwise, Inductor's
# decompositions use another order and its Triton doesn't contract, so 18% to
# 73% of fp32 gradients of random inputs differ from eager. These follow
# eager's formulas, for every recipe; a recipe's DECOMPOSITIONS go on top. Other
# dtypes keep Inductor's decompositions (its bf16 gradients already match).
# Inductor lowers addcmul(c, a, b) to fma(a, b, c). (Not inductor_prims.fma:
# the partitioner only recomputes aten ops, so it would save the fma's output
# for the backward instead of recomputing it.)
# TODO: Inductor's strict_pointwise should compute these as eager does; drop
# these then.


def _tanh_backward(grad: torch.Tensor, y: torch.Tensor) -> Any:
    # Eager: grad * (1 - y * y).
    if y.dtype != torch.float32:
        return aten_decompositions.tanh_backward(grad, y)
    return grad * torch.addcmul(torch.ones_like(y), -y, y)


def _sigmoid_backward(grad: torch.Tensor, y: torch.Tensor) -> Any:
    # Eager: grad * (1 - y) * y.
    if y.dtype != torch.float32:
        return aten_decompositions.sigmoid_backward(grad, y)
    return grad * (1 - y) * y


def _silu_backward(grad: torch.Tensor, x: torch.Tensor) -> Any:
    # Eager: grad * s * (1 + x * (1 - s)), s = sigmoid(x).
    if x.dtype != torch.float32:
        return aten_decompositions.silu_backward(grad, x)
    s = torch.sigmoid(x)
    return grad * s * torch.addcmul(torch.ones_like(x), x, 1 - s)


_EAGER_BACKWARD_DECOMPOSITIONS = {
    torch.ops.aten.tanh_backward.default: _tanh_backward,
    torch.ops.aten.sigmoid_backward.default: _sigmoid_backward,
    torch.ops.aten.silu_backward.default: _silu_backward,
}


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

    # No cached bytecode for the modules this run imports: tuning imports each
    # generated module, then rewrites it with the tuned configs, and Python
    # reuses a .pyc whose recorded source mtime (in whole seconds) and size
    # match the file. A rewrite within the same second that only changes a
    # config (XBLOCK=32, YBLOCK=32 -> XBLOCK=512, YBLOCK=4) keeps both, and
    # the next import would run the old config.
    sys.dont_write_bytecode = True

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
    # The previous output's launch configs, kept for kernels whose code is
    # unchanged.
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
    for field in (
        "SPECIALIZATION_STATIC_DIMS",
        "SPECIALIZATION_MIN_SIZES",
        "SPECIALIZATION_MULTIPLE_OF",
    ):
        unknown = set(getattr(recipe, field, {})) - set(recipe.SPECIALIZATIONS)
        if unknown:
            raise SystemExit(f"{field} names no specialization: {unknown}")
    for spec, numerics in getattr(recipe, "SPECIALIZATION_NUMERICS", {}).items():
        if spec not in recipe.SPECIALIZATIONS:
            raise SystemExit(f"SPECIALIZATION_NUMERICS names no specialization: {spec}")
        if numerics == recipe.NUMERICS or not numerics.includes(recipe.NUMERICS):
            raise SystemExit(
                f"SPECIALIZATION_NUMERICS[{spec!r}] must add to NUMERICS, the "
                f"backend's (which every specialization guarantees): {numerics}"
            )
    tune_cases_sha256 = hashlib.sha256(repr(recipe.TUNE_CASES).encode()).hexdigest()
    target = {
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "triton": triton.__version__,
        "torch": torch.__version__,
    }
    # Specializations also tuned at their own compile case, by its sha256.
    compile_cases = {
        spec: kwargs
        for spec, kwargs in recipe.SPECIALIZATIONS.items()
        if kwargs not in recipe.TUNE_CASES
    }
    compile_case_sha256 = {
        spec: hashlib.sha256(repr(kwargs).encode()).hexdigest()
        for spec, kwargs in compile_cases.items()
    }
    previous = {}
    # Tuned at the same shapes, on the same GPU, with the same Triton (which
    # compiles the same kernel code); a manifest of untuned kernels has no
    # tune_cases_sha256.
    if previous_manifest.get("tune_cases_sha256") == tune_cases_sha256 and {
        k: v for k, v in previous_manifest["target"].items() if k != "torch"
    } == {k: v for k, v in target.items() if k != "torch"}:
        previous_specs = previous_manifest["specializations"]
        previous = {
            spec: _kernel_configs(source)
            for spec, source in previous_sources.items()
            if previous_specs.get(spec, {}).get("compile_case_sha256")
            == compile_case_sha256.get(spec)
        }

    # Dims are dynamic exactly as marked (a second specialization doesn't
    # recompile the first's), and two dims with equal size hints still get
    # separate symbols.
    torch._dynamo.config.automatic_dynamic_shapes = False
    torch.fx.experimental._config.use_duck_shape = False
    # The backward doesn't own what the forward saved: those are the backward
    # custom op's inputs, needed again under retain_graph. AOTAutograd's
    # donated buffers would let Inductor write a gradient into one in place.
    torch._functorch.config.donated_buffer = False
    # The FX graph cache keys a graph by its guards, not its size hints, so a
    # specialization compiled at a larger token count would get the first's
    # split reductions.
    torch._inductor.config.fx_graph_cache = False
    recipe_decompositions = getattr(recipe, "DECOMPOSITIONS", {})
    decompositions = {
        **select_decomp_table(),
        **_COMPLEX_DECOMPOSITIONS,
        **_SCALAR_DECOMPOSITIONS,
        **_EAGER_BACKWARD_DECOMPOSITIONS,
        torch.ops.aten.mul.Tensor: _mul_decomposition,
        torch.ops.aten.cummax.default: _cummax,
        **({torch.ops.aten.mean.dim: _mean_as_aten} if _aten_order(recipe) else {}),
        **recipe_decompositions,
    }
    shape_envs: list[ShapeEnv] = []

    def backend(gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Any:
        # The shape env collects the guards Dynamo and Inductor (forward and
        # backward) add; generated modules check them at run time.
        shape_envs.append(TracingContext.get().fake_mode.shape_env)
        return compile_fx(
            gm,
            example_inputs,
            config_patches={
                **recipe.INDUCTOR_CONFIG,
                "joint_custom_pre_pass": _cancel_complex_views,
            },
            decompositions=decompositions,
        )

    results = {}
    for spec, kwargs in recipe.SPECIALIZATIONS.items():
        print(f"generating {spec}")
        compiled = torch.compile(
            _with_size_facts(recipe, spec), fullgraph=True, backend=backend
        )
        results[spec] = _generate_specialization(
            recipe, compiled, shape_envs, spec, kwargs, out_dir
        )

    manifest = {
        "reference": _qualname(recipe.REFERENCE),
        "inductor_config": recipe.INDUCTOR_CONFIG,
        "decompositions": sorted(str(op) for op in recipe_decompositions),
        "target": target,
        "specializations": {
            spec: {"file": r["file"], "sha256": r["sha256"]}
            for spec, r in results.items()
        },
    }
    (package_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # The runtime runs the fitting specialization with the fewest symbols
    # (the first listed among equals), so one compiled at sizes another covers
    # (an int64 copy within the int32 guards, a SPECIALIZATION_MIN_SIZES copy
    # listed after the one it narrows) would never run. Stop now, not after
    # tuning.
    region = importlib.import_module(args.package).REGION
    region.load()
    for spec, r in results.items():
        runs = region.specialization(r["reference"]["args"], **r["reference"]["kwargs"])
        if runs != spec:
            raise SystemExit(
                f"{spec}'s compile case {r['case']} dispatches to {runs}; "
                f"compile it at a size {runs} doesn't cover (with "
                f"SPECIALIZATION_MIN_SIZES, list it before {runs})"
            )
    if _aten_order(recipe):
        print("checking ATen's layouts")
        for spec, r in results.items():
            _check_native_draws(region, recipe, spec, r["case"])
    print("tuning launch configs")
    out_of_memory = _tune(args.package, recipe, results, previous, compile_cases)
    for spec, r in results.items():
        manifest["specializations"][spec]["sha256"] = r["sha256"]
        if spec in compile_case_sha256 and spec not in out_of_memory:
            manifest["specializations"][spec][
                "compile_case_sha256"
            ] = compile_case_sha256[spec]
    # Only now, and only if every TUNE_CASE ran: a run that stops before here
    # or skips one leaves untuned tables, which the next run must not keep.
    if None not in out_of_memory:
        manifest["tune_cases_sha256"] = tune_cases_sha256
    (package_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("verifying")
    _verify(args.package, recipe, results)


if __name__ == "__main__":
    try:
        main()
    except _Unsupported as e:
        sys.exit(f"unsupported Inductor output: {e}")

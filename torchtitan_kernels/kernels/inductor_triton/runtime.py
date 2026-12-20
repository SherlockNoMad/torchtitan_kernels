# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Runtime for kernels frozen from Inductor's output of an op's native reference.

``generate`` compiles an op's native reference (``interfaces/<op>.py``) with
Inductor and writes one module per specialization to the kernel's
``generated/``. A module holds Inductor's Triton kernels, each pinned to the
launch config Inductor chose, and two functions transcribed from Inductor's
wrapper code:

- ``forward(primals) -> outputs``: the function's forward on its tensor inputs.
  Returns the distinct tensors it produces: the function's outputs and what
  backward needs. None aliases an input or
  another output, as custom ops require; an output that is a view of an input
  is rebuilt from the input instead (``OUTPUTS``).
- ``backward(primals, forward_outputs, tangents) -> grads``: rebuilds what
  forward saved (views of the inputs included), runs the backward, and returns
  the distinct gradient tensors. A forward-only op (no output requires grad)
  has none.

A specialization whose ``forward`` also writes tensors for ``backward`` (not
just the outputs) can have a no-grad forward too, which calls that need no
gradient run: a forward-only module (in its own file), compiled with grad
disabled as torch.compile's inference graph is, which writes only the
outputs. Its ``INPUTS`` and ``SCALARS`` are the specialization's and its
``GUARDS`` among the specialization's, so it runs every input the
specialization does.

Sizes Inductor compiled as symbolic (a dynamic token count, a stride) are
recomputed inside these functions from their inputs, so one specialization
covers every value of them, as a hand-written kernel that takes them as
runtime arguments would. Metadata:

- ``INPUTS``: the ``(sizes, strides, storage_offset, dtype)`` pattern each
  input must match. An entry is an int, or a string naming a symbolic
  expression (``"s47"``, ``"4*s86"``). ``storage_offset`` is None unless the
  compile made it symbolic (a view into a larger tensor), when guards may use
  it; kernels take each input's data pointer, so any offset works otherwise.
- ``OUTPUTS``: for each function output, its index in ``forward``'s outputs,
  or ``("view", i, sizes, strides, storage_offset)`` if it is a view of input
  ``i`` (``split``'s outputs; a custom op can't return it, so the runtime
  rebuilds it from the input and returns it from the autograd function, as
  AOTAutograd does, and it aliases the input as eager's does), with entries
  as in ``INPUTS`` and the storage offset counted from the input's.
- ``TANGENTS``: the function outputs that take a gradient, by index, in the
  order ``backward`` takes their tangents; empty for a forward-only op.
- ``GRADS``: for each input, its gradient's index in ``backward``'s outputs,
  ``("tangent", i)`` if the gradient is ``backward``'s tangent ``i`` itself
  (``x``'s in ``x + f(y)``; passed on without a copy, as eager autograd does),
  ``("view", i, sizes, strides, storage_offset)`` as in ``OUTPUTS`` if it is
  a view of ``backward``'s output ``i`` that other gradients also view (cat's
  backward slices one buffer into each input's gradient; a custom op can't
  return aliasing tensors, so ``backward`` returns the buffer once),
  ``("slice", i, dim, start, length)`` if it is
  ``tangent_i.narrow(dim, start, length)`` (cat's backward slicing the
  output's gradient, a tangent, into an input's; rebuilt from the tangent,
  aliasing it as eager's does), with ``start`` and ``length`` entries as in
  ``INPUTS``, or ``None``.
- ``GUARDS``: Python expressions of the symbols that must hold for the
  kernels to be correct: the guards Inductor and Dynamo recorded while
  compiling, such as int32 indexing (``"s47*s50*s77 <= 2147483647"``) or a
  divisibility (``"(s2 % 4) == 0"``), then the recipe's minimum sizes
  (``"s14 >= 32768"``). Inputs that fail one don't fit the specialization.
- ``SCALARS``: the function's non-tensor arguments (None, ints, floats,
  bools, and lists or tuples of them), positional ones by index and keyword
  ones by name, e.g. ``{"alpha": 1.702, "limit": 7.0}``. They were
  compile-time constants, as Inductor compiles Python scalars, so the kernels
  hold their values: a call fits the specialization only if it passes exactly
  these arguments, each of the same type and equal value. An optional tensor
  argument is None in a specialization compiled without it, and a call that
  passes a tensor there needs a specialization compiled with one.

Nothing here runs Dynamo, AOTAutograd, or Inductor; the only compiler at run
time is Triton, building the frozen kernel source.
"""

import ast
import hashlib
import importlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, TYPE_CHECKING

import torch
import triton
from torch._subclasses.fake_tensor import is_fake
from triton import knobs
from triton.runtime.driver import driver

from torchtitan_kernels.kernels.custom_ops import define_op, plain_eager

if TYPE_CHECKING:
    from torchtitan_kernels.interfaces.numerics import Numerics

_GENERATE = "torchtitan_kernels.kernels.inductor_triton.generate"
_MAX_Y_GRID = 65535  # torch._inductor.runtime.runtime_utils.get_max_y_grid


def _cdiv(a: int, b: int) -> int:
    # Not triton.cdiv: a ConstexprFunction, about 1 us per call from Python,
    # and a launch grid takes up to 4.
    return -(-a // b)


# One namespace per backend, so two backends can each implement an op.
_OP_NAMESPACE = "torchtitan_kernels_inductor_triton"


# ---------------------------------------------------------------------------
# Called by generated modules (names match Inductor's wrapper code).
# ---------------------------------------------------------------------------


def empty_strided_cuda(
    size: Sequence[int], stride: Sequence[int], dtype: torch.dtype
) -> torch.Tensor:
    """Allocate on the current CUDA device."""
    return torch.empty_strided(size, stride, dtype=dtype, device="cuda")


def reinterpret_tensor(
    base: torch.Tensor, size: Sequence[int], stride: Sequence[int], offset: int
) -> torch.Tensor:
    """View ``base``, with ``offset`` elements past its storage offset."""
    return base.as_strided(size, stride, base.storage_offset() + offset)


def as_layout(
    tensor: torch.Tensor, size: Sequence[int], stride: Sequence[int]
) -> torch.Tensor:
    """Copy a tangent into the layout the backward was compiled for, if needed."""
    if tuple(tensor.stride()) == tuple(stride):
        return tensor
    out = torch.empty_strided(size, stride, dtype=tensor.dtype, device=tensor.device)
    return out.copy_(tensor)


def assert_size_stride(
    tensor: torch.Tensor,
    size: Sequence[int],
    stride: Sequence[int],
    name: str | None = None,
) -> None:
    if tuple(tensor.shape) != tuple(size) or tuple(tensor.stride()) != tuple(stride):
        raise AssertionError(
            f"{name or 'tensor'}: expected size {tuple(size)} stride {tuple(stride)}, "
            f"got size {tuple(tensor.shape)} stride {tuple(tensor.stride())}"
        )


def assert_size_stride_grouped(
    tensors: Sequence[torch.Tensor],
    sizes: Sequence[Sequence[int]],
    strides: Sequence[Sequence[int]],
    name: str | None = None,
) -> None:
    for tensor, size, stride in zip(tensors, sizes, strides, strict=True):
        assert_size_stride(tensor, size, stride, name)


class FrozenTritonKernel:
    """A ``@triton.jit`` kernel launched with one fixed config.

    ``run(*args)`` takes the kernel's non-constexpr arguments, as Inductor's
    launcher does, and launches on the current stream. With fake tensors (a
    custom op's fake implementation, tracing) it launches nothing.

    The first launch for each Triton specialization of the arguments (dtypes,
    pointer alignment, integer ranges and divisibility, which Triton's binder
    computes) goes through ``JITFunction.run``, which compiles the kernel; later
    ones launch that compiled kernel directly, as ``JITFunction.run`` would,
    without its per-call overhead (about 10 us).
    """

    def __init__(
        self,
        fn: triton.runtime.JITFunction,
        *,
        grid: str,
        num_warps: int,
        num_stages: int,
        options: dict[str, Any],
        constexprs: dict[str, int],
    ) -> None:
        if grid not in (
            "Grid1D",
            "Grid2D",
            "Grid2DWithYZOverflow",
            "SplitScanGrid",
            "MixOrderReductionGrid",
        ):
            raise ValueError(f"Unsupported Inductor grid type {grid!r}.")
        self.fn = fn
        self.grid = grid
        self.constexprs = constexprs
        # Match the options Inductor compiles with (triton_heuristics
        # _create_compile_options): no overflow sanitizer, and debug asserts
        # only where ``options`` turns them on (bounds checks on indices).
        self.launch_kwargs = {
            **constexprs,
            "num_warps": num_warps,
            "num_stages": num_stages,
            "debug": False,
            "sanitize_overflow": False,
            **options,
        }
        self._numel_index = {
            name: fn.arg_names.index(name)
            for name in ("xnumel", "ynumel", "r0_numel")
            if name in fn.arg_names
        }
        # Compiled kernels, by device, argument specialization and the knobs
        # JITFunction.run adds to the compile options.
        self._compiled: dict[tuple[Any, ...], Any] = {}

    def _grid(self, args: Sequence[Any]) -> tuple[int, ...]:
        # As torch._inductor.runtime.triton_heuristics' grid types.
        if self.grid == "SplitScanGrid":
            # A program per R0_BLOCK of the scanned dim, per scanned row.
            r = args[self._numel_index["r0_numel"]]
            return (
                _cdiv(r, self.constexprs["R0_BLOCK"]),
                args[self._numel_index["xnumel"]],
            )
        if self.grid == "MixOrderReductionGrid":
            # A program per RSPLIT_SIZE rows; it adds their column partial sums
            # into its row of the wrapper's workspace.
            return (
                _cdiv(
                    args[self._numel_index["xnumel"]], self.constexprs["RSPLIT_SIZE"]
                ),
            )
        x = _cdiv(args[self._numel_index["xnumel"]], self.constexprs["XBLOCK"])
        if self.grid == "Grid1D":
            return (x,)
        y = _cdiv(args[self._numel_index["ynumel"]], self.constexprs["YBLOCK"])
        if self.grid == "Grid2D":
            return (x, y)
        # Grid2DWithYZOverflow: y blocks beyond the CUDA y-grid limit spill
        # into z; the kernel recombines them as program_id(1) + program_id(2) *
        # num_programs(1).
        z = _cdiv(y, _MAX_Y_GRID)
        return (x, 0 if z == 0 else _cdiv(y, z), z)

    def run(self, *args: Any) -> None:
        # The arguments are all fake or all real (under fake mode the wrapper
        # code allocates fake buffers), so the first tensor decides.
        if is_fake(next(a for a in args if isinstance(a, torch.Tensor))):
            return
        grid = self._grid(args)
        # What JITFunction.run does per launch (Triton is pinned by the
        # manifest's target): bind and specialize the arguments, then look the
        # compiled kernel up by the specialization and compile options.
        # TODO: this reaches into Triton internals (JITFunction.device_caches,
        # its binder, CompiledKernel's launcher signature); a public
        # low-overhead launch API in Triton would replace it.
        device = driver.active.get_current_device()
        binder = self.fn.device_caches[device][-1]
        params, specialization, _ = binder(*args, **self.constexprs)
        key = (
            device,
            *specialization,
            knobs.runtime.debug,
            knobs.compilation.instrumentation_mode,
            knobs.compilation.fpsan_homomorphic_casts,
        )
        kernel = self._compiled.get(key)
        # Hooks that change JITFunction.run's behavior take its path.
        if (
            kernel is None
            or self.fn.pre_run_hooks
            or knobs.runtime.add_stages_inspection_hook is not None
        ):
            self._compiled[key] = self.fn[grid](*args, **self.launch_kwargs)
            return
        stream = driver.active.get_current_stream(device)
        launch_args = params.values()
        enter_hook = knobs.runtime.launch_enter_hook
        grid_x, grid_y, grid_z = (*grid, 1, 1)[:3]
        kernel.run(
            grid_x,
            grid_y,
            grid_z,
            stream,
            kernel.function,
            kernel.packed_metadata,
            # As CompiledKernel.launch_metadata: None without a hook to read it.
            None
            if enter_hook is None
            else kernel.launch_metadata(grid, stream, *launch_args),
            enter_hook,
            knobs.runtime.launch_exit_hook,
            *launch_args,
        )


def frozen_kernel(
    *,
    grid: str,
    num_warps: int,
    num_stages: int,
    options: dict[str, Any],
    **constexprs: int,
) -> Callable[[triton.runtime.JITFunction], FrozenTritonKernel]:
    """Pin a ``@triton.jit`` kernel to the launch config Inductor chose."""

    def decorate(fn: triton.runtime.JITFunction) -> FrozenTritonKernel:
        return FrozenTritonKernel(
            fn,
            grid=grid,
            num_warps=num_warps,
            num_stages=num_stages,
            options=options,
            constexprs=constexprs,
        )

    return decorate


# ---------------------------------------------------------------------------
# Region runtime.
# ---------------------------------------------------------------------------


def _is_symbol(entry: Any) -> bool:
    return isinstance(entry, str) and entry.isidentifier()


# A compiled ``INPUTS`` entry: an int, a symbol name, or an expression of the
# symbols, compiled to a function of them.
_Entry = int | str | Callable[..., int]


# Names a symbolic expression may call (sympy's Max and Min, as printed).
_EXPRESSION_GLOBALS = {"__builtins__": {}, "max": max, "min": min}


# An ``INPUTS`` entry: sizes, strides, storage offset (or None), dtype.
_Input = tuple[tuple[Any, ...], tuple[Any, ...], Any, torch.dtype]


def _symbols(inputs: Sequence[_Input]) -> list[str]:
    """The symbols an ``INPUTS`` pattern binds, sorted."""
    return sorted(
        {
            e
            for sizes, strides, offset, _ in inputs
            for e in (*sizes, *strides, offset)
            if _is_symbol(e)
        }
    )


def _compile_expression(expr: str, symbols: list[str]) -> Callable[..., Any]:
    """``expr`` as a function of ``symbols``, compiled once, at load time.

    Matching then runs no ``eval``, so it traces under ``torch.compile``.
    """
    names = {
        node.id
        for node in ast.walk(ast.parse(expr, mode="eval"))
        if isinstance(node, ast.Name)
    } - set(_EXPRESSION_GLOBALS)
    if not names <= set(symbols):
        raise ValueError(
            f"Expression {expr!r} uses sizes no input binds: "
            f"{sorted(names - set(symbols))}"
        )
    return eval(  # noqa: S307
        f"lambda {', '.join(symbols)}: {expr}", dict(_EXPRESSION_GLOBALS)
    )


def _compile_entry(entry: Any, symbols: list[str]) -> _Entry:
    if isinstance(entry, int) or _is_symbol(entry):
        return entry
    return _compile_expression(entry, symbols)


def _compile_inputs(
    inputs: Sequence[_Input],
) -> list[tuple[list[_Entry], _Entry | None, torch.dtype]]:
    """Compile an ``INPUTS`` pattern's expressions once, at load time."""
    symbols = _symbols(inputs)
    return [
        (
            [_compile_entry(e, symbols) for e in (*sizes, *strides)],
            None if offset is None else _compile_entry(offset, symbols),
            dtype,
        )
        for sizes, strides, offset, dtype in inputs
    ]


def _match(
    pattern: list[tuple[list[_Entry], _Entry | None, torch.dtype]],
    tensors: Sequence[torch.Tensor],
) -> dict[str, int] | None:
    """The symbols ``tensors`` bind if they fit a compiled ``INPUTS`` pattern."""
    if len(pattern) != len(tensors):
        return None
    pairs, offsets = [], []
    for (entries, offset, dtype), t in zip(pattern, tensors):
        if t.dtype != dtype or 2 * t.dim() != len(entries):
            return None
        pairs += zip(entries, (*t.shape, *t.stride()))
        if offset is not None:
            offsets.append((offset, t.storage_offset()))
    symbols: dict[str, int] = {}
    for want, got in pairs:
        if isinstance(want, str) and symbols.setdefault(want, got) != got:
            return None
    # Dynamo compiles a size or stride symbol on the assumption that it is not
    # 0 or 1 (an offset symbol's assumptions are among the guards).
    if any(value < 2 for value in symbols.values()):
        return None
    for want, got in offsets:
        if isinstance(want, str) and symbols.setdefault(want, got) != got:
            return None
    pairs += offsets
    if all(
        (want if isinstance(want, int) else want(**symbols)) == got
        for want, got in pairs
        if not isinstance(want, str)
    ):
        return symbols
    return None


def compile_views(
    module: ModuleType,
) -> tuple[Any, dict[int, Any], dict[int, Any]] | None:
    """A module's ``("view", ...)`` ``OUTPUTS`` and ``GRADS`` entries and its
    ``("slice", ...)`` ``GRADS`` entries, each compiled and by position, with
    the ``INPUTS`` pattern that binds their symbols; None if it has none."""
    symbols = _symbols(module.INPUTS)

    def compiled(entries: Sequence[Any]) -> dict[int, Any]:
        views = {
            j: (
                e[1],
                len(e[2]),
                [_compile_entry(x, symbols) for x in (*e[2], *e[3], e[4])],
            )
            for j, e in enumerate(entries)
            if isinstance(e, tuple) and e[0] == "view"
        }
        slices = {
            j: (e[1], e[2], [_compile_entry(x, symbols) for x in e[3:]])
            for j, e in enumerate(entries)
            if isinstance(e, tuple) and e[0] == "slice"
        }
        return {**views, **slices}

    outputs, grads = compiled(module.OUTPUTS), compiled(module.GRADS)
    if not (outputs or grads):
        return None
    return _compile_inputs(module.INPUTS), outputs, grads


def _view(
    base: torch.Tensor,
    view: Any,
    symbols: dict[str, int],
    base_offset: int,
) -> torch.Tensor:
    """``base`` viewed as a compiled ``("view", ...)`` entry says; its storage
    offset counts from ``base_offset``, ``base``'s own, as
    ``reinterpret_tensor``'s does."""
    _, n, entries = view
    values = _values(entries, symbols)
    return base.as_strided(values[:n], values[n : 2 * n], base_offset + values[-1])


def _values(entries: Sequence[_Entry], symbols: dict[str, int]) -> list[int]:
    """Compiled entries' values, given the symbols' values."""
    return [
        e if isinstance(e, int) else symbols[e] if isinstance(e, str) else e(**symbols)
        for e in entries
    ]


def function_outputs(
    module: ModuleType,
    views: tuple[Any, dict[int, Any], dict[int, Any]] | None,
    primals: Sequence[torch.Tensor],
    forward_outputs: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    """The function's outputs, as ``OUTPUTS`` says, from ``forward``'s outputs
    ``forward_outputs`` and the inputs; ``views`` is ``compile_views(module)``."""
    if views is None or not views[1]:
        return [forward_outputs[i] for i in module.OUTPUTS]
    symbols = _match(views[0], primals)
    return [
        _view(primals[o[1]], views[1][j], symbols, primals[o[1]].storage_offset())
        if isinstance(o, tuple)
        else forward_outputs[o]
        for j, o in enumerate(module.OUTPUTS)
    ]


def gradients(
    module: ModuleType,
    views: tuple[Any, dict[int, Any], dict[int, Any]] | None,
    primals: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor],
    tangents: Sequence[torch.Tensor],
) -> list[torch.Tensor | None]:
    """Each input's gradient, as ``GRADS`` says, from ``backward``'s outputs
    ``grads`` and its tangents; ``views`` is ``compile_views(module)``."""
    symbols = _match(views[0], primals) if views and views[2] else {}
    result: list[torch.Tensor | None] = []
    for j, g in enumerate(module.GRADS):
        if g is None or isinstance(g, int):
            result.append(None if g is None else grads[g])
        elif g[0] == "tangent":
            result.append(tangents[g[1]])
        elif g[0] == "slice":
            # narrow, not the compiled strides: the tangent can arrive in
            # another layout, which the backward copies into the compiled one.
            _, dim, entries = views[2][j]
            start, length = _values(entries, symbols)
            result.append(tangents[g[1]].narrow(dim, start, length))
        else:
            # The view's base is a buffer the backward allocated with
            # empty_strided_cuda (generate rejects a gradient that is a view of
            # anything else), so its storage offset is 0. Not reading it keeps
            # the backward traceable: Dynamo can't trace storage_offset() in an
            # autograd.Function's backward (torch.compile(fullgraph=True)).
            result.append(_view(grads[g[1]], views[2][j], symbols, 0))
    return result


def _num_symbols(module: ModuleType) -> int:
    return len(_symbols(module.INPUTS))


def call_scalars(args: Sequence[Any], kwargs: dict[str, Any]) -> dict[int | str, Any]:
    """A call's non-tensor arguments, as ``SCALARS`` records them."""
    scalars: dict[int | str, Any] = {
        i: a for i, a in enumerate(args) if not isinstance(a, torch.Tensor)
    }
    scalars.update(kwargs)
    return scalars


def _same_scalar(recorded: Any, given: Any) -> bool:
    """Whether ``given`` is ``recorded`` exactly, types included, at every
    level: Inductor compiles 7 and 7.0, or [7] and [7.0], as different
    constants. (Not by ``repr``: a symbolic int has none under Dynamo.)"""
    if type(given) is not type(recorded):
        return False
    if isinstance(recorded, (list, tuple)):
        return len(given) == len(recorded) and all(
            _same_scalar(r, g) for r, g in zip(recorded, given)
        )
    return given == recorded


def _same_scalars(recorded: dict[int | str, Any], given: dict[int | str, Any]) -> bool:
    return set(recorded) == set(given) and all(
        _same_scalar(v, given[k]) for k, v in recorded.items()
    )


def _scalar_key(value: Any) -> Any:
    """``value`` as ``_same_scalar`` tells it apart: its type and value, at
    every level."""
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_scalar_key(v) for v in value))
    if value is None or type(value) in (bool, int, float):
        return (type(value), value)
    # No SCALARS entry holds this type, so the call fits no specialization;
    # by identity, as the value may be unhashable.
    return (type(value), id(value))


def _call_key(args: Sequence[Any], kwargs: dict[str, Any]) -> tuple[Any, ...]:
    """Everything ``FrozenRegion.specialization`` reads from a call: each
    tensor argument's dtype, sizes, strides and storage offset, and each other
    argument's position or name, type and value."""
    return (
        *(
            (a.dtype, a.shape, a.stride(), a.storage_offset())
            if isinstance(a, torch.Tensor)
            else _scalar_key(a)
            for a in args
        ),
        *((k, _scalar_key(v)) for k, v in kwargs.items()),
    )


# Calls whose specialization a FrozenRegion remembers. A model calls a region
# with a few layouts, at a few token counts; the bound only stops shapes that
# change every call from growing the cache without limit.
_MAX_CACHED_CALLS = 256


class _FrozenRegionFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any, region: "FrozenRegion", specialization: str, *primals: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        module = region.specializations[specialization]
        outputs = region._forward(specialization, list(primals))
        ctx.region = region
        ctx.specialization = specialization
        ctx.num_primals = len(primals)
        ctx.save_for_backward(*primals, *outputs)
        results = tuple(
            function_outputs(module, region._views[specialization], primals, outputs)
        )
        ctx.mark_non_differentiable(
            *(r for i, r in enumerate(results) if i not in module.TANGENTS)
        )
        return results

    @staticmethod
    def backward(ctx: Any, *tangents: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        module = ctx.region.specializations[ctx.specialization]
        saved = ctx.saved_tensors
        primals, outputs = saved[: ctx.num_primals], saved[ctx.num_primals :]
        # backward's tangents: those of the outputs in TANGENTS, which a
        # ("tangent", i) gradient indexes.
        backward_tangents = [tangents[i] for i in module.TANGENTS]
        backward = (
            ctx.region._backward_impl
            if plain_eager((*primals, *outputs, *backward_tangents))
            else ctx.region.backward_op
        )
        grads = backward(
            ctx.specialization, list(primals), list(outputs), backward_tangents
        )
        views = ctx.region._views[ctx.specialization]
        return (
            None,
            None,
            *gradients(module, views, primals, grads, backward_tangents),
        )


class FrozenRegion:
    """An op's frozen forward and backward, as custom ops.

    Registers ``torchtitan_kernels_inductor_triton::{name}_forward`` and
    ``..._backward``, and loads every specialization listed in the kernel's
    ``manifest.json``, and its no-grad forward if it has one, checking each
    generated file against its recorded sha256. With no manifest (while
    ``generate`` rebuilds it), it loads none.
    Inputs that fit no specialization (tensor layouts, or the non-tensor
    arguments it was compiled with) raise ``ValueError``, as does running on
    a GPU or Triton version other than the manifest's target: the kernel's
    numerics were verified only there. When several specializations fit, the
    one with the fewest symbolic sizes runs, and of those the first in the
    manifest (the recipe's order).

    Calls go through the custom ops wherever something observes them
    (torch.compile, export, fake tensors, dispatch modes, tensor subclasses);
    a plain eager call runs their implementations directly, the same
    generated code.

    Args:
        name: Op name prefix, unique in ``torchtitan_kernels_inductor_triton``.
        package: Import path of the kernel package that holds ``manifest.json``
            and ``generated/``.
    """

    def __init__(self, name: str, package: str) -> None:
        self.package = package
        self.load()

        # ``specialization`` names a generated module: a specialization, or
        # the no-grad forward of one (``no_grad_forwards``).
        def forward(
            specialization: str, primals: list[torch.Tensor]
        ) -> list[torch.Tensor]:
            self._check_target()
            return self.modules[specialization].forward(primals)

        def forward_fake(
            specialization: str, primals: list[torch.Tensor]
        ) -> list[torch.Tensor]:
            return self.modules[specialization].forward(primals)

        def backward(
            specialization: str,
            primals: list[torch.Tensor],
            forward_outputs: list[torch.Tensor],
            tangents: list[torch.Tensor],
        ) -> list[torch.Tensor]:
            self._check_target()
            module = self.specializations[specialization]
            return module.backward(primals, forward_outputs, tangents)

        def backward_fake(
            specialization: str,
            primals: list[torch.Tensor],
            forward_outputs: list[torch.Tensor],
            tangents: list[torch.Tensor],
        ) -> list[torch.Tensor]:
            module = self.specializations[specialization]
            return module.backward(primals, forward_outputs, tangents)

        self.forward_op = define_op(
            _OP_NAMESPACE, f"{name}_forward", forward, forward_fake
        )
        self.backward_op = define_op(
            _OP_NAMESPACE, f"{name}_backward", backward, backward_fake
        )
        # The custom ops' implementations, which a call runs directly where
        # dispatching to them would change nothing (plain_eager).
        self._forward_impl = forward
        self._backward_impl = backward

    def load(self) -> None:
        """(Re)load the specializations in the kernel's ``manifest.json``."""
        package_dir = Path(importlib.import_module(self.package).__file__).parent
        manifest_path = package_dir / "manifest.json"
        self.manifest = (
            json.loads(manifest_path.read_text()) if manifest_path.exists() else None
        )
        # Every generated module, by name: the specializations, and their
        # no-grad forwards.
        self.modules: dict[str, ModuleType] = {}
        self.specializations: dict[str, ModuleType] = {}
        # Specialization -> the name of its no-grad forward, if it has one.
        self.no_grad_forwards: dict[str, str] = {}
        for spec, info in (self.manifest or {"specializations": {}})[
            "specializations"
        ].items():
            for entry in (info, info.get("no_grad")):
                if entry is None:
                    continue
                path = package_dir / entry["file"]
                sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
                if sha256 != entry["sha256"]:
                    raise ValueError(
                        f"{path} does not match its manifest sha256; regenerate it "
                        f"with {_GENERATE} instead of editing it."
                    )
                self.modules[path.stem] = importlib.import_module(
                    f"{self.package}.generated.{path.stem}"
                )
            self.specializations[spec] = self.modules[spec]
            if "no_grad" in info:
                self.no_grad_forwards[spec] = Path(info["no_grad"]["file"]).stem
        self._patterns = {
            spec: _compile_inputs(module.INPUTS)
            for spec, module in self.specializations.items()
        }
        self._views = {
            name: compile_views(module) for name, module in self.modules.items()
        }
        self._guards = {
            spec: [
                (guard, _compile_expression(guard, _symbols(module.INPUTS)))
                for guard in module.GUARDS
            ]
            for spec, module in self.specializations.items()
        }
        # Most specific first, so a static specialization beats a dynamic one;
        # the sort is stable, so the manifest's order breaks ties.
        self._search_order = sorted(
            self.specializations, key=lambda s: _num_symbols(self.specializations[s])
        )
        self._target_checked = False
        self._specialization_cache: dict[tuple[Any, ...], str] = {}

    def numerics(self, specialization: str) -> "Numerics":
        """The numerics ``specialization`` declares, for every input it can
        run: its entry in the recipe's ``SPECIALIZATION_NUMERICS``, else the
        recipe's ``NUMERICS`` (the backend's, which every specialization
        guarantees)."""
        if specialization not in self.specializations:
            raise ValueError(
                f"{self.package} has no specialization {specialization!r}; "
                f"available: {sorted(self.specializations)}"
            )
        recipe = importlib.import_module(f"{self.package}.recipe")
        own = getattr(recipe, "SPECIALIZATION_NUMERICS", {})
        return own.get(specialization, recipe.NUMERICS)

    def _check_target(self) -> None:
        if self._target_checked:
            return
        target = self.manifest["target"]
        found = {
            "triton": triton.__version__,
            "compute_capability": list(torch.cuda.get_device_capability()),
        }
        for key, value in found.items():
            if value != target[key]:
                raise ValueError(
                    f"Kernel verified for {key}={target[key]}, running with "
                    f"{key}={value}. Regenerate it with {_GENERATE} on this target."
                )
        self._target_checked = True

    def specialization(self, args: Sequence[Any], **kwargs: Any) -> str:
        """Name of the specialization that runs the function's arguments
        ``args`` and ``kwargs``; raises if none fits.

        Remembers the answer for each call layout (``_call_key``), so
        matching patterns and checking guards runs once per layout. Not while
        compiling: there sizes and scalars may be symbolic, and Dynamo traces
        the matching itself.
        """
        if torch.compiler.is_compiling():
            return self._find_specialization(args, kwargs)
        key = _call_key(args, kwargs)
        spec = self._specialization_cache.get(key)
        if spec is None:
            spec = self._find_specialization(args, kwargs)
            if len(self._specialization_cache) >= _MAX_CACHED_CALLS:
                del self._specialization_cache[next(iter(self._specialization_cache))]
            self._specialization_cache[key] = spec
        return spec

    def _find_specialization(self, args: Sequence[Any], kwargs: dict[str, Any]) -> str:
        return self._fitting(args, kwargs, first_only=True)[0]

    def fitting_specializations(self, args: Sequence[Any], **kwargs: Any) -> list[str]:
        """Names of every specialization that can run ``args`` and ``kwargs``
        (scalars, input layouts and guards fit), the one ``specialization``
        picks first; raises if none fits."""
        return self._fitting(args, kwargs, first_only=False)

    def _fitting(
        self, args: Sequence[Any], kwargs: dict[str, Any], *, first_only: bool
    ) -> list[str]:
        if not self.specializations:
            raise ValueError(
                f"{self.package} has no generated specializations; run {_GENERATE}."
            )
        scalars = call_scalars(args, kwargs)
        search_order = [
            spec
            for spec in self._search_order
            if _same_scalars(self.specializations[spec].SCALARS, scalars)
        ]
        if not search_order:
            compiled = list(
                dict.fromkeys(
                    repr(self.specializations[s].SCALARS) for s in self._search_order
                )
            )
            raise ValueError(
                f"No frozen specialization was compiled for the scalar arguments "
                f"{scalars}; available: {'; '.join(compiled)}. Add one to the "
                f"kernel's recipe.py and run {_GENERATE}."
            )
        primals = [a for a in args if isinstance(a, torch.Tensor)]
        fitting, failed = [], []
        for spec in search_order:
            symbols = _match(self._patterns[spec], primals)
            if symbols is None:
                continue
            guard = next(
                (guard for guard, holds in self._guards[spec] if not holds(**symbols)),
                None,
            )
            if guard is not None:
                failed.append(f"{spec} fits but needs {guard}")
                continue
            fitting.append(spec)
            if first_only:
                break
        if fitting:
            return fitting
        found = [
            (tuple(t.shape), tuple(t.stride()), t.storage_offset(), t.dtype)
            for t in primals
        ]
        raise ValueError(
            f"No frozen specialization fits inputs {found}"
            + (f" ({'; '.join(failed)})" if failed else "")
            + "; available: "
            + "; ".join(f"{s}: {self.specializations[s].INPUTS}" for s in search_order)
            + f". Add one to the kernel's recipe.py and run {_GENERATE}."
        )

    def __call__(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        """Run the frozen function on the reference's arguments.

        With grad enabled, a tensor input that requires grad but that the
        specialization was generated without a gradient for (any input of a
        forward-only op) raises ``ValueError``: its gradient would be lost. A
        forward-only op, or a call that needs no gradient, runs without
        autograd, on the specialization's no-grad forward if it has one.
        """
        spec = self.specialization(args, **kwargs)
        primals = [a for a in args if isinstance(a, torch.Tensor)]
        module = self.specializations[spec]
        needs_grad = torch.is_grad_enabled() and any(p.requires_grad for p in primals)
        if needs_grad:
            for i, (p, grad) in enumerate(zip(primals, module.GRADS)):
                if p.requires_grad and grad is None:
                    raise ValueError(
                        f"{self.package} specialization {spec!r} was generated "
                        f"without a gradient for input {i}, which requires grad."
                    )
        if not (needs_grad and module.TANGENTS):
            name = self.no_grad_forwards.get(spec, spec)
            outputs = self._forward(name, primals)
            return tuple(
                function_outputs(
                    self.modules[name], self._views[name], primals, outputs
                )
            )
        return _FrozenRegionFunction.apply(self, spec, *primals)

    def _forward(self, spec: str, primals: list[torch.Tensor]) -> list[torch.Tensor]:
        if plain_eager(primals):
            return self._forward_impl(spec, primals)
        return self.forward_op(spec, primals)

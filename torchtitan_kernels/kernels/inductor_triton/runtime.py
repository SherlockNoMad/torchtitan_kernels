# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Runtime for kernels frozen from Inductor's output of an op's native reference.

``generate`` compiles an op's native reference (``interfaces/<op>.py``) with
Inductor and writes one module per specialization to the kernel's
``generated/``. A module holds Inductor's Triton kernels, each with the launch
configs ``generate`` tuned for it (one per range of problem sizes), and two
functions transcribed from Inductor's wrapper code:

- ``forward(primals) -> outputs``: the function's forward on its tensor inputs.
  Returns the distinct tensors it produces: the function's outputs and what
  backward needs. None aliases an input or
  another output, as custom ops require.
- ``backward(primals, forward_outputs, tangents) -> grads``: rebuilds what
  forward saved (views of the inputs included), runs the backward, and returns
  the distinct gradient tensors.

Sizes Inductor compiled as symbolic (a dynamic token count, a stride) are
recomputed inside these functions from their inputs, so one specialization
covers every value of them, as a hand-written kernel that takes them as
runtime arguments would. Metadata:

- ``INPUTS``: the ``(sizes, strides, dtype)`` pattern each input must match.
  An entry is an int, or a string naming a symbolic expression (``"s47"``,
  ``"4*s86"``).
- ``OUTPUTS``: for each function output, its index in ``forward``'s outputs.
- ``GRADS``: for each input, its gradient's index in ``backward``'s outputs, or
  ``None``.
- ``GUARDS``: Python expressions of the symbols that must hold for the
  kernels to be correct: the guards Inductor and Dynamo recorded while
  compiling, such as int32 indexing (``"s47*s50*s77 <= 2147483647"``) or a
  divisibility (``"(s2 % 4) == 0"``). Inputs that fail one don't fit the
  specialization.

Nothing here runs Dynamo, AOTAutograd, or Inductor, and nothing tunes: a
kernel launches with the config its module lists for the problem size. The only
compiler at run time is Triton, building the frozen kernel source once per
config.
"""

import ast
import bisect
import hashlib
import importlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import triton
from torch._subclasses.fake_tensor import is_fake

_GENERATE = "torchtitan_kernels.kernels.inductor_triton.generate"
_MAX_Y_GRID = 65535  # torch._inductor.runtime.runtime_utils.get_max_y_grid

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
    """A ``@triton.jit`` kernel launched with configs fixed at generation time.

    ``configs`` lists ``(max_numel, config)`` pairs, ``max_numel`` increasing
    and None (no bound) last; a launch with ``numel`` elements (``xnumel``, or
    ``xnumel * ynumel`` for a 2D grid) runs the first config whose bound
    covers it. A config holds ``num_warps``, ``num_stages`` and the block-size
    constexprs (``XBLOCK``, ``YBLOCK``).

    ``run(*args)`` takes the kernel's non-constexpr arguments, as Inductor's
    launcher does, and launches on the current stream. With fake tensors (a
    custom op's fake implementation, tracing) it launches nothing.
    """

    def __init__(
        self,
        fn: triton.runtime.JITFunction,
        *,
        grid: str,
        options: dict[str, Any],
        configs: Sequence[tuple[int | None, dict[str, int]]],
    ) -> None:
        if grid not in ("Grid1D", "Grid2D", "Grid2DWithYZOverflow"):
            raise ValueError(f"Unsupported Inductor grid type {grid!r}.")
        bounds = [bound for bound, _ in configs]
        if not bounds or bounds[-1] is not None or None in bounds[:-1]:
            raise ValueError(
                f"{fn.__name__}: the last config, and only it, is unbounded"
            )
        if bounds[:-1] != sorted(set(bounds[:-1])):
            raise ValueError(f"{fn.__name__}: config bounds must increase: {bounds}")
        self.fn = fn
        self.grid = grid
        self.options = dict(options)
        self.configs = [(bound, dict(config)) for bound, config in configs]
        self._bounds = bounds[:-1]
        # Match the options Inductor compiles with (triton_heuristics
        # _create_compile_options): no debug asserts, no overflow sanitizer.
        self._launch_kwargs = [
            {**config, "debug": False, "sanitize_overflow": False, **options}
            for _, config in self.configs
        ]
        self._numel_index = {
            name: fn.arg_names.index(name)
            for name in ("xnumel", "ynumel")
            if name in fn.arg_names
        }

    def numel(self, args: Sequence[Any]) -> int:
        """The problem size the config is chosen by."""
        numel = args[self._numel_index["xnumel"]]
        if self.grid != "Grid1D":
            numel *= args[self._numel_index["ynumel"]]
        return numel

    def config_index(self, args: Sequence[Any]) -> int:
        return bisect.bisect_left(self._bounds, self.numel(args))

    def _grid(self, args: Sequence[Any], config: dict[str, int]) -> tuple[int, ...]:
        # As torch._inductor.runtime.triton_heuristics' grid types.
        x = triton.cdiv(args[self._numel_index["xnumel"]], config["XBLOCK"])
        if self.grid == "Grid1D":
            return (x,)
        y = triton.cdiv(args[self._numel_index["ynumel"]], config["YBLOCK"])
        if self.grid == "Grid2D":
            return (x, y)
        # Grid2DWithYZOverflow: y blocks beyond the CUDA y-grid limit spill
        # into z; the kernel recombines them as program_id(1) + program_id(2) *
        # num_programs(1).
        z = triton.cdiv(y, _MAX_Y_GRID)
        return (x, 0 if z == 0 else triton.cdiv(y, z), z)

    def run(self, *args: Any) -> None:
        if any(isinstance(a, torch.Tensor) and is_fake(a) for a in args):
            return
        i = self.config_index(args)
        self.fn[self._grid(args, self.configs[i][1])](*args, **self._launch_kwargs[i])


def frozen_kernel(
    *,
    grid: str,
    options: dict[str, Any],
    configs: Sequence[tuple[int | None, dict[str, int]]],
) -> Callable[[triton.runtime.JITFunction], FrozenTritonKernel]:
    """Pin a ``@triton.jit`` kernel to the launch configs ``generate`` chose."""

    def decorate(fn: triton.runtime.JITFunction) -> FrozenTritonKernel:
        return FrozenTritonKernel(fn, grid=grid, options=options, configs=configs)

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


def _symbols(
    inputs: Sequence[tuple[tuple[Any, ...], tuple[Any, ...], torch.dtype]],
) -> list[str]:
    """The symbols an ``INPUTS`` pattern binds, sorted."""
    return sorted(
        {e for sizes, strides, _ in inputs for e in (*sizes, *strides) if _is_symbol(e)}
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


def _compile_inputs(
    inputs: Sequence[tuple[tuple[Any, ...], tuple[Any, ...], torch.dtype]],
) -> list[tuple[list[_Entry], int, torch.dtype]]:
    """Compile an ``INPUTS`` pattern's expressions once, at load time."""
    symbols = _symbols(inputs)
    compiled = []
    for sizes, strides, dtype in inputs:
        entries: list[_Entry] = []
        for entry in (*sizes, *strides):
            if isinstance(entry, int) or _is_symbol(entry):
                entries.append(entry)
            else:
                entries.append(_compile_expression(entry, symbols))
        compiled.append((entries, len(sizes), dtype))
    return compiled


def _match(
    pattern: list[tuple[list[_Entry], int, torch.dtype]],
    tensors: Sequence[torch.Tensor],
) -> dict[str, int] | None:
    """The symbols ``tensors`` bind if they fit a compiled ``INPUTS`` pattern."""
    if len(pattern) != len(tensors):
        return None
    pairs = []
    for (entries, ndim, dtype), t in zip(pattern, tensors):
        if t.dtype != dtype or t.dim() != ndim:
            return None
        pairs += zip(entries, (*t.shape, *t.stride()))
    symbols: dict[str, int] = {}
    for want, got in pairs:
        if isinstance(want, str) and symbols.setdefault(want, got) != got:
            return None
    # Dynamo compiles a symbol on the assumption that it is not 0 or 1.
    if any(value < 2 for value in symbols.values()):
        return None
    if all(
        (want if isinstance(want, int) else want(**symbols)) == got
        for want, got in pairs
        if not isinstance(want, str)
    ):
        return symbols
    return None


def _num_symbols(module: ModuleType) -> int:
    return len(
        {
            e
            for sizes, strides, _ in module.INPUTS
            for e in (*sizes, *strides)
            if _is_symbol(e)
        }
    )


class _FrozenRegionFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any, region: "FrozenRegion", specialization: str, *primals: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        module = region.specializations[specialization]
        outputs = region.forward_op(specialization, list(primals))
        ctx.region = region
        ctx.specialization = specialization
        ctx.num_primals = len(primals)
        ctx.save_for_backward(*primals, *outputs)
        return tuple(outputs[i] for i in module.OUTPUTS)

    @staticmethod
    def backward(ctx: Any, *tangents: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        module = ctx.region.specializations[ctx.specialization]
        saved = ctx.saved_tensors
        primals, outputs = saved[: ctx.num_primals], saved[ctx.num_primals :]
        grads = ctx.region.backward_op(
            ctx.specialization, list(primals), list(outputs), list(tangents)
        )
        return (None, None, *(None if i is None else grads[i] for i in module.GRADS))


class FrozenRegion:
    """An op's frozen forward and backward, as custom ops.

    Registers ``torchtitan_kernels_inductor_triton::{name}_forward`` and
    ``..._backward``, and loads every specialization listed in the kernel's
    ``manifest.json``, checking each generated file against its recorded
    sha256. With no manifest (while ``generate`` rebuilds it), it loads none.
    Inputs that fit no specialization raise ``ValueError``, as does running on
    a GPU or Triton version other than the manifest's target: the kernel's
    numerics were verified only there. When several specializations fit, the
    one with the fewest symbolic sizes runs: a model's specialization (its
    dims fixed) before the generic one.

    Args:
        name: Op name prefix, unique in ``torchtitan_kernels_inductor_triton``.
        package: Import path of the kernel package that holds ``manifest.json``
            and ``generated/``.
    """

    def __init__(self, name: str, package: str) -> None:
        self.package = package
        self.load()

        def forward(
            specialization: str, primals: list[torch.Tensor]
        ) -> list[torch.Tensor]:
            self._check_target()
            return self.specializations[specialization].forward(primals)

        def forward_fake(
            specialization: str, primals: list[torch.Tensor]
        ) -> list[torch.Tensor]:
            return self.specializations[specialization].forward(primals)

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

        self.forward_op = torch.library.custom_op(
            f"{_OP_NAMESPACE}::{name}_forward",
            forward,
            mutates_args=(),
            device_types="cuda",
        )
        self.forward_op.register_fake(forward_fake)
        self.backward_op = torch.library.custom_op(
            f"{_OP_NAMESPACE}::{name}_backward",
            backward,
            mutates_args=(),
            device_types="cuda",
        )
        self.backward_op.register_fake(backward_fake)

    def load(self) -> None:
        """(Re)load the specializations in the kernel's ``manifest.json``."""
        package_dir = Path(importlib.import_module(self.package).__file__).parent
        manifest_path = package_dir / "manifest.json"
        self.manifest = (
            json.loads(manifest_path.read_text()) if manifest_path.exists() else None
        )
        self.specializations: dict[str, ModuleType] = {}
        for spec, info in (self.manifest or {"specializations": {}})[
            "specializations"
        ].items():
            path = package_dir / info["file"]
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            if sha256 != info["sha256"]:
                raise ValueError(
                    f"{path} does not match its manifest sha256; regenerate it with "
                    f"{_GENERATE} instead of editing it."
                )
            module = importlib.import_module(f"{self.package}.generated.{spec}")
            self.specializations[spec] = module
        self._patterns = {
            spec: _compile_inputs(module.INPUTS)
            for spec, module in self.specializations.items()
        }
        self._guards = {
            spec: [
                (guard, _compile_expression(guard, _symbols(module.INPUTS)))
                for guard in module.GUARDS
            ]
            for spec, module in self.specializations.items()
        }
        # Most specific first, so a static specialization beats a dynamic one.
        self._search_order = sorted(
            self.specializations, key=lambda s: _num_symbols(self.specializations[s])
        )
        self._target_checked = False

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

    def _failed_guard(self, spec: str, primals: Sequence[torch.Tensor]) -> str | None:
        """Why ``spec`` doesn't run ``primals``: "layout", a guard it fails,
        or None if it runs them."""
        symbols = _match(self._patterns[spec], primals)
        if symbols is None:
            return "layout"
        return next(
            (guard for guard, holds in self._guards[spec] if not holds(**symbols)),
            None,
        )

    def fitting(self, primals: Sequence[torch.Tensor]) -> list[str]:
        """Every specialization that runs ``primals``, most specific first."""
        return [s for s in self._search_order if self._failed_guard(s, primals) is None]

    def specialization(self, primals: Sequence[torch.Tensor]) -> str:
        """Name of the specialization that runs ``primals``; raises if none fits."""
        if not self.specializations:
            raise ValueError(
                f"{self.package} has no generated specializations; run {_GENERATE}."
            )
        failed = []
        for spec in self._search_order:
            guard = self._failed_guard(spec, primals)
            if guard is None:
                return spec
            if guard != "layout":
                failed.append(f"{spec} fits but needs {guard}")
        found = [(tuple(t.shape), tuple(t.stride()), t.dtype) for t in primals]
        raise ValueError(
            f"No frozen specialization fits inputs {found}"
            + (f" ({'; '.join(failed)})" if failed else "")
            + "; available: "
            + "; ".join(
                f"{s}: {self.specializations[s].INPUTS}" for s in self._search_order
            )
            + f". Add one to the kernel's recipe.py and run {_GENERATE}."
        )

    def __call__(self, *primals: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run the frozen function on its tensor inputs."""
        return _FrozenRegionFunction.apply(self, self.specialization(primals), *primals)

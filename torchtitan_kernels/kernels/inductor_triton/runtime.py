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
  another output, as custom ops require.
- ``backward(primals, forward_outputs, tangents) -> grads``: rebuilds what
  forward saved (views of the inputs included), runs the backward, and returns
  the distinct gradient tensors.

Sizes Inductor compiled as symbolic (a dynamic token count, a stride) are
recomputed inside these functions from their inputs, so one specialization
covers every value of them, as a hand-written kernel that takes them as
runtime arguments would. Metadata:

- ``SCALARS``: the non-tensor arguments (name -> value) compiled in; a call
  must pass the same values.
- ``INPUTS``: the ``(sizes, strides, dtype)`` pattern each input must match.
  An entry is an int, or a string naming a symbolic expression (``"s47"``,
  ``"4*s86"``).
- ``OUTPUTS``: for each function output, its index in ``forward``'s outputs.
- ``TANGENT_OUTPUTS``: the function outputs that take a gradient (the others,
  e.g. integer outputs, are non-differentiable). A forward-only module (from
  an inference graph) has no ``backward``.
- ``GRADS``: for each input, its gradient's index in ``backward``'s outputs, or
  ``None``.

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
    """A ``@triton.jit`` kernel launched with one fixed config.

    ``run(*args)`` takes the kernel's non-constexpr arguments, as Inductor's
    launcher does, and launches on the current stream. With fake tensors (a
    custom op's fake implementation, tracing) it launches nothing.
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
        if grid not in ("Grid1D", "Grid2D", "Grid2DWithYZOverflow"):
            raise ValueError(f"Unsupported Inductor grid type {grid!r}.")
        self.fn = fn
        self.grid = grid
        self.constexprs = constexprs
        # Match the options Inductor compiles with (triton_heuristics
        # _create_compile_options): no debug asserts, no overflow sanitizer.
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
            for name in ("xnumel", "ynumel")
            if name in fn.arg_names
        }

    def _grid(self, args: Sequence[Any]) -> tuple[int, ...]:
        # As torch._inductor.runtime.triton_heuristics' grid types.
        x = triton.cdiv(args[self._numel_index["xnumel"]], self.constexprs["XBLOCK"])
        if self.grid == "Grid1D":
            return (x,)
        y = triton.cdiv(args[self._numel_index["ynumel"]], self.constexprs["YBLOCK"])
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
        self.fn[self._grid(args)](*args, **self.launch_kwargs)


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


def _compile_inputs(
    inputs: Sequence[tuple[tuple[Any, ...], tuple[Any, ...], torch.dtype]],
) -> list[tuple[list[_Entry], int, torch.dtype]]:
    """Compile an ``INPUTS`` pattern's expressions once, at load time.

    Matching then runs no ``eval``, so it traces under ``torch.compile``.
    """
    symbols = sorted(
        {e for sizes, strides, _ in inputs for e in (*sizes, *strides) if _is_symbol(e)}
    )
    compiled = []
    for sizes, strides, dtype in inputs:
        entries: list[_Entry] = []
        for entry in (*sizes, *strides):
            if isinstance(entry, int) or _is_symbol(entry):
                entries.append(entry)
                continue
            names = {
                node.id
                for node in ast.walk(ast.parse(entry, mode="eval"))
                if isinstance(node, ast.Name)
            }
            if not names <= set(symbols):
                raise ValueError(
                    f"INPUTS expression {entry!r} uses sizes no input binds: "
                    f"{sorted(names - set(symbols))}"
                )
            entries.append(
                eval(
                    f"lambda {', '.join(symbols)}: {entry}", {"__builtins__": {}}
                )  # noqa: S307
            )
        compiled.append((entries, len(sizes), dtype))
    return compiled


def _matches(
    pattern: list[tuple[list[_Entry], int, torch.dtype]],
    tensors: Sequence[torch.Tensor],
) -> bool:
    """Whether ``tensors`` fit a compiled ``INPUTS`` pattern, binding its symbols."""
    if len(pattern) != len(tensors):
        return False
    pairs = []
    for (entries, ndim, dtype), t in zip(pattern, tensors):
        if t.dtype != dtype or t.dim() != ndim:
            return False
        pairs += zip(entries, (*t.shape, *t.stride()))
    symbols: dict[str, int] = {}
    for want, got in pairs:
        if isinstance(want, str) and symbols.setdefault(want, got) != got:
            return False
    # Dynamo compiles a symbol on the assumption that it is not 0 or 1.
    if any(value < 2 for value in symbols.values()):
        return False
    return all(
        (want if isinstance(want, int) else want(**symbols)) == got
        for want, got in pairs
        if not isinstance(want, str)
    )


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
        result = tuple(outputs[i] for i in module.OUTPUTS)
        ctx.mark_non_differentiable(
            *(r for i, r in enumerate(result) if i not in module.TANGENT_OUTPUTS)
        )
        return result

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        module = ctx.region.specializations[ctx.specialization]
        saved = ctx.saved_tensors
        primals, outputs = saved[: ctx.num_primals], saved[ctx.num_primals :]
        tangents = [grad_outputs[i] for i in module.TANGENT_OUTPUTS]
        grads = ctx.region.backward_op(
            ctx.specialization, list(primals), list(outputs), tangents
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
    one with the fewest symbolic sizes runs.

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

    def specialization(
        self, primals: Sequence[torch.Tensor], scalars: dict[str, Any] | None = None
    ) -> str:
        """Name of the specialization that runs ``primals`` with ``scalars``
        (the non-tensor arguments it was compiled with); raises if none fits."""
        scalars = scalars or {}
        if not self.specializations:
            raise ValueError(
                f"{self.package} has no generated specializations; run {_GENERATE}."
            )
        for spec in self._search_order:
            if self.specializations[spec].SCALARS == scalars and _matches(
                self._patterns[spec], primals
            ):
                return spec
        found = [(tuple(t.shape), tuple(t.stride()), t.dtype) for t in primals]
        raise ValueError(
            f"No frozen specialization fits inputs {found} with {scalars}; available: "
            + "; ".join(
                f"{s}: {self.specializations[s].INPUTS} with "
                f"{self.specializations[s].SCALARS}"
                for s in self._search_order
            )
            + f". Add one to the kernel's recipe.py and run {_GENERATE}."
        )

    def __call__(
        self, *primals: torch.Tensor, **scalars: Any
    ) -> tuple[torch.Tensor, ...]:
        """Run the frozen function on its tensor inputs and scalar arguments."""
        spec = self.specialization(primals, scalars)
        module = self.specializations[spec]
        if not hasattr(module, "backward"):
            if torch.is_grad_enabled() and any(p.requires_grad for p in primals):
                raise ValueError(
                    f"Specialization {spec!r} is forward-only (generated without "
                    "gradients), but an input requires grad."
                )
            outputs = self.forward_op(spec, list(primals))
            return tuple(outputs[i] for i in module.OUTPUTS)
        return _FrozenRegionFunction.apply(self, spec, *primals)

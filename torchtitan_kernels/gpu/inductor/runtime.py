# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Runtime for kernels frozen from Inductor's output of a torchtitan region.

``dump_local_compile.py`` compiles a torchtitan ``local_compile`` region
with Inductor at one input specialization and writes the result to a kernel's
``generated/`` folder: Inductor's forward and backward wrapper code and its
Triton kernels, each kernel pinned to the launch config Inductor chose. Nothing
here runs Dynamo, AOTAutograd, or Inductor; the only compiler at run time is
Triton, building the frozen kernel source.

This module provides:

- what the generated modules call, under Inductor's names
  (``empty_strided_cuda``, ``reinterpret_tensor``, ...), using public torch and
  Triton APIs only;
- ``frozen_kernel``, which pins a ``@triton.jit`` kernel to one launch config;
- ``FrozenRegion``, which runs a kernel's generated modules as a forward and a
  backward custom op under one ``autograd.Function``.

A generated module is the region at one specialization. Its metadata replays
the forward/backward split AOTAutograd chose: ``FORWARD_RETURNS`` describes
Inductor's forward outputs (the region's ``NUM_OUTPUTS`` outputs, then the
tensors saved for backward), and ``BACKWARD_RETURNS`` the gradient of each
input. Each entry is ``None``, or ``(kind, index, view)``: ``kind`` is
``"arg"`` (the function's ``index``-th argument) or ``"buffer"`` (its
``index``-th returned buffer), and ``view`` is ``None`` or the
``(size, stride, offset)`` view of it. Custom ops can't return aliases of their
inputs or of each other, so each op returns every distinct buffer view once,
and the backward op rebuilds the saved views of the forward's inputs itself.
"""

import hashlib
import importlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import triton

# One namespace per backend, so two backends can each have a "swiglu" op.
_OP_NAMESPACE = "torchtitan_kernels_gpu_inductor"

_Layout = tuple[tuple[int, ...], tuple[int, ...]]
_Entry = tuple[str, int, tuple[tuple[int, ...], tuple[int, ...], int] | None] | None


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
    launcher does, and launches on the current stream.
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
        if grid not in ("Grid1D", "Grid2D"):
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
        x = triton.cdiv(args[self._numel_index["xnumel"]], self.constexprs["XBLOCK"])
        if self.grid == "Grid1D":
            return (x,)
        y = triton.cdiv(args[self._numel_index["ynumel"]], self.constexprs["YBLOCK"])
        return (x, y)

    def run(self, *args: Any) -> None:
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


def specialization_key(
    tensors: Sequence[torch.Tensor],
) -> tuple[tuple[tuple[int, ...], tuple[int, ...], torch.dtype], ...]:
    return tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in tensors)


def _view(base: torch.Tensor, view: Any) -> torch.Tensor:
    return base if view is None else reinterpret_tensor(base, *view)


def _as_layout(tensor: torch.Tensor, layout: _Layout | None) -> torch.Tensor:
    """Copy a tangent into the layout the backward was compiled for."""
    if layout is None or (
        tuple(tensor.shape) == layout[0] and tuple(tensor.stride()) == layout[1]
    ):
        return tensor
    return torch.empty_strided(
        layout[0], layout[1], dtype=tensor.dtype, device=tensor.device
    ).copy_(tensor)


@dataclass(frozen=True)
class _Returns:
    """How a custom op returns one generated function's buffer entries.

    The op returns each distinct ``(buffer, view)`` once, already viewed, so
    nothing outside it needs the views (which need ``storage_offset``, an op
    torch.compile can't trace). ``index[i]`` is the op output for entry ``i``,
    or ``None`` for an ``"arg"`` or ``None`` entry.
    """

    outputs: tuple[tuple[int, Any], ...]
    index: tuple[int | None, ...]
    layouts: tuple[tuple[tuple[int, ...], tuple[int, ...], torch.dtype], ...]

    @staticmethod
    def of(entries: Sequence[_Entry], buffers: Sequence[Any]) -> "_Returns":
        outputs: list[tuple[int, Any]] = []
        index: list[int | None] = []
        for entry in entries:
            if entry is None or entry[0] == "arg":
                index.append(None)
                continue
            key = (entry[1], entry[2])
            if key not in outputs:
                outputs.append(key)
            index.append(outputs.index(key))
        layouts = []
        for buffer, view in outputs:
            size, stride, dtype = buffers[buffer]
            layouts.append(
                (size, stride, dtype) if view is None else (view[0], view[1], dtype)
            )
        return _Returns(tuple(outputs), tuple(index), tuple(layouts))

    def select(self, buffers: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        return [_view(buffers[b], view) for b, view in self.outputs]

    def fake(self, device: torch.device) -> list[torch.Tensor]:
        return [
            torch.empty_strided(size, stride, dtype=dtype, device=device)
            for size, stride, dtype in self.layouts
        ]


class _Specialization:
    """A generated module plus how the region's custom ops return its outputs."""

    def __init__(self, module: ModuleType) -> None:
        self.module = module
        self.num_outputs = module.NUM_OUTPUTS
        self.forward_returns = _Returns.of(
            module.FORWARD_RETURNS, module.FORWARD_BUFFERS
        )
        self.backward_returns = _Returns.of(
            module.BACKWARD_RETURNS, module.BACKWARD_BUFFERS
        )
        if any(e is not None and e[0] == "arg" for e in module.BACKWARD_RETURNS) or any(
            e[0] == "arg" for e in module.FORWARD_RETURNS[: self.num_outputs]
        ):
            # TODO: support outputs and gradients that alias inputs.
            raise ValueError(f"{module.__name__}: outputs that alias inputs")

    def saved(
        self, primals: Sequence[torch.Tensor], forward_outputs: Sequence[torch.Tensor]
    ) -> list[torch.Tensor]:
        """What forward saved for backward, in the generated backward's order."""
        saved = []
        entries = self.module.FORWARD_RETURNS
        for i in range(self.num_outputs, len(entries)):
            kind, index, view = entries[i]
            if kind == "arg":
                saved.append(_view(primals[index], view))
            else:
                saved.append(forward_outputs[self.forward_returns.index[i]])
        return saved


class _FrozenRegionFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any, region: "FrozenRegion", specialization: str, *primals: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        spec = region.specializations[specialization]
        outputs = region.forward_op(specialization, list(primals))
        ctx.region = region
        ctx.specialization = specialization
        ctx.num_primals = len(primals)
        ctx.save_for_backward(*primals, *outputs)
        return tuple(outputs[i] for i in spec.forward_returns.index[: spec.num_outputs])

    @staticmethod
    def backward(ctx: Any, *tangents: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        spec = ctx.region.specializations[ctx.specialization]
        saved = ctx.saved_tensors
        primals, outputs = saved[: ctx.num_primals], saved[ctx.num_primals :]
        grads = ctx.region.backward_op(
            ctx.specialization, list(primals), list(outputs), list(tangents)
        )
        return (
            None,
            None,
            *(None if i is None else grads[i] for i in spec.backward_returns.index),
        )


class FrozenRegion:
    """A torchtitan region's frozen forward and backward, as custom ops.

    Loads every specialization listed in the kernel's ``manifest.json``,
    checking each generated file against its recorded sha256, and registers
    ``torchtitan_kernels_gpu_inductor::{name}_forward`` and ``..._backward``. Calling
    the region with tensors of a specialization it lacks raises ``ValueError``,
    as does running it on a GPU or Triton version other than the manifest's
    target: its bitwise contract was verified only there.

    Args:
        name: Op name prefix, unique in ``torchtitan_kernels_gpu_inductor``.
        package: Import path of the kernel package that holds ``manifest.json``
            and ``generated/``.
    """

    def __init__(self, name: str, package: str) -> None:
        package_dir = Path(importlib.import_module(package).__file__).parent
        self.manifest = json.loads((package_dir / "manifest.json").read_text())
        self.specializations: dict[str, _Specialization] = {}
        self._by_key: dict[Any, str] = {}
        for spec, info in self.manifest["specializations"].items():
            path = package_dir / info["file"]
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            if sha256 != info["sha256"]:
                raise ValueError(
                    f"{path} does not match its manifest sha256; regenerate it with "
                    "dump_local_compile instead of editing it."
                )
            module = importlib.import_module(f"{package}.generated.{spec}")
            self.specializations[spec] = _Specialization(module)
            self._by_key[tuple(module.INPUTS)] = spec
        self._target_checked = False

        def forward(
            specialization: str, primals: list[torch.Tensor]
        ) -> list[torch.Tensor]:
            self._check_target()
            spec = self.specializations[specialization]
            return spec.forward_returns.select(spec.module.forward(list(primals)))

        def forward_fake(
            specialization: str, primals: list[torch.Tensor]
        ) -> list[torch.Tensor]:
            spec = self.specializations[specialization]
            return spec.forward_returns.fake(primals[0].device)

        def backward(
            specialization: str,
            primals: list[torch.Tensor],
            forward_outputs: list[torch.Tensor],
            tangents: list[torch.Tensor],
        ) -> list[torch.Tensor]:
            self._check_target()
            spec = self.specializations[specialization]
            args = spec.saved(primals, forward_outputs) + [
                _as_layout(t, layout)
                for t, layout in zip(tangents, spec.module.TANGENTS, strict=True)
            ]
            return spec.backward_returns.select(spec.module.backward(args))

        def backward_fake(
            specialization: str,
            primals: list[torch.Tensor],
            forward_outputs: list[torch.Tensor],
            tangents: list[torch.Tensor],
        ) -> list[torch.Tensor]:
            spec = self.specializations[specialization]
            return spec.backward_returns.fake(primals[0].device)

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
                    f"{key}={value}. Regenerate it with dump_local_compile "
                    "on this target."
                )
        self._target_checked = True

    def specialization(self, primals: Sequence[torch.Tensor]) -> str:
        """Name of the specialization for ``primals``; raises if there is none."""
        key = specialization_key(primals)
        spec = self._by_key.get(key)
        if spec is None:
            raise ValueError(
                f"No frozen specialization for inputs {key}; available: "
                f"{sorted(self._by_key.values())}. Add one to the kernel's dump.py "
                "and run dump_local_compile."
            )
        return spec

    def __call__(self, *primals: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run the region on its tensor inputs, in Inductor's forward order."""
        return _FrozenRegionFunction.apply(self, self.specialization(primals), *primals)

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Calls of a bound kernel that ran native's code instead of the kernel.

An override runs its op on one backend (``e2e_bound``), but a kernel backend
can still run native's code, bit for bit the same, so the bitwise check can't
tell:

- forward: the dispatcher (``interfaces/<op>.py``) runs ``native_<op>`` for
  inputs its kernels don't take (``covers``: a layout, dtype or size they
  don't handle);
- backward: some triton backends run native's backward ops, not their
  kernels, for a non-contiguous tangent (``EAGER_BACKWARD_OPS``).

``install(kernels)`` hooks both for the bound ops. A dispatcher reads
``native_<op>`` from its module's globals at call time, so the hook replaces
that global with a wrapper that records a call when its caller is the
dispatcher itself running the bound backend (not native's own callers, nor
another module's copy of the name). A backward is counted when the package's
backward ran without calling its kernels module's ``backward``. Each record
keeps the call's input signature (shapes, strides, dtypes, scalars),
deduplicated, which names the layout or specialization the kernel lacks.
With ``strict``, the first one raises ``KernelFallbackError`` instead.

The kernel path pays nothing: the wrappers run only when native's code does
(a backward hook adds a Python call per backward of its op).
"""

import collections
import functools
import importlib
import inspect
import sys
import threading
from collections.abc import Callable
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor

_INTERFACES = "torchtitan_kernels.interfaces"
_TRITON = "torchtitan_kernels.kernels.triton"

#: Triton backends whose backward runs native's ops, op for op, for some
#: tangents (non-contiguous: native's products take their layout); on the
#: kernel path their backward calls their kernels module's ``backward``.
EAGER_BACKWARD_OPS = (
    "deepseek_v4_hc_post",
    "deepseek_v4_hc_split_sinkhorn",
    "deepseek_v4_q_rms_rescale",
    "shared_expert_gate",
)

_DTYPES = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.float64: "fp64",
}


class KernelFallbackError(RuntimeError):
    """A bound kernel ran native's code, in strict mode (``E2E_STRICT_KERNELS``)."""


def bound_op(path: str) -> tuple[str, str]:
    """``e2e_bound.<op>__<backend>`` -> ``(op, backend)``."""
    op, _, backend = path.rpartition(".")[2].rpartition("__")
    return op, backend


def describe(value: Any) -> str:
    """One argument, as a signature shows it: a tensor's dtype, shape,
    strides and storage offset (``bf16[4096, 8, 128] stride (1024, 128, 1)``),
    a scalar's value, another object's type."""
    if isinstance(value, torch.Tensor):
        dtype = _DTYPES.get(value.dtype, str(value.dtype).removeprefix("torch."))
        text = f"{dtype}{list(value.shape)} stride {tuple(value.stride())}"
        if value.storage_offset():
            text += f" offset {value.storage_offset()}"
        if value.device.type != "cuda":
            text += f" on {value.device.type}"
        if type(value) not in (torch.Tensor, FakeTensor):  # DTensor, ...
            text = f"{type(value).__name__} {text}"
        return text
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, (list, tuple)):
        text = ", ".join(describe(v) for v in value)
        text = f"[{text}]" if isinstance(value, list) else f"({text})"
        return text if len(text) <= 300 else text[:297] + "..."
    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    return type(value).__name__


def _key(value: Any) -> Any:
    """What ``describe`` shows of ``value``, hashable and cheap to build."""
    if isinstance(value, torch.Tensor):
        return (
            type(value),
            value.dtype,
            value.device.type,
            tuple(value.shape),
            value.stride(),
            value.storage_offset(),
        )
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_key(v) for v in value))
    if value is None or isinstance(value, (bool, int, float, str, torch.dtype)):
        return (type(value), value)
    return type(value)


class Fallbacks:
    """Every call of a bound kernel that ran native's code: per override, the
    calls whose forward (``native``) or backward (``backward``) did, and each
    distinct input signature with its calls and the first step it ran in.

    ``step`` is the step running (the trainer sets it), for the records.
    """

    def __init__(self, strict: bool = False) -> None:
        self.strict = strict
        self.native: collections.Counter = collections.Counter()
        self.backward: collections.Counter = collections.Counter()
        self.step: int | None = None
        # name -> backend; the names whose backward is hooked too; name -> why
        # it isn't hooked
        self.hooked: dict[str, str] = {}
        self.backward_hooked: list[str] = []
        self.unhooked: dict[str, str] = {}
        self._signatures: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self._undo: list[Callable[[], None]] = []

    def record(
        self,
        name: str,
        kind: str,
        args: dict[str, Any],
        what: str,
    ) -> None:
        """One call of override ``name`` that ran native's code: ``kind``
        ``"native"`` (the forward) or ``"backward"``, with its arguments by
        name; ``what`` says what ran, for strict mode's error."""
        key = (kind, *((k, _key(v)) for k, v in args.items()))
        with self._lock:
            (self.native if kind == "native" else self.backward)[name] += 1
            entries = self._signatures.setdefault(name, {})
            entry = entries.get(key)
            if entry is None:
                entry = entries[key] = {
                    "kind": kind,
                    "calls": 0,
                    "first_step": self.step,
                    "args": {k: describe(v) for k, v in args.items()},
                }
            entry["calls"] += 1
        if self.strict:
            raise KernelFallbackError(
                f"{name}: {what} for "
                + ", ".join(f"{k}={v}" for k, v in entry["args"].items())
            )

    def signatures(self) -> dict[str, list[dict[str, Any]]]:
        """Per override, its distinct signatures, the most called first."""
        with self._lock:
            return {
                name: sorted(
                    (dict(e) for e in entries.values()), key=lambda e: -e["calls"]
                )
                for name, entries in sorted(self._signatures.items())
            }

    def uninstall(self) -> None:
        """Undo every hook ``install`` made."""
        while self._undo:
            self._undo.pop()()


def hook_native(
    op: str, backend: str, on_fallback: Callable[[dict[str, Any]], None]
) -> Callable[[], None]:
    """Make ``interfaces.<op>.native_<op>`` call ``on_fallback(args)`` (its
    arguments by name) first whenever the op's dispatcher calls it to run
    ``backend``'s call. Returns the function that undoes it.

    Raises:
        AttributeError: The interface has no ``<op>`` or ``native_<op>``.
    """
    module = importlib.import_module(f"{_INTERFACES}.{op}")
    attr = f"native_{op}"
    native = getattr(module, attr)
    dispatcher = getattr(module, op).__code__
    signature = inspect.signature(native)

    @functools.wraps(native)
    def native_or_fallback(*args: Any, **kwargs: Any) -> Any:
        caller = sys._getframe(1)
        if caller.f_code is dispatcher and caller.f_locals.get("backend") == backend:
            try:
                named = dict(signature.bind(*args, **kwargs).arguments)
            except TypeError:  # native would raise it too
                named = {f"arg{i}": a for i, a in enumerate(args)} | kwargs
            on_fallback(named)
        return native(*args, **kwargs)

    setattr(module, attr, native_or_fallback)
    return lambda: setattr(module, attr, native)


def hook_backward(
    op: str, on_fallback: Callable[[dict[str, Any]], None]
) -> Callable[[], None]:
    """Make the triton backend of ``op`` (one of ``EAGER_BACKWARD_OPS``) call
    ``on_fallback(tangents)`` after a backward that ran native's ops rather
    than its kernels. Returns the function that undoes it.

    Covers the plain eager backward (``TritonOp._backward_impl``), which
    plain CUDA tensors take; a backward through the custom op (tensor
    subclasses, dispatch modes) isn't counted.
    """
    package = importlib.import_module(f"{_TRITON}.{op}")
    triton_op, kernels = package._OP, package.kernels
    impl, launch = triton_op._backward_impl, kernels.backward
    state = threading.local()  # autograd runs backwards on its own threads

    @functools.wraps(launch)
    def launching(*args: Any, **kwargs: Any) -> Any:
        state.launched = True
        return launch(*args, **kwargs)

    @functools.wraps(impl)
    def backward(
        primals: list[torch.Tensor],
        results: list[torch.Tensor],
        tangents: list[torch.Tensor],
        **scalars: Any,
    ) -> list[torch.Tensor]:
        state.launched = False
        grads = impl(primals, results, tangents, **scalars)
        if not state.launched:
            on_fallback({f"tangent_{i}": t for i, t in enumerate(tangents)})
        return grads

    kernels.backward = launching
    triton_op._backward_impl = backward

    def undo() -> None:
        kernels.backward = launch
        triton_op._backward_impl = impl

    return undo


def install(kernels: dict[str, str], *, strict: bool = False) -> Fallbacks:
    """Hook every override in ``kernels`` (name -> ``e2e_bound.<op>__<backend>``)
    and return the record their calls go to. An override that can't be hooked
    is listed in ``unhooked`` with the reason."""
    fallbacks = Fallbacks(strict)
    for name, path in sorted(kernels.items()):
        op, backend = bound_op(path)

        def forward(args: dict[str, Any], name=name, op=op, backend=backend) -> None:
            what = f"the {backend} backend of {op} ran native_{op}"
            fallbacks.record(name, "native", args, what)

        try:
            fallbacks._undo.append(hook_native(op, backend, forward))
        except (ImportError, AttributeError) as e:
            fallbacks.unhooked[name] = f"{type(e).__name__}: {e}"
            continue
        fallbacks.hooked[name] = backend
        if backend == "triton" and op in EAGER_BACKWARD_OPS:

            def backward(args: dict[str, Any], name=name, op=op) -> None:
                what = f"the triton backward of {op} ran native's backward ops"
                fallbacks.record(name, "backward", args, what)

            fallbacks._undo.append(hook_backward(op, backward))
            fallbacks.backward_hooked.append(name)
    return fallbacks

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-op shadow check: each call of a bound kernel also runs its op's ``native``
backend on the same inputs, and the two are compared bit for bit, forward
outputs and input gradients.

The whole-model bitwise check (collect.py) needs native eager to reproduce
itself, in default mode or in deterministic mode; a case whose model code has
a nondeterministic backward with no deterministic variant gets no verdict
there. The shadow check doesn't depend on the rest of the model: both
backends of a call see the same inputs and, in backward, the same output
gradients, whatever the ops upstream computed.

``install(kernels)`` replaces each ``e2e_bound.<op>__<backend>`` of
``kernels`` (the attribute torchtitan's ``override.kernels`` resolves) with a
shadowed kernel; ``uninstall`` puts the bound kernel back. Per call:

- forward: native, then the bound backend, each on detached aliases of the
  inputs (no copy) under the caller's grad mode; their outputs are compared
  and the bound backend's go on. With grad enabled and an input that
  requires grad, the call is an autograd function that saves its inputs
  only (activation remat recomputes them as it would the kernel's own).
- backward: native, then the bound backend, rerun their forward on the
  saved inputs and backpropagate the same output gradients; the input
  gradients are compared and the bound backend's go on.

The bound kernel's forward runs twice per call, and the gradients of an
input used twice inside one op are summed before they reach its producer.
The run's losses can drift from the "all" run's after the first step; the
comparisons, made on whatever inputs the run computed, are the result.

A call that matches bit for bit doesn't make the model match: an op's
output in another layout (strides; noted per signature), or gradients that
native's ops send its producer one by one, added there in another order
than the kernel's one sum, can still change downstream bits.

A comparison views both tensors as integers of their width (NaN payloads and
-0 vs +0 differ). Its results stay on the device, one row of ``counts`` and
``max_diff`` per distinct call signature (the override and each argument's
dtype, shape and strides, or value, as ``e2e_fallbacks.describe`` shows it):
accelerator (CUDA) graphs capture the updates, so every replay counts too.
The trainer reads them once per step, after the step.
"""

import importlib
import inspect
import math
import threading
from collections.abc import Callable
from typing import Any

import e2e_adapters
import e2e_bound
import torch
from e2e_fallbacks import bound_op, describe
from torch.utils import _pytree as pytree

#: Rows of the device counters: distinct (override, signature) pairs.
MAX_SIGNATURES = 4096
# Columns of ``Shadow.counts``: forward comparisons, those that differed,
# backward comparisons, those that differed, and the masks of the outputs
# (forward) and tensor inputs (backward) that differed.
_CALLS, _FWD, _BWD_CALLS, _BWD, _FWD_OUTPUTS, _BWD_INPUTS = range(6)
#: Mask bits: leaf i sets bit min(i, 62); bit 63 is the sign bit.
_LAST_BIT = 62
#: Integer views of a tensor's raw bits, by element size (bytes).
_BITS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
#: Floating dtypes with arithmetic (float8 has none).
_ARITHMETIC = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


def _layout(t: torch.Tensor) -> list[int]:
    """The strides of the dims longer than 1 (the others' don't matter)."""
    return [s for s, n in zip(t.stride(), t.shape) if n > 1]


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.is_complex():
        t = torch.view_as_real(t)
    return t.view(_BITS[t.element_size()])


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor, neq: torch.Tensor) -> torch.Tensor:
    """The largest ``|a - b|`` where their bits differ (0 where none do, inf
    where the difference isn't finite), as a float64 scalar on the device."""
    if a.dtype == torch.bool:
        return neq.any().double()
    if a.dtype in _ARITHMETIC or a.is_complex():
        d = (a - b).abs()
    elif a.is_floating_point():
        d = (a.float() - b.float()).abs()
    else:
        d = (a.long() - b.long()).abs()
    return d.masked_fill_(~neq, 0).amax().double().nan_to_num_(nan=math.inf)


def _pack(t: torch.Tensor) -> torch.Tensor:
    return t.detach()  # no grad_fn: saving an output can't make a cycle


def _unpack(t: torch.Tensor) -> torch.Tensor:
    return t


def _own_saved_tensors() -> Any:
    """The shadow's inner graphs save their tensors plainly, out of sight of
    the caller's saved-tensor hooks (activation remat's): they live within
    one forward or one backward of the shadow."""
    return torch.autograd.graph.saved_tensors_hooks(_pack, _unpack)


def _aliases(tensors: tuple[torch.Tensor, ...], need=None) -> list[torch.Tensor]:
    """Detached aliases of ``tensors``, each requiring grad as the original
    does (or as ``need`` says)."""
    need = need or [t.requires_grad for t in tensors]
    return [t.detach().requires_grad_(n) for t, n in zip(tensors, need)]


def _tensors(out: Any) -> list[torch.Tensor]:
    return [v for v in pytree.tree_leaves(out) if isinstance(v, torch.Tensor)]


def _leaf_names(fn: Callable[..., Any], args: tuple, kwargs: dict) -> list[str]:
    """Each leaf of ``pytree.tree_flatten((args, kwargs))`` by its argument's
    name in ``fn``'s signature (``x``, ``xs[1]``)."""
    try:
        positional = [
            p.name
            for p in inspect.signature(fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        positional = []
    names = []
    for path, _ in pytree.tree_flatten_with_path((args, kwargs))[0]:
        top, key, *rest = path
        if top.idx == 0:
            i = key.idx
            name = positional[i] if i < len(positional) else f"arg{i}"
        else:
            name = str(key.key)
        names.append(name + pytree.keystr(tuple(rest)))
    return names


class _Call:
    """One shadowed call: its signature's row, the two backends, and the
    arguments with the tensors left out (the autograd function takes those)."""

    __slots__ = (
        "shadow",
        "row",
        "bound",
        "native",
        "leaves",
        "spec",
        "where",
        "out_leaves",
        "out_spec",
        "out_where",
    )

    def run(self, fn: Callable[..., Any], tensors: list[torch.Tensor]) -> Any:
        leaves = list(self.leaves)
        for i, t in zip(self.where, tensors):
            leaves[i] = t
        args, kwargs = pytree.tree_unflatten(leaves, self.spec)
        return fn(*args, **kwargs)

    def input_grads(
        self,
        fn: Callable[..., Any],
        tensors: tuple[torch.Tensor, ...],
        need: list[bool],
        grads: tuple[torch.Tensor | None, ...],
    ) -> list[torch.Tensor | None]:
        """``fn``'s forward on ``tensors`` again, then its backward from ``grads``:
        the gradient of each tensor input in ``need`` (None: unused)."""
        xs = _aliases(tensors, need)
        ys = _tensors(self.run(fn, xs))
        pairs = [(y, g) for y, g in zip(ys, grads) if g is not None and y.requires_grad]
        wanted = [x for x, n in zip(xs, need) if n]
        if not pairs or not wanted:
            return [None] * len(xs)
        got = iter(
            torch.autograd.grad(
                [y for y, _ in pairs],
                wanted,
                [g for _, g in pairs],
                allow_unused=True,
            )
        )
        return [next(got) if n else None for n in need]


class _Shadow(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, call: _Call, *tensors: torch.Tensor) -> Any:
        with torch.enable_grad(), _own_saved_tensors():
            out_n = call.run(call.native, _aliases(tensors))
            out_k = call.run(call.bound, _aliases(tensors))
        leaves = call.shadow.compare_outputs(call.row, out_k, out_n)
        call.out_spec = pytree.tree_structure(out_k)
        call.out_where = [
            i for i, v in enumerate(leaves) if isinstance(v, torch.Tensor)
        ]
        call.out_leaves = [None if isinstance(v, torch.Tensor) else v for v in leaves]
        # The inputs are saved below: don't hold them a second time.
        call.leaves = [None if isinstance(v, torch.Tensor) else v for v in call.leaves]
        ctx.call = call
        ctx.save_for_backward(*tensors)
        ctx.set_materialize_grads(False)
        outs = [leaves[i] for i in call.out_where]
        detached = tuple(o.detach() for o in outs)
        ctx.mark_non_differentiable(
            *(d for d, o in zip(detached, outs) if not o.requires_grad)
        )
        return detached

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor | None) -> Any:
        call = ctx.call
        tensors = ctx.saved_tensors
        need = list(ctx.needs_input_grad[1:])
        with torch.enable_grad(), _own_saved_tensors():
            g_n = call.input_grads(call.native, tensors, need, grads)
            g_k = call.input_grads(call.bound, tensors, need, grads)
        call.shadow.compare(call.row, True, g_k, g_n)
        return (None, *g_k)


class Shadow:
    """The shadowed overrides and their comparisons, per call signature.

    ``counts`` (int64) and ``max_diff`` (float64, forward and backward) hold
    one row per signature, on the device; ``step`` is the step running (the
    trainer sets it), for the records.
    """

    def __init__(self, device: torch.device | str) -> None:
        self.counts = torch.zeros((MAX_SIGNATURES, 6), dtype=torch.int64, device=device)
        self.max_diff = torch.zeros(
            (MAX_SIGNATURES, 2), dtype=torch.float64, device=device
        )
        self.step: int | None = None
        # name -> the backend compared with native; name -> why it isn't
        self.compared: dict[str, str] = {}
        self.unshadowed: dict[str, str] = {}
        self._rows: dict[tuple[Any, ...], int] = {}
        self._signatures: list[dict[str, Any]] = []
        self._read_counts: list[list[int]] = []
        self._read_diffs: list[list[float]] = []
        self._lock = threading.Lock()
        self._undo: list[Callable[[], None]] = []

    def _row(
        self,
        name: str,
        fn: Callable[..., Any],
        args: tuple,
        kwargs: dict,
        leaves: list[Any],
        where: list[int],
    ) -> int:
        """The counters' row of this call's signature, new on its first call."""
        key = (name, *(describe(v) for v in leaves))
        row = self._rows.get(key)
        if row is not None:
            return row
        with self._lock:
            row = self._rows.get(key)
            if row is None:
                row = len(self._signatures)
                if row == MAX_SIGNATURES:
                    raise RuntimeError(
                        f"e2e_shadow: more than {MAX_SIGNATURES} call signatures"
                    )
                names = _leaf_names(fn, args, kwargs)
                self._signatures.append(
                    {
                        "name": name,
                        "args": dict(zip(names, key[1:])),
                        "tensor_args": [names[i] for i in where],
                        "first_step": self.step,
                        "first_mismatch_step": None,
                    }
                )
                self._rows[key] = row
        return row

    def compare_outputs(self, row: int, out_k: Any, out_n: Any) -> list[Any]:
        """Compare the two backends' outputs (forward); returns the bound
        backend's leaves."""
        leaves_k, spec_k = pytree.tree_flatten(out_k)
        leaves_n, spec_n = pytree.tree_flatten(out_n)
        self.compare(row, False, leaves_k, leaves_n, same_structure=spec_k == spec_n)
        return leaves_k

    def compare(
        self,
        row: int,
        backward: bool,
        leaves_k: list[Any],
        leaves_n: list[Any],
        *,
        same_structure: bool = True,
    ) -> None:
        """Count one comparison in ``row``, leaf by leaf: tensors bit for bit
        (a None gradient as zeros), other leaves by equality. A leaf whose
        type, shape or dtype differs, or outputs of another structure, count
        as a difference (max diff inf). Tensors with the same values but other
        strides are noted in the signature. Launches device work only: no
        sync."""
        calls, differed, mask = (
            (_BWD_CALLS, _BWD, _BWD_INPUTS)
            if backward
            else (_CALLS, _FWD, _FWD_OUTPUTS)
        )
        counts = self.counts
        counts[row, calls].add_(1)
        host_mask = (
            0 if same_structure and len(leaves_k) == len(leaves_n) else 1 << _LAST_BIT
        )
        anys, diffs, layout = [], [], []
        for i, (a, b) in enumerate(zip(leaves_k, leaves_n)):
            bit = 1 << min(i, _LAST_BIT)
            if backward and (a is None) != (b is None):
                a = torch.zeros_like(b) if a is None else a
                b = torch.zeros_like(a) if b is None else b
            if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
                if type(a) is not type(b) or a != b:
                    host_mask |= bit
                continue
            a, b = _local(a), _local(b)
            if a.shape != b.shape or a.dtype != b.dtype:
                host_mask |= bit
                continue
            if not a.numel():
                continue
            if _layout(a) != _layout(b):
                layout.append(i)
            neq = _bits(a) != _bits(b)
            any_ = neq.any()
            counts[row, mask].bitwise_or_(any_ * bit)
            anys.append(any_)
            diffs.append(_max_abs_diff(a, b, neq))
        cell = self.max_diff[row, int(backward)]
        if host_mask:
            counts[row, differed].add_(1)
            counts[row, mask].bitwise_or_(host_mask)
            cell.fill_(math.inf)
        elif anys:
            counts[row, differed].add_(torch.stack(anys).any())
        if diffs:
            cell.copy_(torch.maximum(cell, torch.stack(diffs).amax()))
        if layout:  # host-side: a signature's layouts don't change in replays
            with self._lock:
                key = "bwd_layout" if backward else "fwd_layout"
                self._signatures[row][key] = sorted(
                    {*self._signatures[row].get(key, ()), *layout}
                )

    def shadowed(
        self,
        name: str,
        bound: Callable[..., Any],
        native: Callable[..., Any],
        signature_of: Callable[..., Any],
    ) -> Callable[..., Any]:
        """``bound``, shadowed by ``native`` (module docstring)."""

        def kernel(*args: Any, **kwargs: Any) -> Any:
            leaves, spec = pytree.tree_flatten((args, kwargs))
            if any(
                isinstance(v, torch.nn.Module)
                and any(p.requires_grad for p in v.parameters())
                for v in leaves
            ):
                # Its parameters' gradients would bypass the autograd function.
                self.unshadowed[name] = "an argument is a module with parameters"
                return bound(*args, **kwargs)
            where = [i for i, v in enumerate(leaves) if isinstance(v, torch.Tensor)]
            tensors = [leaves[i] for i in where]
            row = self._row(name, signature_of, args, kwargs, leaves, where)
            if not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors)):
                out_n = native(*args, **kwargs)
                out_k = bound(*args, **kwargs)
                self.compare_outputs(row, out_k, out_n)
                return out_k
            call = _Call()
            call.shadow, call.row, call.bound, call.native = self, row, bound, native
            call.leaves, call.spec, call.where = leaves, spec, where
            outs = _Shadow.apply(call, *tensors)
            out_leaves = list(call.out_leaves)
            for i, o in zip(call.out_where, outs):
                out_leaves[i] = o
            return pytree.tree_unflatten(out_leaves, call.out_spec)

        kernel.__name__ = kernel.__qualname__ = bound.__name__
        return kernel

    def _read(self) -> tuple[list[dict], list[list], list[list]]:
        """Each signature with its counters, read now; after a failed step
        that left the device unusable, as the last ``read_step`` read them."""
        with self._lock:
            signatures = [dict(s) for s in self._signatures]
        n = len(signatures)
        try:
            return signatures, self.counts[:n].tolist(), self.max_diff[:n].tolist()
        except Exception:
            n = len(self._read_counts)
            return signatures[:n], self._read_counts, self._read_diffs

    def read_step(self) -> dict[str, dict[str, int]]:
        """Per override called since the last read: its forward and backward
        comparisons and how many differed. Reads the device counters (a
        sync): call it after the step."""
        signatures, counts, diffs = self._read()
        out: dict[str, dict[str, int]] = {}
        for row, (sig, now) in enumerate(zip(signatures, counts)):
            before = self._read_counts[row] if row < len(self._read_counts) else [0] * 4
            delta = [x - y for x, y in zip(now[:4], before[:4])]
            if not any(delta):
                continue
            entry = out.setdefault(
                sig["name"],
                {"calls": 0, "fwd_mismatches": 0, "bwd_calls": 0, "bwd_mismatches": 0},
            )
            for k, d in zip(entry, delta):
                entry[k] += d
            if (delta[_FWD] or delta[_BWD]) and sig["first_mismatch_step"] is None:
                with self._lock:
                    self._signatures[row]["first_mismatch_step"] = self.step
        self._read_counts, self._read_diffs = counts, diffs
        return dict(sorted(out.items()))

    def summary(self) -> dict[str, dict[str, Any]]:
        """Per shadowed override called: its comparisons and mismatches,
        forward and backward, the largest ``|kernel - native|`` where bits
        differed ("inf": not finite, or a type, shape or structure
        difference), the verdict (``bitwise`` or ``differs``), whether an
        output or gradient had other strides than native's, its first
        mismatching signature, and every signature."""
        signatures, counts, diffs = self._read()
        out: dict[str, dict[str, Any]] = {
            name: {
                "calls": 0,
                "fwd_mismatches": 0,
                "bwd_calls": 0,
                "bwd_mismatches": 0,
                "fwd_max_abs_diff": 0.0,
                "bwd_max_abs_diff": 0.0,
                "signatures": [],
            }
            for name in sorted({s["name"] for s in signatures})
        }
        for row, (sig, c, d) in enumerate(zip(signatures, counts, diffs)):
            entry = {
                "args": sig["args"],
                "first_step": sig["first_step"],
                "first_mismatch_step": sig["first_mismatch_step"],
                "calls": c[_CALLS],
                "fwd_mismatches": c[_FWD],
                "bwd_calls": c[_BWD_CALLS],
                "bwd_mismatches": c[_BWD],
                "fwd_max_abs_diff": _finite(d[0]),
                "bwd_max_abs_diff": _finite(d[1]),
                # flattened output indices; 62 also stands for later ones
                "fwd_mismatched_outputs": _bits_set(c[_FWD_OUTPUTS]),
                "bwd_mismatched_inputs": [
                    sig["tensor_args"][i] if i < len(sig["tensor_args"]) else i
                    for i in _bits_set(c[_BWD_INPUTS])
                ],
                # same bits, other strides: downstream ops may round otherwise
                "fwd_layout_differs": sig.get("fwd_layout", []),
                "bwd_layout_differs": [
                    sig["tensor_args"][i] for i in sig.get("bwd_layout", [])
                ],
                "_row": row,
            }
            total = out[sig["name"]]
            for k in ("calls", "fwd_mismatches", "bwd_calls", "bwd_mismatches"):
                total[k] += entry[k]
            for k in ("fwd_max_abs_diff", "bwd_max_abs_diff"):
                total[k] = _larger(total[k], entry[k])
            total["signatures"].append(entry)
        for total in out.values():
            sigs = total["signatures"]
            differs = [s for s in sigs if s["fwd_mismatches"] or s["bwd_mismatches"]]
            total["verdict"] = "differs" if differs else "bitwise"
            total["layout_differs"] = any(
                s["fwd_layout_differs"] or s["bwd_layout_differs"] for s in sigs
            )
            total["first_mismatch"] = min(
                differs,
                key=lambda s: (s["first_mismatch_step"] or 0, s["_row"]),
                default=None,
            )
            sigs.sort(key=lambda s: -s["calls"])
            for s in sigs:
                s.pop("_row", None)
        return out

    def uninstall(self) -> None:
        """Undo every replacement ``install`` made."""
        while self._undo:
            self._undo.pop()()


def _finite(x: float) -> float | str:
    return x if math.isfinite(x) else "inf"


def _larger(a: float | str, b: float | str) -> float | str:
    return "inf" if "inf" in (a, b) else max(a, b)


def _bits_set(mask: int) -> list[int]:
    return [i for i in range(_LAST_BIT + 1) if mask >> i & 1]


def install(kernels: dict[str, str], device: torch.device | str = "cuda") -> Shadow:
    """Shadow every override in ``kernels`` (name -> ``e2e_bound.<op>__<backend>``)
    with its op's native backend. An op whose interface has no native backend
    is left as is and listed in ``unshadowed``."""
    shadow = Shadow(device)
    for name, path in sorted(kernels.items()):
        op, backend = bound_op(path)
        interface = importlib.import_module(f"torchtitan_kernels.interfaces.{op}")
        if "native" not in {b.value for b in interface.Backend}:
            shadow.unshadowed[name] = f"{op} has no native backend"
            continue
        attr = path.rpartition(".")[2]
        bound = getattr(e2e_bound, attr)
        native = getattr(e2e_bound, f"{op}__native")
        signature_of = getattr(e2e_adapters, op, None) or getattr(interface, op)
        setattr(e2e_bound, attr, shadow.shadowed(name, bound, native, signature_of))
        shadow._undo.append(
            lambda attr=attr, bound=bound: setattr(e2e_bound, attr, bound)
        )
        shadow.compared[name] = backend
    return shadow

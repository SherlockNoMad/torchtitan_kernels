# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Runtime for hand-written Triton kernels: an op's forward and backward as
custom ops, with autograd.

An op's package (``kernels/triton/<op>/``) writes its ``@triton.jit`` kernels
and two functions that launch them, with annotated arguments (the custom ops'
schemas): the op's tensor inputs (``primals``), then its non-tensor arguments
by keyword (the ``scalars``, such as an epsilon):

- ``forward(primals, **scalars) -> results``: the op's outputs, then the other
  tensors its backward needs (an RMSNorm's per-row rstd).
- ``backward(primals, results, tangents, **scalars) -> grads``: the gradients,
  from the tangents of the op's outputs that take a gradient. ``primals`` and
  ``results`` are the ones the op saves for it (``saved_primals`` and
  ``saved_results``; by default, every one).

and a fake implementation of each, which only allocates the outputs (shapes,
dtypes and strides). ``TritonOp`` registers them as
``torchtitan_kernels_triton::{name}_forward`` and ``..._backward`` and calls
them from an autograd function, as the ``inductor_triton`` backend's
``FrozenRegion`` does (``kernels/custom_ops.py``).

The kernels' numerics are their own: they can be bitwise with the op's native
on the GPU, PyTorch and library versions they were written against (a native
that is itself a fused kernel), which their README names, and nothing checks
the target at run time.
"""

from collections.abc import Callable, Sequence
from typing import Any

import torch

from torchtitan_kernels.kernels.custom_ops import define_op, plain_eager

# One namespace per backend, so two backends can each implement an op.
_OP_NAMESPACE = "torchtitan_kernels_triton"

# A primal's gradient: an index into the backward's grads, a tangent or a
# slice of one, or None (TritonOp's ``grads``).
_Grad = int | tuple[str, int] | tuple[str, int, int, int] | None


class _TritonOpFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any, op: "TritonOp", scalars: dict[str, Any], *primals: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        results = op._forward(list(primals), scalars)
        ctx.op = op
        ctx.scalars = scalars
        # Only what the backward reads stays alive for it.
        saved_primals = (
            primals
            if op.saved_primals is None
            else [primals[i] for i in op.saved_primals]
        )
        saved_results = (
            results
            if op.saved_results is None
            else [results[i] for i in op.saved_results]
        )
        ctx.num_saved_primals = len(saved_primals)
        ctx.save_for_backward(*saved_primals, *saved_results)
        # The shape, dtype and device of each output that takes a gradient but
        # isn't saved, for its zero tangent (backward).
        ctx.unsaved_outputs = {
            i: (results[i].shape, results[i].dtype, results[i].device)
            for i in op._unsaved_tangent_outputs
        }
        # The length along ``dim`` of each primal whose gradient is a slice of
        # a tangent (backward), so the primal needn't be saved for it.
        ctx.slice_lengths = {
            i: primals[i].shape[g[2]]
            for i, g in enumerate(op.grads)
            if isinstance(g, tuple) and len(g) == 4
        }
        # Unused outputs' tangents arrive as None rather than as zeros autograd
        # fills (a memset per call); backward zero-fills only the tangents the
        # op's backward reads.
        ctx.set_materialize_grads(False)
        outputs = tuple(results[: op.num_outputs])
        ctx.mark_non_differentiable(
            *(o for i, o in enumerate(outputs) if i not in op.tangents)
        )
        return outputs

    @staticmethod
    def backward(ctx: Any, *tangents: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        op = ctx.op
        saved = ctx.saved_tensors
        primals = list(saved[: ctx.num_saved_primals])
        results = list(saved[ctx.num_saved_primals :])

        def zeros(i: int) -> torch.Tensor:
            if i in ctx.unsaved_outputs:
                shape, dtype, device = ctx.unsaved_outputs[i]
                return torch.zeros(shape, dtype=dtype, device=device)
            if op.saved_results is not None:
                i = op.saved_results.index(i)
            return torch.zeros_like(results[i])

        # The tangents of the outputs that take a gradient (``tangents``); one
        # whose output didn't reach the loss is None, and reads as zeros of the
        # output's shape.
        tangents = [
            zeros(i) if tangents[i] is None else tangents[i] for i in op.tangents
        ]
        backward = (
            op._backward_impl
            if plain_eager((*primals, *results, *tangents))
            else op.backward_op
        )
        grads = backward(primals, results, tangents, **ctx.scalars)

        def grad(i: int, g: _Grad) -> torch.Tensor | None:
            if g is None:
                return None
            if not isinstance(g, tuple):
                return grads[g]
            # ("tangent", i): the backward's tangent i, passed on as eager's is;
            # ("tangent", i, dim, start): the primal's slice of it, a view of
            # it as eager's cat backward gives.
            tangent = tangents[g[1]]
            if len(g) == 2:
                return tangent
            _, _, dim, start = g
            return tangent.narrow(dim, start, ctx.slice_lengths[i])

        return (None, None, *(grad(i, g) for i, g in enumerate(op.grads)))


class TritonOp:
    """An op's hand-written forward and backward (see the module docstring).

    Args:
        name: Op name prefix, unique in ``torchtitan_kernels_triton``.
        forward, forward_fake: ``(primals, **scalars) -> results``.
        backward, backward_fake: ``(primals, results, tangents, **scalars) ->
            grads``, one tangent per output in ``tangents``.
        num_outputs: How many leading ``results`` are the op's outputs.
        tangents: The outputs that take a gradient (default: every output),
            in order; the backward gets their tangents. The others don't
            require grad, as native's (counts, for example).
        grads: For each primal, the index of its gradient in ``grads``,
            ``("tangent", i)`` if its gradient is tangent ``i`` itself (``i``
            indexes the backward's tangents; ``x``'s in ``x + f(y)``, passed
            on without a copy, as eager autograd does, since a custom op
            can't return its input), ``("tangent", i, dim, start)`` if it is
            ``tangent_i.narrow(dim, start, primal.shape[dim])`` (``a``'s in
            ``cat((a, f(b)), dim)``, a view of the tangent, as eager's cat
            backward gives), or None if it takes none. Two primals can share
            one gradient tensor (``a`` and ``b`` in ``a + b``), as eager
            autograd passes them.
        saved_primals: The primals the backward reads (default: every
            primal), in order; the backward gets them as its ``primals``.
            The others aren't kept alive for it.
        saved_results: The results the backward reads (default: every
            result), in order; the backward gets them as its ``results``.
            An output that takes a gradient needn't be saved: the backward
            gets its tangent either way (zeros of the output's shape if the
            output didn't reach the loss).

    Raises:
        ValueError: ``tangents`` that aren't distinct output indices, a
            ``grads`` entry that is a tuple but not ``("tangent", i)`` or
            ``("tangent", i, dim, start)`` with ``i`` a tangent's index and
            ``dim``, ``start`` ints, ``saved_primals`` that aren't distinct
            primal indices (below ``len(grads)``), or ``saved_results`` that
            aren't distinct non-negative indices.
    """

    def __init__(
        self,
        name: str,
        *,
        forward: Callable,
        forward_fake: Callable,
        backward: Callable,
        backward_fake: Callable,
        num_outputs: int,
        grads: Sequence[_Grad],
        tangents: Sequence[int] | None = None,
        saved_primals: Sequence[int] | None = None,
        saved_results: Sequence[int] | None = None,
    ) -> None:
        # Checked before the custom ops are defined, so a bad op defines none.
        self.tangents = tuple(range(num_outputs) if tangents is None else tangents)
        if not set(self.tangents) <= set(range(num_outputs)) or len(
            set(self.tangents)
        ) != len(self.tangents):
            raise ValueError(
                f"{name}: tangents must be distinct output indices below "
                f"{num_outputs}, got {self.tangents}"
            )
        for g in grads:
            if isinstance(g, tuple) and not (
                len(g) in (2, 4)
                and g[0] == "tangent"
                and all(type(v) is int for v in g[1:])
                and 0 <= g[1] < len(self.tangents)
            ):
                raise ValueError(
                    f"{name}: grads entry {g!r} is not ('tangent', i) or "
                    f"('tangent', i, dim, start) with i a tangent's index (0 to "
                    f"{len(self.tangents) - 1}) and dim, start ints"
                )
        self.saved_primals = None if saved_primals is None else tuple(saved_primals)
        if self.saved_primals is not None and (
            not set(self.saved_primals) <= set(range(len(grads)))
            or len(set(self.saved_primals)) != len(self.saved_primals)
        ):
            raise ValueError(
                f"{name}: saved_primals must be distinct primal indices below "
                f"{len(grads)}, got {self.saved_primals}"
            )
        # The number of results is known only once the forward runs.
        self.saved_results = None if saved_results is None else tuple(saved_results)
        if self.saved_results is not None and (
            min(self.saved_results, default=0) < 0
            or len(set(self.saved_results)) != len(self.saved_results)
        ):
            raise ValueError(
                f"{name}: saved_results must be distinct non-negative result "
                f"indices, got {self.saved_results}"
            )
        # The outputs that take a gradient but aren't saved.
        self._unsaved_tangent_outputs = (
            ()
            if self.saved_results is None
            else tuple(i for i in self.tangents if i not in self.saved_results)
        )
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
        self.num_outputs = num_outputs
        self.grads = tuple(grads)

    def __call__(
        self, *primals: torch.Tensor, **scalars: Any
    ) -> tuple[torch.Tensor, ...]:
        """The op's outputs; with autograd if a primal requires grad."""
        if torch.is_grad_enabled() and any(p.requires_grad for p in primals):
            return _TritonOpFunction.apply(self, scalars, *primals)
        return tuple(self._forward(list(primals), scalars)[: self.num_outputs])

    def _forward(
        self, primals: list[torch.Tensor], scalars: dict[str, Any]
    ) -> list[torch.Tensor]:
        if plain_eager(primals):
            return self._forward_impl(primals, **scalars)
        return self.forward_op(primals, **scalars)

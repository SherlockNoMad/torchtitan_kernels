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
  from the tangents of the op's outputs that take a gradient.

and a fake implementation of each, which only allocates the outputs (shapes,
dtypes and strides). ``TritonOp`` registers them as
``torchtitan_kernels_triton::{name}_forward`` and ``..._backward`` and calls
them from an autograd function, as the ``inductor_triton`` backend's
``FrozenRegion`` does (``kernels/custom_ops.py``).

A custom op can't return a view of its input, so an output that native returns
as a view of an input (the value heads of a fused qkv) is a ``view_outputs``
entry instead: the autograd function builds the view from the primals and
returns it after the custom op's outputs, and its tangent reaches the backward
like any output's, which writes it into that primal's gradient.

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


class _TritonOpFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any, op: "TritonOp", scalars: dict[str, Any], *primals: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        results = op._forward(list(primals), scalars)
        ctx.op = op
        ctx.scalars = scalars
        ctx.num_primals = len(primals)
        ctx.save_for_backward(*primals, *results)
        # Unused outputs' tangents arrive as None rather than as zeros autograd
        # fills (a memset per call); backward zero-fills only the tangents the
        # op's backward reads.
        ctx.set_materialize_grads(False)
        outputs = op._outputs(list(primals), results, scalars)
        ctx.mark_non_differentiable(
            *(o for i, o in enumerate(outputs) if i not in op.tangents)
        )
        return outputs

    @staticmethod
    def backward(ctx: Any, *tangents: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        op = ctx.op
        saved = ctx.saved_tensors
        primals, results = list(saved[: ctx.num_primals]), list(
            saved[ctx.num_primals :]
        )

        def output(i: int) -> torch.Tensor:
            if i < op.num_outputs:
                return results[i]
            # A view output, rebuilt from the primals.
            return op.view_outputs[i - op.num_outputs](primals, **ctx.scalars)

        # The tangents of the outputs that take a gradient (``tangents``); one
        # whose output didn't reach the loss is None, and reads as zeros.
        tangents = [
            torch.zeros_like(output(i)) if tangents[i] is None else tangents[i]
            for i in op.tangents
        ]
        backward = (
            op._backward_impl
            if plain_eager((*primals, *results, *tangents))
            else op.backward_op
        )
        grads = backward(primals, results, tangents, **ctx.scalars)

        def grad(g: int | tuple[str, int] | None) -> torch.Tensor | None:
            if g is None:
                return None
            # ("tangent", i): the backward's tangent i, passed on as eager's is.
            return tangents[g[1]] if isinstance(g, tuple) else grads[g]

        return (None, None, *(grad(g) for g in op.grads))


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
            require grad, as native's (counts, for example). Output
            ``num_outputs + j`` is ``view_outputs[j]``'s.
        grads: For each primal, the index of its gradient in ``grads``,
            ``("tangent", i)`` if its gradient is tangent ``i`` itself (``i``
            indexes the backward's tangents; ``x``'s in ``x + f(y)``, passed
            on without a copy, as eager autograd does, since a custom op
            can't return its input), or None if it takes none. Two primals
            can share one gradient tensor (``a`` and ``b`` in ``a + b``), as
            eager autograd passes them.
        view_outputs: Outputs after the ``num_outputs`` that are views of a
            primal: each ``view(primals, **scalars)`` builds the view native
            returns (same storage, offset and strides), without a copy. Its
            tangent goes to the backward, which writes it into the primal's
            gradient, so the primal takes that one gradient, not the
            backward's plus a zero-filled one for the view. Autograd raises
            on an in-place change to it, as for any view a custom function
            returns.

    Raises:
        ValueError: ``tangents`` that aren't distinct output indices, or a
            ``grads`` entry that is a tuple but not ``("tangent", i)`` with
            ``i`` a tangent's index.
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
        grads: Sequence[int | tuple[str, int] | None],
        tangents: Sequence[int] | None = None,
        view_outputs: Sequence[Callable[..., torch.Tensor]] = (),
    ) -> None:
        # Checked before the custom ops are defined, so a bad op defines none.
        num_all_outputs = num_outputs + len(view_outputs)
        self.tangents = tuple(range(num_all_outputs) if tangents is None else tangents)
        if not set(self.tangents) <= set(range(num_all_outputs)) or len(
            set(self.tangents)
        ) != len(self.tangents):
            raise ValueError(
                f"{name}: tangents must be distinct output indices below "
                f"{num_all_outputs}, got {self.tangents}"
            )
        for g in grads:
            if isinstance(g, tuple) and not (
                len(g) == 2
                and g[0] == "tangent"
                and type(g[1]) is int
                and 0 <= g[1] < len(self.tangents)
            ):
                raise ValueError(
                    f"{name}: grads entry {g!r} is not ('tangent', i) with i a "
                    f"tangent's index (0 to {len(self.tangents) - 1})"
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
        self.view_outputs = tuple(view_outputs)
        self.grads = tuple(grads)

    def __call__(
        self, *primals: torch.Tensor, **scalars: Any
    ) -> tuple[torch.Tensor, ...]:
        """The op's outputs; with autograd if a primal requires grad."""
        if torch.is_grad_enabled() and any(p.requires_grad for p in primals):
            return _TritonOpFunction.apply(self, scalars, *primals)
        results = self._forward(list(primals), scalars)
        return self._outputs(list(primals), results, scalars)

    def _outputs(
        self,
        primals: list[torch.Tensor],
        results: list[torch.Tensor],
        scalars: dict[str, Any],
    ) -> tuple[torch.Tensor, ...]:
        return (
            *results[: self.num_outputs],
            *(view(primals, **scalars) for view in self.view_outputs),
        )

    def _forward(
        self, primals: list[torch.Tensor], scalars: dict[str, Any]
    ) -> list[torch.Tensor]:
        if plain_eager(primals):
            return self._forward_impl(primals, **scalars)
        return self.forward_op(primals, **scalars)

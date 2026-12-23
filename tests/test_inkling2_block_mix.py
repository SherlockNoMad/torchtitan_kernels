# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.inkling2_block_mix``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import inkling2_block_mix as op

# Inkling 2's RMSNorm eps.
EPS = 1e-6

# Call site -> (queries, the partial block's dtype). Sliding-window layers'
# attention mix is shaped like the final mix. 2-mini's recurrent message mix
# takes its query as a [4, D] slice of the [core layers, 4, D] message queries.
SITES = {
    "mlp": (1, torch.float32),
    "full_attention": (3, torch.bfloat16),
    "final": (1, torch.bfloat16),
    "message": (4, torch.bfloat16),
}

# (num_tokens, call site, block snapshots, dims): 2-small's 48 layers make 8
# blocks of 6, so 1 to 8 snapshots; 2-mini's message mixes read 1 (its
# recurrent core's 12 layers make 2 blocks, the first of them the prelude's).
CASES = [
    (t, site, num_blocks, dims)
    for dims in op.MODEL_DIMS.values()
    for t, site, num_blocks in (
        (256, "mlp", 8),
        (256, "full_attention", 7),
        (256, "final", 8),
        (256, "message", 1),
        (129, "mlp", 1),
        (129, "final", 3),
        (2, "full_attention", 4),
        (2, "message", 1),
    )
]


class TestInkling2BlockMix(OpContract, unittest.TestCase):
    OP = staticmethod(op.inkling2_block_mix)
    NATIVE = staticmethod(op.native_inkling2_block_mix)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    # The learned queries.
    NON_TOKEN_PRIMALS = (0,)

    def scalars(self, case):
        return {"eps": EPS}

    def model_case(self, model, dims, num_tokens):
        if model == "Inkling 2 2-mini":
            return (num_tokens, "message", 1, dims)
        return (num_tokens, "mlp", 8, dims)

    def make_inputs(self, case, seed=0):
        num_tokens, site, num_blocks, dims = case
        num_queries, partial_dtype = SITES[site]
        dim = dims["D"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.float32)
        # fp32 parameters, zero-initialized; trained queries spread the softmax.
        query_shape = (num_queries, dim) if num_queries > 1 else (dim,)
        if site == "message":
            query = torch.randn(3, *query_shape, **kw)[1].requires_grad_(True)
        else:
            query = torch.randn(query_shape, **kw).requires_grad_(True)
        partial_TD = 4 * torch.randn(num_tokens, dim, **kw)
        partial_TD = partial_TD.to(partial_dtype).requires_grad_(True)
        # Snapshots are bf16 layer inputs, RMS-normalized in fp32.
        blocks_TD = []
        for _ in range(num_blocks):
            x_TD = torch.randn(num_tokens, dim, **kw).bfloat16().float()
            x_TD = x_TD * torch.rsqrt(x_TD.square().mean(-1, keepdim=True) + EPS)
            blocks_TD.append(x_TD.requires_grad_(True))
        tangent_TQD = torch.randn(num_tokens, num_queries, dim, **kw)
        return [query, partial_TD, *blocks_TD], [tangent_TQD]

    def unsupported_inputs(self, backend):
        return []  # the triton backend runs native on inputs its kernels don't take

    def test_triton_falls_back_to_native(self):
        # The call sites' shapes run the kernels; inputs they don't take run
        # native, through the triton backend too.
        dims = CASES[0][-1]
        (query, partial_TD, *blocks_TD), (grad_TQD,) = self.make_inputs(CASES[0])
        (query_QD, partial_bf16_TD, *_), (grad_T3D,) = self.make_inputs(
            (256, "full_attention", 2, dims)
        )
        (message_query_QD, *_), (grad_T4D,) = self.make_inputs(
            (256, "message", 1, dims)
        )
        native = op.native_inkling2_block_mix
        kw = self.scalars(CASES[0])
        narrow = [x[..., :-2].contiguous() for x in (query, partial_TD, *blocks_TD)]
        # The kernels read 16-byte aligned blocks as vectors, others without.
        misaligned_TD = blocks_TD[0].new_empty(blocks_TD[0].numel() + 1)[1:]
        misaligned_TD = misaligned_TD.view_as(blocks_TD[0]).copy_(blocks_TD[0])
        for name, primals, grad, uses_native in [
            (
                "mlp: fp32 partial, Q = 1",
                [query, partial_TD, *blocks_TD],
                grad_TQD,
                False,
            ),
            (
                "full attention: bf16 partial, Q = 3",
                [query_QD, partial_bf16_TD, *blocks_TD[:2]],
                grad_T3D,
                False,
            ),
            (
                "message: bf16 partial, Q = 4, a slice of the message queries",
                [message_query_QD, partial_bf16_TD, blocks_TD[0]],
                grad_T4D,
                False,
            ),
            ("9 blocks", [query, partial_TD, *blocks_TD, blocks_TD[0]], grad_TQD, True),
            ("fp16 partial", [query, partial_TD.half(), *blocks_TD], grad_TQD, True),
            (
                "bf16 blocks",
                [query, partial_TD, *[b.bfloat16() for b in blocks_TD]],
                grad_TQD,
                True,
            ),
            ("D % 4 != 0", narrow, grad_TQD[..., :-2], True),
            (
                "partial [D, T] in memory",
                [query, partial_TD.t().contiguous().t(), *blocks_TD],
                grad_TQD,
                True,
            ),
            ("Q = 2", [query_QD[:2], partial_TD, *blocks_TD], grad_T3D[:, :2], True),
            (
                "a block not 16-byte aligned",
                [query, partial_TD, misaligned_TD, *blocks_TD[1:]],
                grad_TQD,
                False,
            ),
        ]:
            with self.subTest(name), mock.patch.object(
                op, "native_inkling2_block_mix", wraps=native
            ) as spy:
                got = forward_backward(
                    self._op, primals, [grad], backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, [grad], **kw)
                )

    def test_gradients_add_to_other_uses_as_native(self):
        # In Inkling 2 earlier and later mixes read the same block snapshots,
        # and a layer's residual reads its MLP mix's fp32 partial block:
        # autograd adds this op's gradients to theirs. Native's reach autograd
        # as two terms per block and per fp32 partial block (each is read
        # twice); one summed gradient rounds differently where another use's
        # gradient came first. The contract's checks give each input no other
        # use.
        for case in CASES:
            primals, (tangent_TQD,) = self.make_inputs(case)
            kw = self.scalars(case)
            torch.manual_seed(1)
            weights = [torch.randn_like(p) for p in primals for _ in range(2)]
            tangents = [torch.randn_like(p) for p in primals for _ in range(2)]

            def grads(fn, **backend):
                leaves = [p.detach().requires_grad_() for p in primals]
                # A use created before the op (its gradient arrives after the
                # op's) and one created after (its gradient arrives first).
                before = [w * p for w, p in zip(weights[::2], leaves)]
                out_TQD = fn(*leaves, **kw, **backend)
                after = [w * p for w, p in zip(weights[1::2], leaves)]
                torch.autograd.backward(
                    (out_TQD, *before, *after),
                    (tangent_TQD, *tangents[::2], *tangents[1::2]),
                )
                return [p.grad for p in leaves]

            want = grads(self.NATIVE)
            for backend in self._accelerated_backends():
                with self.subTest(backend=backend, case=case):
                    self.assert_bitwise(grads(self.OP, backend=backend), want)

    def torchtitan_reference(self):
        from torchtitan.models.inkling2.model import _mix_blocks

        return inspect.unwrap(_mix_blocks)


if __name__ == "__main__":
    unittest.main()

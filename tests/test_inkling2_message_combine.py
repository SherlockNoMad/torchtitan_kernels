# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.inkling2_message_combine``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import inkling2_message_combine as op
from torchtitan_kernels.kernels.inductor_triton.inkling2_message_combine import (
    recipe,
    REGION,
)

KERNEL = (
    "torchtitan_kernels.interfaces.inkling2_message_combine.inkling2_message_combine"
)

# Call site -> (queries of the mix x_TD slices, its query): the MLP's and a
# sliding-window layer's x_TD is a contiguous [T, D]; a full-attention
# layer's key is the middle of its [T, 3, D] query, key and value mix.
SITES = {"contiguous": (1, 0), "full_attention_key": (3, 1)}

# (num_tokens, call site, message slot, dims): every model's dims at a few
# token counts and both layouts, then a model dim no model uses.
CASES = [
    (t, site, slot, dims)
    for dims in op.MODEL_DIMS.values()
    for t, site, slot in (
        (256, "contiguous", 3),
        (256, "full_attention_key", 1),
        (129, "full_attention_key", 0),
        (129, "contiguous", 2),
        (2, "contiguous", 3),
        (3, "full_attention_key", 1),
    )
] + [(17, "contiguous", 3, {"D": 64}), (5, "full_attention_key", 2, {"D": 520})]


class TestInkling2MessageCombine(OpContract, unittest.TestCase):
    OP = staticmethod(op.inkling2_message_combine)
    NATIVE = staticmethod(op.native_inkling2_message_combine)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernels compute as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def model_case(self, model, dims, num_tokens):
        # Most gates: an MLP or sliding-window input.
        return (num_tokens, "contiguous", 3, dims)

    def make_inputs(self, case, seed=0):
        num_tokens, site, slot, dims = case
        num_queries, query = SITES[site]
        torch.manual_seed(seed)
        primals = recipe.make_primals(
            num_tokens=num_tokens,
            dim=dims["D"],
            num_queries=num_queries,
            query=query,
            slot=slot,
        )
        tangent_TD = torch.randn_like(primals[2])
        return primals, [recipe.with_special_values(tangent_TD)]

    def slice_tokens(self, tensors, k):
        # The layout a k-token batch has: the default's dense copy, except
        # that a slice of a [T, Q, D] mix stays a slice of a [k, Q, D] one.
        sliced = super().slice_tokens(tensors, k)
        for i, t in enumerate(tensors):
            if isinstance(t, torch.Tensor) and t.dim() == 2:
                row_stride, dim = t.stride(0), t.shape[1]
                if row_stride != dim:
                    mix_TQD = t.new_empty(k, row_stride // dim, dim)
                    query = t.storage_offset() % row_stride // dim
                    sliced[i] = mix_TQD[:, query].copy_(t[:k])
        return sliced

    def unsupported_inputs(self, backend):
        (x_TD, message_TD, forget_TD, gain_TD), _ = self.make_inputs(CASES[0])
        return [
            [x_TD.bfloat16(), message_TD, forget_TD, gain_TD],
            [x_TD, message_TD, forget_TD.t().contiguous().t(), gain_TD],
            [x_TD[:1], message_TD[:1], forget_TD[:1], gain_TD[:1]],  # T < 2
            [x_TD, message_TD[:-1], forget_TD, gain_TD],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. 2^20 tokens of 2304 is past 2^31
        # elements; each specialization indexes with int64 and runs it.
        num_tokens, dim = 2**20, 2304
        kw = dict(device="meta", dtype=torch.float32)
        forget_TD = torch.empty(num_tokens, dim, **kw)
        message_TD = torch.empty(num_tokens, 4, dim, **kw)[:, 3]
        for x_TD, name in [
            (torch.empty(num_tokens, 3, dim, **kw)[:, 1], "fp32"),
            (torch.empty(num_tokens, dim, **kw), "fp32_contiguous_x"),
        ]:
            primals = [x_TD, message_TD, forget_TD, forget_TD]
            self.assertEqual(REGION.specialization(primals), name)

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _combine_message runs the default backend
        # (inductor_triton) inside override_kernels, with the arguments it
        # passes, and its own body outside it.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.inkling2.model import _combine_message

        primals, tangents = self.make_inputs(CASES[1])
        with mock.patch.object(
            REGION, "specialization", wraps=REGION.specialization
        ) as specialization:
            with override_kernels({"inkling2_message_combine": KERNEL}):
                got = forward_backward(_combine_message, primals, tangents)
            want = forward_backward(_combine_message, primals, tangents)
        specialization.assert_called_once()
        self.assert_bitwise(got, want)

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#19 declares the override point; torchtitan
        # without it has no reference.
        try:
            from torchtitan.models.inkling2.model import _combine_message
        except ImportError:
            return None
        return inspect.unwrap(_combine_message)


if __name__ == "__main__":
    unittest.main()

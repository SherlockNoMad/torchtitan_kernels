# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.microbatch_load_balance_local_stats``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import microbatch_load_balance_local_stats as op
from torchtitan_kernels.kernels.inductor_triton.microbatch_load_balance_local_stats import (
    recipe,
    REGION,
)

# (num_tokens, model, padded): every model at a few token counts, with and
# without padding.
CASES = [
    (t, model, padded)
    for model in op.MODEL_DIMS
    for t, padded in ((256, True), (256, False), (129, True), (2, True))
] + [
    (32768, "DeepSeek-V3 671B", True),  # inductor_triton's copy for 32k+ tokens
    (7, "DeepSeek-V3 16B", False, 40),  # an E no model uses
]


class TestMicrobatchLoadBalanceLocalStats(OpContract, unittest.TestCase):
    OP = staticmethod(op.microbatch_load_balance_local_stats)
    NATIVE = staticmethod(op.native_microbatch_load_balance_local_stats)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model, True)

    def make_inputs(self, case, seed=0):
        num_tokens, model, padded, *num_experts = case
        torch.manual_seed(seed)
        primals = recipe.make_primals(
            num_tokens=num_tokens,
            model=model,
            padded=padded,
            num_experts=num_experts[0] if num_experts else None,
        )
        # The counts take no gradient.
        grad_prob_sums_E = torch.randn(primals[0].shape[1], device="cuda")
        return primals, [None, grad_prob_sums_E]

    def torchtitan_reference(self):
        from torchtitan.models.common.moe.moe import (
            _microbatch_load_balance_local_stats,
        )

        return inspect.unwrap(_microbatch_load_balance_local_stats)

    def unsupported_inputs(self, backend):
        scores_TE, routing_map_TE, padding_mask_T = self.make_inputs(
            (64, "DeepSeek-V3 16B", True)
        )[0]
        return [
            [scores_TE.bfloat16(), routing_map_TE, padding_mask_T],
            [scores_TE.t().contiguous().t(), routing_map_TE, padding_mask_T],
            # Inductor compiles each symbolic size as >= 2.
            [scores_TE[:1], routing_map_TE[:1], padding_mask_T[:1]],
        ]

    def test_specializations(self):
        # Each model's E runs its own; from 32k tokens, the copy compiled at
        # 256k tokens (more partial sums over tokens); any other E, the dynamic
        # one.
        for num_tokens, num_experts, padded, name in [
            (32767, 256, True, "fp32_padded_256_experts"),
            (32768, 256, True, "fp32_padded_256_experts_32k_tokens"),
            (32767, 64, False, "fp32_64_experts"),
            (2**20, 160, False, "fp32_160_experts_32k_tokens"),
            (2**20, 96, True, "fp32_padded"),
        ]:
            with self.subTest(num_tokens=num_tokens, padded=padded):
                kw = dict(device="meta", dtype=torch.bool)
                primals = [
                    torch.empty(num_tokens, num_experts, device="meta"),
                    torch.empty(num_tokens, num_experts, **kw),
                    torch.empty(num_tokens, device="meta", dtype=torch.bool)
                    if padded
                    else None,
                ]
                self.assertEqual(REGION.specialization(primals), name)

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's reductions (each token's L1 norm, the sums
        # over tokens) add in their own order. The counts sum 0s and 1s, which
        # is exact in any order.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                got = forward_backward(
                    op.microbatch_load_balance_local_stats,
                    primals,
                    tangents,
                    backend="inductor_triton",
                )
                want = forward_backward(
                    op.native_microbatch_load_balance_local_stats, primals, tangents
                )
                self.assert_bitwise(got[:1], want[:1])
                # The score sums and their gradient agree to fp32 rounding,
                # relative to each one's largest entry (gradients near 0
                # cancel).
                for g, w in zip(got[1:], want[1:], strict=True):
                    atol = 1e-5 * w.abs().max().item()
                    torch.testing.assert_close(g, w, rtol=1.3e-6, atol=atol)


if __name__ == "__main__":
    unittest.main()

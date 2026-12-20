# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gpt_oss_expand_grouped_bias``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import gpt_oss_expand_grouped_bias as op
from torchtitan_kernels.kernels.triton.gpt_oss_expand_grouped_bias import kernels

KERNEL = (
    "torchtitan_kernels.interfaces.gpt_oss_expand_grouped_bias."
    "gpt_oss_expand_grouped_bias"
)

# (num_rows, num_experts, num_features, dtype, num_tail_rows): every model's
# dims at 256 and 129 tokens (bf16 under FSDP mixed precision, else fp32),
# then tail rows, a single expert, two rows, and features no model uses.
CASES = [
    (t * top_k, num_experts, num_features, dtype, 0)
    for num_experts, num_features, top_k in dict.fromkeys(
        (d["E"], d["O"], d["K"]) for d in op.MODEL_DIMS.values()
    )
    for t in (256, 129)
    for dtype in (torch.bfloat16, torch.float32)
] + [
    (700, 6, 384, torch.bfloat16, 37),
    (700, 6, 384, torch.float32, 37),
    (300, 1, 2880, torch.bfloat16, 0),
    (2, 4, 384, torch.bfloat16, 1),
    (515, 5, 250, torch.bfloat16, 3),
]


class TestGptOssExpandGroupedBias(OpContract, unittest.TestCase):
    OP = staticmethod(op.gpt_oss_expand_grouped_bias)
    NATIVE = staticmethod(op.native_gpt_oss_expand_grouped_bias)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (0,)  # bias_EO

    def setUp(self):
        # Native's backward adds each expert's rows in a defined order (row
        # order) only under deterministic algorithms; without them, with
        # atomics in no fixed order. Compare under the defined order.
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
        )
        torch.use_deterministic_algorithms(True)

    def model_case(self, model, dims, num_tokens):
        # bf16: the bias under FSDP mixed precision. The all-to-all
        # dispatcher leaves no tail rows.
        return (num_tokens * dims["K"], dims["E"], dims["O"], torch.bfloat16, 0)

    def make_inputs(self, case, seed=0):
        num_rows, num_experts, num_features, dtype, num_tail_rows = case
        torch.manual_seed(seed)
        # Uneven expert loads; every eighth expert, from the fourth, owns no
        # rows.
        weights_E = torch.rand(num_experts)
        weights_E[3::8] = 0
        num_routed = num_rows - num_tail_rows
        counts_E = (weights_E / weights_E.sum() * num_routed).floor().long()
        counts_E[0] += num_routed - counts_E.sum()
        offsets_E = counts_E.cumsum(0).to(device="cuda", dtype=torch.int32)
        kw = dict(device="cuda", dtype=dtype)
        bias_EO = torch.randn(num_experts, num_features, **kw).requires_grad_(True)
        tangent_RO = torch.randn(num_rows, num_features, **kw)
        return [bias_EO, offsets_E, num_rows], [tangent_RO]

    def batch_splits(self, primals):
        # The rows are the tokens.
        num_rows = primals[2]
        candidates = (2, num_rows // 3, num_rows - 1)
        return sorted({k for k in candidates if 2 <= k < num_rows})

    def slice_tokens(self, tensors, k):
        # The first k rows as a batch of their own: k output rows, and each
        # expert's row end clamped to k.
        sliced = []
        for t in tensors:
            if isinstance(t, int):  # output_rows
                sliced.append(k)
            elif t.dim() == 1:  # offsets_E
                sliced.append(t.clamp(max=k))
            else:
                sliced.append(t[:k].clone())
        return sliced

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#23 declares this the kernel override point;
        # torchtitan's kernel-override branch has the same function,
        # undecorated.
        try:
            from torchtitan.models.gpt_oss.moe import GptOssGroupedLinear
        except ImportError:
            return None
        return inspect.unwrap(GptOssGroupedLinear._expand_grouped_bias)

    def unsupported_inputs(self, backend):
        (bias_EO, offsets_E, num_rows), _ = self.make_inputs(CASES[0])
        many_experts, _ = self.make_inputs(
            (4096, kernels.MAX_EXPERTS + 1, 64, torch.bfloat16, 0)
        )
        return [
            [bias_EO.half(), offsets_E, num_rows],
            [bias_EO.t().contiguous().t(), offsets_E, num_rows],
            [bias_EO, offsets_E.long(), num_rows],
            [bias_EO, offsets_E[:-1], num_rows],
            [bias_EO.cpu(), offsets_E.cpu(), num_rows],
            many_experts,
        ]

    def test_triton_saves_no_output(self):
        # The backward reads only offsets_E: the [R, O] output must not stay
        # alive for it (native keeps only its int64 row index).
        (bias_EO, offsets_E, num_rows), _ = self.make_inputs(CASES[0])
        out_RO = op.gpt_oss_expand_grouped_bias(
            bias_EO, offsets_E, num_rows, backend="triton"
        )
        saved = out_RO.grad_fn.saved_tensors
        self.assertEqual([t.data_ptr() for t in saved], [offsets_E.data_ptr()])

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _expand_grouped_bias runs the kernel inside
        # override_kernels and its own body outside it.
        from torchtitan.distributed import kernel_override

        if "gpt_oss_expand_grouped_bias" not in kernel_override._DECLARED:
            self.skipTest("torchtitan without SherlockNoMad/torchtitan#23")
        from torchtitan.models.gpt_oss.moe import GptOssGroupedLinear

        primals, tangents = self.make_inputs(CASES[0])
        fn = GptOssGroupedLinear._expand_grouped_bias
        with mock.patch.object(
            kernels, "forward", wraps=kernels.forward
        ) as kernel_forward:
            with kernel_override.override_kernels(
                {"gpt_oss_expand_grouped_bias": KERNEL}
            ):
                got = forward_backward(fn, primals, tangents)
            want = forward_backward(fn, primals, tangents)
        kernel_forward.assert_called_once()
        self.assert_bitwise(got, want)


if __name__ == "__main__":
    unittest.main()

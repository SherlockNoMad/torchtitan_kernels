# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.inkling2_message_gate_input``."""

import functools
import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, grads_with_other_uses, OpContract
from torchtitan_kernels.interfaces import inkling2_message_gate_input as op

KERNEL = (
    "torchtitan_kernels.interfaces.inkling2_message_gate_input."
    "inkling2_message_gate_input"
)

# Inkling 2's message gate eps.
EPS = 1e-6

# Call site -> (queries of the mix x_TD slices, its query): the MLP's and a
# sliding-window layer's x_TD is a contiguous [T, D]; a full-attention
# layer's key is the middle of its [T, 3, D] query, key and value mix.
SITES = {"contiguous": (1, 0), "full_attention_key": (3, 1)}

# (num_tokens, call site, message slot, dtype, dims): every model's dims at a
# few token counts, both down projection dtypes.
CASES = [
    (t, site, slot, dtype, dims)
    for dims in op.MODEL_DIMS.values()
    for t, site, slot, dtype in (
        (256, "contiguous", 3, torch.bfloat16),
        (256, "full_attention_key", 1, torch.bfloat16),
        (256, "contiguous", 0, torch.float32),
        (129, "full_attention_key", 1, torch.float32),
        (129, "contiguous", 2, torch.bfloat16),
        (2, "contiguous", 3, torch.bfloat16),
        (1, "full_attention_key", 0, torch.float32),
    )
]


class TestInkling2MessageGateInput(OpContract, unittest.TestCase):
    OP = staticmethod(op.inkling2_message_gate_input)
    NATIVE = staticmethod(op.native_inkling2_message_gate_input)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def scalars(self, case):
        return {"eps": EPS, "dtype": case[3]}

    def model_case(self, model, dims, num_tokens):
        # Most gates: an MLP or sliding-window input under FSDP.
        return (num_tokens, "contiguous", 3, torch.bfloat16, dims)

    def make_inputs(self, case, seed=0):
        num_tokens, site, slot, dtype, dims = case
        num_queries, query = SITES[site]
        dim = dims["D"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.float32)
        # Both inputs are fp32 block mixes: slices of [T, Q, D] mix outputs.
        x_TQD = 2 * torch.randn(num_tokens, num_queries, dim, **kw)
        message_T4D = torch.randn(num_tokens, 4, dim, **kw)
        primals = [
            x_TQD[:, query].requires_grad_(True),
            message_T4D[:, slot].requires_grad_(True),
        ]
        tangent_TG = torch.randn(num_tokens, 2 * dim, **kw).to(dtype)
        return primals, [tangent_TG]

    def unsupported_inputs(self, backend):
        (x_TD, message_TD), _ = self.make_inputs(CASES[0])
        return [
            [x_TD.bfloat16(), message_TD],
            [x_TD, message_TD.t().contiguous().t()],  # [D, T] in memory
            [x_TD[:, :-2], message_TD[:, :-2]],  # D % 4 != 0
            [x_TD[:, :64], message_TD[:, :64]],  # D < 128
            [x_TD, message_TD[:-1]],
        ]

    def test_gradients_add_to_other_uses_as_native(self):
        # Both inputs are block mixes with other consumers in the model. The
        # triton backend hands autograd one gradient per input; native, through
        # its views, one sum of _normalize's two terms: bitwise totals.
        triton = functools.partial(op.inkling2_message_gate_input, backend="triton")
        for case in CASES[:3]:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                torch.manual_seed(1)
                others = [torch.randn_like(p) for p in primals]
                kw = self.scalars(case)
                self.assert_bitwise(
                    grads_with_other_uses(triton, primals, tangents, others, **kw),
                    grads_with_other_uses(
                        op.native_inkling2_message_gate_input,
                        primals,
                        tangents,
                        others,
                        **kw,
                    ),
                )

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#18 declares the override point; torchtitan
        # without it has no reference.
        try:
            from torchtitan.models.inkling2.model import _message_gate_input
        except ImportError:
            return None
        return inspect.unwrap(_message_gate_input)

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _message_gate_input runs the default backend (triton)
        # inside override_kernels, with the arguments it passes.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.inkling2.model import _message_gate_input

        primals, tangents = self.make_inputs(CASES[1])
        kw = self.scalars(CASES[1])
        triton = op._triton_inkling2_message_gate_input
        with mock.patch.object(
            op, "_triton_inkling2_message_gate_input", wraps=triton
        ) as spy:
            with override_kernels({"inkling2_message_gate_input": KERNEL}):
                got = forward_backward(_message_gate_input, primals, tangents, **kw)
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(self.NATIVE, primals, tangents, **kw),
        )


if __name__ == "__main__":
    unittest.main()

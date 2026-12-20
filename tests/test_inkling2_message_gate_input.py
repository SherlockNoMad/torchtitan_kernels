# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.inkling2_message_gate_input``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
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
        # Inkling2MessageGate's combine also reads x_TD and message_TD (and a
        # sliding-window layer's q, k and v gates share one x_TD): autograd
        # adds this op's gradients to theirs. Native's reach autograd as two
        # terms per input, the product's and then the square's; one summed
        # gradient rounds differently. The contract's checks give each input
        # no other use.
        for case in CASES[:2]:
            primals, (tangent_TG,) = self.make_inputs(case)
            kw = self.scalars(case)
            torch.manual_seed(1)
            weights = [torch.randn_like(p) for p in primals]
            tangent_TD = torch.randn_like(primals[0])

            def grads(fn, **backend):
                x_TD, message_TD = (p.detach().requires_grad_() for p in primals)
                out_TG = fn(x_TD, message_TD, **kw, **backend)
                # Created after the op, as combine is: its gradients arrive first.
                other_TD = weights[0] * x_TD + weights[1] * message_TD
                torch.autograd.backward((out_TG, other_TD), (tangent_TG, tangent_TD))
                return x_TD.grad, message_TD.grad

            want = grads(self.NATIVE)
            for backend in self._accelerated_backends():
                with self.subTest(backend=backend, case=case):
                    self.assert_bitwise(grads(self.OP, backend=backend), want)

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

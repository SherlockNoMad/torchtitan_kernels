# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gdn_gate``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import gdn_gate as op

# Models that keep A_log and dt_bias in bf16 (the others keep them in fp32).
_BF16_PARAMS = {"Qwen3.8-Flash-Next 125B-A6B-text", "Qwen4 35B-A3B"}

# (num_tokens, dims, A_log and dt_bias dtype): every model's dims at a few
# token counts.
CASES = [
    (t, dims, torch.bfloat16 if model in _BF16_PARAMS else torch.float32)
    for model, dims in op.MODEL_DIMS.items()
    for t in (256, 129, 2)
]
# The triton backend's one-pass backward, which runs where ATen's sum over
# tokens has many CTAs, and its forward's tile kernel, which runs from 2^22
# elements on (the cases above run the two-pass backward and the flat
# forward): H a power of 2 (one column group), and H = 48 (three of 16).
CASES += [(32768, {"H": 128}, torch.float32), (131072, {"H": 48}, torch.bfloat16)]


class TestGdnGate(OpContract, unittest.TestCase):
    OP = staticmethod(op.gdn_gate)
    NATIVE = staticmethod(op.native_gdn_gate)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (2, 3)  # A_log_H, dt_bias_H

    def model_case(self, model, dims, num_tokens):
        return (
            num_tokens,
            dims,
            torch.bfloat16 if model in _BF16_PARAMS else torch.float32,
        )

    def make_inputs(self, case, seed=0):
        num_tokens, dims, param_dtype = case
        num_heads = dims["H"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        a_TH = torch.randn(num_tokens, num_heads, **kw).requires_grad_(True)
        b_TH = torch.randn(num_tokens, num_heads, **kw).requires_grad_(True)
        # torchtitan's A_log init: log(uniform(0.01, 16)); dt_bias starts at 1.
        A_log_H = torch.empty(num_heads, device="cuda").uniform_(0.01, 16.0).log_()
        dt_bias_H = 1.0 + 0.5 * torch.randn(num_heads, device="cuda")
        primals = [
            a_TH,
            b_TH,
            A_log_H.to(param_dtype).requires_grad_(True),
            dt_bias_H.to(param_dtype).requires_grad_(True),
        ]
        tangents = [
            torch.randn(num_tokens, num_heads, device="cuda"),  # g_TH is fp32
            torch.randn(num_tokens, num_heads, **kw),
        ]
        return primals, tangents

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take (fp32 a and
        # b, fp16 parameters, a column-major a, one head, no tokens) run
        # native, through the triton backend too.
        model_primals, model_tangents = self.make_inputs(CASES[0])
        a_TH, b_TH, A_log_H, dt_bias_H = model_primals
        grad_g_TH, grad_beta_TH = model_tangents
        one_head = [x[:, :1].contiguous() for x in (a_TH, b_TH)]
        native = op.native_gdn_gate
        for name, primals, tangents, uses_native in [
            ("model case", model_primals, model_tangents, False),
            (
                "fp32 a and b",
                [a_TH.float(), b_TH.float(), A_log_H, dt_bias_H],
                [grad_g_TH, grad_beta_TH.float()],
                True,
            ),
            (
                "fp16 parameters",
                [a_TH, b_TH, A_log_H.half(), dt_bias_H],
                model_tangents,
                True,
            ),
            (
                "column-major a",
                [a_TH.t().contiguous().t(), b_TH, A_log_H, dt_bias_H],
                model_tangents,
                True,
            ),
            (
                "one head",
                one_head + [A_log_H[:1], dt_bias_H[:1]],
                [x[:, :1].contiguous() for x in model_tangents],
                True,
            ),
            (
                "no tokens",
                [a_TH[:0], b_TH[:0], A_log_H, dt_bias_H],
                [x[:0] for x in model_tangents],
                True,
            ),
        ]:
            with self.subTest(name), mock.patch.object(
                op, "native_gdn_gate", wraps=native
            ) as spy:
                got = forward_backward(self._op, primals, tangents, backend="triton")
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(got, forward_backward(native, primals, tangents))

    def test_param_grads_under_fsdp_grad_dtype(self):
        # FSDP's unsharded parameters have grad_dtype set to the fp32 reduce
        # dtype, so autograd doesn't cast their gradients to the parameter's
        # bf16: each keeps the dtype of the node that hands it on. Native's
        # dt_bias gradient is then the unrounded fp32 sum (its fp32 add's
        # backward) and A_log's is bf16-valued (A_log.float()'s backward
        # casts it). The triton backend must hand on the same.
        for case in [c for c in CASES if c[2] == torch.bfloat16][:3]:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                grads = []
                for fn in (op.native_gdn_gate, self._triton):
                    ps = [p.detach().requires_grad_(True) for p in primals]
                    ps[2].grad_dtype = ps[3].grad_dtype = torch.float32
                    outs = fn(*ps)
                    torch.autograd.backward(outs, tangents)
                    grads.append([ps[2].grad, ps[3].grad])
                (n_A, n_dt), (k_A, k_dt) = grads
                self.assertEqual(n_dt.dtype, torch.float32)
                # the case this guards: an fp32 sum that isn't bf16-valued
                self.assertFalse(torch.equal(n_dt, n_dt.bfloat16().float()))
                self.assert_bitwise([k_A, k_dt], [n_A, n_dt])

    @staticmethod
    def _triton(*primals):
        return op.gdn_gate(*primals, backend="triton")

    def test_triton_keeps_denormals(self):
        # exp(a + dt_bias) below about -87 is a denormal, which native keeps
        # (g is then a denormal too); libdevice must not flush it to zero.
        primals, tangents = self.make_inputs((4096, {"H": 16}, torch.float32))
        with torch.no_grad():
            a_TH = primals[0]
            a_TH.copy_(torch.linspace(-100, -80, a_TH.numel()).view_as(a_TH))
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton"),
            forward_backward(op.native_gdn_gate, primals, tangents),
        )

    def torchtitan_reference(self):
        from torchtitan.models.common.attention.gdn import InnerGDN

        return inspect.unwrap(InnerGDN._compute_gdn_gates)


if __name__ == "__main__":
    unittest.main()

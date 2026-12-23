# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.inkling2_rms_norm``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import inkling2_rms_norm as op

KERNEL = "torchtitan_kernels.interfaces.inkling2_rms_norm.inkling2_rms_norm"

# Every Inkling2RMSNorm in torchtitan's flavors.
EPS = 1e-6

# (num_tokens, use, weight dtype): every use's dims and layout at a few token
# counts with the bf16 weight FSDP's mixed precision hands over, and the fp32
# inputs with an fp32 weight (autocast instead); 2-small's fp32 block mix at
# 2048 tokens runs the two-pass forward (the others, the one-row kernel).
CASES = (
    [(t, use, torch.bfloat16) for use in op.MODEL_DIMS for t in (256, 129, 2, 1)]
    + [(256, use, torch.float32) for use in op.MODEL_DIMS if "embeddings" not in use]
    + [(2048, "Inkling 2 2-small block mix", torch.bfloat16)]
)


class TestInkling2RMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.inkling2_rms_norm)
    NATIVE = staticmethod(op.native_inkling2_rms_norm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # weight_D

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model, torch.bfloat16)

    def make_inputs(self, case, seed=0):
        num_tokens, use, weight_dtype = case
        dim = op.MODEL_DIMS[use]["D"]
        torch.manual_seed(seed)
        kw = dict(device="cuda")
        if use.endswith("embeddings"):
            x_TD = torch.randn(num_tokens, dim, dtype=torch.bfloat16, **kw)
        elif use.endswith("full-attention q/k/v"):
            # The key of a full-attention layer's [T, 3, D] block mix.
            x_T3D = 2 * torch.randn(num_tokens, 3, dim, dtype=torch.float32, **kw)
            x_TD = x_T3D[:, 1]
        else:
            x_TD = 2 * torch.randn(num_tokens, dim, dtype=torch.float32, **kw)
        x_TD.requires_grad_(True)
        weight_D = (1 + 0.1 * torch.randn(dim, **kw)).to(weight_dtype)
        weight_D.requires_grad_(True)
        tangent_TD = torch.randn(num_tokens, dim, **kw).to(x_TD.dtype)
        return [x_TD, weight_D], [tangent_TD]

    def scalars(self, case):
        return {"eps": EPS}

    def unsupported_inputs(self, backend):
        (x_TD, weight_D), _ = self.make_inputs(CASES[0])
        return [
            [x_TD.half(), weight_D],
            [x_TD.unsqueeze(0), weight_D],  # [1, T, D]
            [x_TD.t().contiguous().t(), weight_D],  # [D, T] in memory
            [x_TD[:, :-2], weight_D[:-2]],  # D % 4 != 0
            [x_TD[:, :64], weight_D[:64]],  # D < 128
            [x_TD, weight_D.half()],
            [x_TD, weight_D[:-4]],
            [x_TD, torch.stack([weight_D, weight_D], -1)[:, 0]],  # strided weight
        ]

    def test_gradients_add_to_other_uses_as_native(self):
        # Native reads an fp32 x_TD twice, in the square and then in the
        # product, so autograd gets its gradient as two terms and adds each to
        # what x_TD's other uses passed before; one summed gradient rounds
        # differently where another use's gradient came first. (A bf16 x_TD's
        # cast adds its two terms first.) The contract's checks give each
        # input no other use.
        for case in CASES:
            primals, (tangent_TD,) = self.make_inputs(case)
            kw = self.scalars(case)
            torch.manual_seed(1)
            weights = [torch.randn_like(p) for p in primals for _ in range(2)]
            tangents = [torch.randn_like(p) for p in primals for _ in range(2)]

            def grads(fn, **backend):
                leaves = [p.detach().requires_grad_() for p in primals]
                # A use created before the op (its gradient arrives after the
                # op's) and one created after (its gradient arrives first).
                before = [w * p for w, p in zip(weights[::2], leaves)]
                out_TD = fn(*leaves, **kw, **backend)
                after = [w * p for w, p in zip(weights[1::2], leaves)]
                torch.autograd.backward(
                    (out_TD, *before, *after),
                    (tangent_TD, *tangents[::2], *tangents[1::2]),
                )
                return [p.grad for p in leaves]

            want = grads(self.NATIVE)
            for backend in self._accelerated_backends():
                with self.subTest(backend=backend, case=case):
                    self.assert_bitwise(grads(self.OP, backend=backend), want)

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#12 declares the override point; torchtitan
        # without it has no reference.
        try:
            from torchtitan.models.inkling2.model import _rms_norm
        except ImportError:
            return None
        return inspect.unwrap(_rms_norm)

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _rms_norm runs the default backend (triton) inside
        # override_kernels, with the arguments Inkling2RMSNorm passes
        # (positional eps), for an fp32 full-attention key and the bf16
        # embeddings.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.inkling2.model import _rms_norm

        for case in CASES[4], CASES[8]:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                triton = op._triton_inkling2_rms_norm
                with mock.patch.object(
                    op, "_triton_inkling2_rms_norm", wraps=triton
                ) as spy:
                    with override_kernels({"inkling2_rms_norm": KERNEL}):
                        got = forward_backward(
                            lambda x_TD, weight_D: _rms_norm(x_TD, weight_D, EPS),
                            primals,
                            tangents,
                        )
                spy.assert_called_once()
                self.assert_bitwise(
                    got, forward_backward(self.NATIVE, primals, tangents, eps=EPS)
                )


if __name__ == "__main__":
    unittest.main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.deepseek_v4_hc_pre_mixes``."""

import functools
import inspect
import unittest
from unittest import mock

import torch

from contract import as_tuple, forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import deepseek_v4_hc_pre_mixes as op

KERNEL = (
    "torchtitan_kernels.interfaces.deepseek_v4_hc_pre_mixes.deepseek_v4_hc_pre_mixes"
)

# DeepSeek-V4's norm_eps.
NORM_EPS = 1e-6

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 16)]


def grads_with_other_uses(fn, primals, tangents, others, **kwargs):
    """The gradient of every primal when each primal is also used outside
    ``fn``, as model inputs are (a residual, a snapshot read by later layers):
    the loss adds ``sum(primal * other)``, so autograd adds the primal's
    gradient from ``fn`` to ``other``. A backend is bitwise in the model only
    if those sums match native's too, i.e. if it hands autograd the same
    gradient terms per primal (a sum of two terms, added to ``other`` one by
    one, rounds differently)."""
    primals = [p.detach().requires_grad_(True) for p in primals]
    outputs = as_tuple(fn(*primals, **kwargs))
    loss = sum((o.float() * t.float()).sum() for o, t in zip(outputs, tangents))
    loss = loss + sum((p.float() * x.float()).sum() for p, x in zip(primals, others))
    return list(torch.autograd.grad(loss, primals))


def _module_forward_backward(module, x_TMD, tangents):
    """A module's outputs, then the gradients of its input and parameters."""
    x_TMD = x_TMD.detach().requires_grad_(True)
    outputs = module(x_TMD)
    grads = torch.autograd.grad(outputs, [x_TMD, *module.parameters()], tangents)
    return [o.detach() for o in outputs] + list(grads)


class TestDeepSeekV4HcPreMixes(OpContract, unittest.TestCase):
    OP = staticmethod(op.deepseek_v4_hc_pre_mixes)
    NATIVE = staticmethod(op.native_deepseek_v4_hc_pre_mixes)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # hc_fn

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        m, d = dims["M"], dims["D"]
        f, c = m * d, (2 + m) * m
        torch.manual_seed(seed)
        # HcPre flattens the bf16 branches and casts them to float32; hc_fn is
        # a float32 parameter (trunc_normal_, std 0.02).
        x_TF = torch.randn(num_tokens, f, device="cuda", dtype=torch.bfloat16).float()
        hc_fn_CF = torch.nn.init.trunc_normal_(
            torch.empty(c, f, device="cuda"), std=0.02
        )
        primals = [x_TF.requires_grad_(True), hc_fn_CF.requires_grad_(True)]
        tangent_TC = torch.randn(num_tokens, c, device="cuda")
        return primals, [tangent_TC]

    def scalars(self, case):
        return {"norm_eps": NORM_EPS}

    def unsupported_inputs(self, backend):
        x_TF, hc_fn_CF = self.make_inputs(CASES[0])[0]
        t, f = x_TF.shape
        return [
            [x_TF.bfloat16(), hc_fn_CF],
            [x_TF, hc_fn_CF.bfloat16()],
            [x_TF.t().contiguous().t(), hc_fn_CF],
            # contiguous, but rows not 16-byte aligned
            [x_TF.reshape(-1)[1 : 1 + t * (f - 4)].view(t, f - 4), hc_fn_CF[:, 4:]],
            [x_TF.cpu(), hc_fn_CF.cpu()],
            [x_TF[:15], hc_fn_CF],  # fewer rows than the modeled order takes
            [x_TF[:, :64].contiguous(), hc_fn_CF[:, :64].contiguous()],
            [x_TF.new_zeros(t, 32772), hc_fn_CF.new_zeros(24, 32772)],
        ]

    def test_gradients_add_to_other_uses_as_native(self):
        # HcPre also reads x in deepseek_v4_hc_pre_reduce, after the op: that
        # gradient reaches autograd first. Native's x gradient comes as two
        # terms, the GEMM's and then the square's; the triton backend's comes
        # from the same GEMM node and its own node, in that order.
        triton = functools.partial(op.deepseek_v4_hc_pre_mixes, backend="triton")
        for case in CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                torch.manual_seed(1)
                others = [torch.randn_like(p) for p in primals]
                kw = self.scalars(case)
                self.assert_bitwise(
                    grads_with_other_uses(triton, primals, tangents, others, **kw),
                    grads_with_other_uses(self.NATIVE, primals, tangents, others, **kw),
                )

    def test_bitwise_with_tf32(self):
        # The triton backend runs native's GEMM calls, so it matches native
        # whatever precision the GEMMs run in.
        primals, tangents = self.make_inputs(CASES[0])
        kw = self.scalars(CASES[0])
        fp32 = forward_backward(self.NATIVE, primals, tangents, **kw)
        allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            want = forward_backward(self.NATIVE, primals, tangents, **kw)
            got = forward_backward(self._op, primals, tangents, backend="triton", **kw)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        self.assertFalse(torch.equal(want[0], fp32[0]), "TF32 didn't change the GEMM")
        self.assert_bitwise(got, want)

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _hc_pre_mixes runs the default backend (triton) inside
        # override_kernels, with the arguments it passes.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.deepseek_v4.mhc import _hc_pre_mixes

        for case in CASES[:: len(CASES) // len(op.MODEL_DIMS)]:  # one per model
            primals, tangents = self.make_inputs(case)
            kw = self.scalars(case)
            triton = op._triton_deepseek_v4_hc_pre_mixes
            with mock.patch.object(
                op, "_triton_deepseek_v4_hc_pre_mixes", wraps=triton
            ) as spy:
                with override_kernels({"deepseek_v4_hc_pre_mixes": KERNEL}):
                    got = forward_backward(_hc_pre_mixes, primals, tangents, **kw)
            spy.assert_called_once()
            self.assert_bitwise(
                got,
                forward_backward(
                    inspect.unwrap(_hc_pre_mixes), primals, tangents, **kw
                ),
            )

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_hc_pre_module_bitwise(self):
        # torchtitan's HcPre module with the override on: the kernel runs, and
        # the module's outputs and every gradient (x's includes the
        # pre-reduce's read of x, which autograd adds first) are bitwise with
        # the module without it.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.deepseek_v4.mhc import HcPre

        num_tokens = 256
        for model, dims in op.MODEL_DIMS.items():
            m, d = dims["M"], dims["D"]
            torch.manual_seed(0)
            module = HcPre.Config(hc_mult=m, dim=d, norm_eps=NORM_EPS).build().cuda()
            for param in module.parameters():
                torch.nn.init.trunc_normal_(param, std=0.02)
            x_TMD = torch.randn(num_tokens, m, d, device="cuda", dtype=torch.bfloat16)
            tangents = [
                torch.randn(num_tokens, d, device="cuda", dtype=torch.bfloat16),
                torch.randn(num_tokens, m, device="cuda"),
                torch.randn(num_tokens, m, m, device="cuda"),
            ]

            run = functools.partial(_module_forward_backward, module, x_TMD, tangents)
            triton = op._triton_deepseek_v4_hc_pre_mixes
            with self.subTest(model=model):
                with mock.patch.object(
                    op, "_triton_deepseek_v4_hc_pre_mixes", wraps=triton
                ) as spy:
                    with override_kernels({"deepseek_v4_hc_pre_mixes": KERNEL}):
                        got = run()
                spy.assert_called_once()
                self.assert_bitwise(got, run())

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#10 declares the override point; torchtitan
        # without it has no reference.
        try:
            from torchtitan.models.deepseek_v4.mhc import _hc_pre_mixes
        except ImportError:
            return None
        return inspect.unwrap(_hc_pre_mixes)


if __name__ == "__main__":
    unittest.main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.layer_norm``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import layer_norm as op
from torchtitan_kernels.kernels.triton.layer_norm import kernels

KERNEL = "torchtitan_kernels.interfaces.layer_norm.layer_norm"


def _site(dims):
    return (
        dims["D"],
        dims["eps"],
        dims["affine"],
        dims.get("group", 1),
        dims.get("text_L", 0),
    )


# (rows, D, eps, affine, group, text_L): every call site at a few row counts
# (multiples of the group).
CASES = [
    (rows * site[3], *site)
    for site in dict.fromkeys(_site(dims) for dims in op.MODEL_DIMS.values())
    for rows in (4, 3, 1)
] + [(t, *_site(op.MODEL_DIMS["Qwen3.5 0.8B vision"])) for t in (256, 129, 2)]


class TestLayerNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.layer_norm)
    NATIVE = staticmethod(op.native_layer_norm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1, 2)  # weight, bias

    def model_case(self, model, dims, num_tokens):
        group = dims.get("group", 1)
        return (max(1, num_tokens // group) * group, *_site(dims))

    def make_inputs(self, case, seed=0):
        rows, dim, _, affine, group, text_len = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        if group == 1:
            x = torch.randn(rows, dim, **kw)
        else:
            # Flux's last layer normalizes the image slice of its joint
            # stream.
            joint = torch.randn(rows // group, text_len + group, dim, **kw)
            x = joint[:, text_len:]
        weight = bias = None
        if affine:
            # FSDP mixed precision hands the fp32 parameters to forward in bf16.
            weight = (1 + 0.1 * torch.randn(dim, **kw)).requires_grad_(True)
            bias = (0.1 * torch.randn(dim, **kw)).requires_grad_(True)
        return [x.requires_grad_(True), weight, bias], [torch.randn(x.shape, **kw)]

    def scalars(self, case):
        return {"normalized_shape": (case[1],), "eps": case[2]}

    def unsupported_inputs(self, backend):
        (x, weight, bias), _ = self.make_inputs(CASES[0])
        return [
            [x.float(), weight.float(), bias.float()],
            [x, weight, None],
            [x[:, :-2], weight[:-2], bias[:-2]],  # D not a multiple of 4
            [x.t().contiguous().t(), weight, bias],  # D not unit-stride
        ]

    def test_triton_weight_grad_row_counts(self):
        # ATen sums the weight and bias gradients with 1, 8, 16 or 32 threads
        # per column as the rows number fewer than 64, 128, 256 or more (the
        # cases cover 1, 16 and 32), and from 65537 rows (D < 2432) over its
        # CTAs' partials. The kernels add 32 threads' chains in a launch of
        # their own for D 32 or 64 from 16385 rows; their partials launches
        # differ by D (a partial last chunk of its own at D 768 and 1152).
        big = _site(op.MODEL_DIMS["Kimi K2.7 vision"])
        small = _site(op.MODEL_DIMS["Kimi K3.1 debug indexer key norm"])
        cases = [(100, big), (65537, big), (20000, small)]
        for model in (
            "Qwen3.5 0.8B vision",
            "Muse Spark vision",
            "Kimi K3.1 indexer key norm",
        ):
            cases.append((65537, _site(op.MODEL_DIMS[model])))
        for rows, site in cases:
            with self.subTest(rows=rows, D=site[0]):
                case = (rows, *site)
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                self.assert_bitwise(
                    forward_backward(self._op, primals, tangents, **kw),
                    forward_backward(type(self).NATIVE, primals, tangents, **kw),
                )

    def test_triton_few_rows_forward(self):
        # Few rows of 512 < D <= 2048 with a weight (up to 2048, 1024 at D
        # 1028 to 1280) and up to 256 rows of 2048 < D <= 4096 without run a
        # forward of their own: a row per program, or for D <= 1024 from 1025
        # rows two per program, and a partial last chunk (D 768, 1152) as a
        # whole chunk's masked tile. Row counts on both sides of each switch.
        sites = {
            "Qwen3.5 0.8B vision": (1023, 1025, 1999, 2048, 2049),
            "Qwen3.5 9B and up vision (+ Qwen3.6, Qwen3.8, Qwen4-MoE)": (
                1024,
                1025,
            ),
            "Muse Spark vision": (777, 2048, 2049),
            "Flux flux-dev last layer": (256, 512),
        }
        for model, row_counts in sites.items():
            site = _site(op.MODEL_DIMS[model])
            for rows in row_counts:
                with self.subTest(model=model, rows=rows):
                    case = (rows, *site)  # Flux's rows: multiples of its group
                    primals, tangents = self.make_inputs(case)
                    kw = self.scalars(case)
                    self.assert_bitwise(
                        forward_backward(self._op, primals, tangents, **kw),
                        forward_backward(type(self).NATIVE, primals, tangents, **kw),
                    )

    def test_triton_d128_values_and_layouts(self):
        # D = 128 runs a forward of its own (one asm block per lane, 16-byte
        # loads; 8 lanes per row up to 8192 rows, else 4), with and without a
        # weight: every bf16 value of x, Inf and NaN included (the forward;
        # shuffled and in order), and the output and gradients (which read its
        # mean and rstd) on rows past the last full program, both lane
        # counts, strided rows (row r at (r // S1) * sx0 + (r % S1) * sx1) and
        # an x only 8-byte aligned, which takes the general kernel.
        kw = dict(device="cuda", dtype=torch.bfloat16)
        torch.manual_seed(0)
        every = torch.arange(-(2**15), 2**15, device="cuda", dtype=torch.int32)
        every = every.to(torch.int16).view(torch.bfloat16)
        shuffled = every[torch.randperm(65536, device="cuda")]
        weight = (1 + 0.1 * torch.randn(128, **kw)).requires_grad_(True)
        bias = (0.1 * torch.randn(128, **kw)).requires_grad_(True)
        scalars = {"normalized_shape": (128,), "eps": 1e-5}
        for params in ((weight, bias), (None, None)):
            for name, x in (("in order", every), ("shuffled", shuffled)):
                with self.subTest(values=name, affine=params[0] is not None):
                    x = x.view(512, 128)
                    self.assert_bitwise(
                        (self._op(x, *params, **scalars),),
                        (type(self).NATIVE(x, *params, **scalars),),
                    )
            unaligned = torch.randn(300 * 128 + 4, **kw)[4:].view(300, 128)
            layouts = {
                "1001 rows": torch.randn(1001, 128, **kw),
                "8193 rows": torch.randn(8193, 128, **kw),
                "strided": torch.randn(40, 6, 128, **kw).transpose(0, 1),
                "sliced": torch.randn(6, 40, 256, **kw)[..., 64:192],
                "8-byte aligned": unaligned,
            }
            for name, x in layouts.items():
                with self.subTest(layout=name, affine=params[0] is not None):
                    primals = [x.requires_grad_(True), *params]
                    tangents = [torch.randn(x.shape, **kw)]
                    self.assert_bitwise(
                        forward_backward(self._op, primals, tangents, **scalars),
                        forward_backward(
                            type(self).NATIVE, primals, tangents, **scalars
                        ),
                    )

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _layer_norm runs the kernel inside override_kernels
        # (the op's default backend) and its own body outside it. Both give
        # the same bits, so count the kernel's forward calls.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan reference")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.common.nn_modules import _layer_norm

        primals, tangents = self.make_inputs(CASES[0])
        kw = self.scalars(CASES[0])
        with mock.patch.object(kernels, "forward", wraps=kernels.forward) as spy:
            with override_kernels({"layer_norm": KERNEL}):
                got = forward_backward(_layer_norm, primals, tangents, **kw)
            want = forward_backward(_layer_norm, primals, tangents, **kw)
        spy.assert_called_once()
        self.assert_bitwise(got, want)

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#33 declares the override point; torchtitan
        # without it has no reference.
        try:
            from torchtitan.models.common.nn_modules import _layer_norm
        except ImportError:
            return None
        return inspect.unwrap(_layer_norm)


if __name__ == "__main__":
    unittest.main()

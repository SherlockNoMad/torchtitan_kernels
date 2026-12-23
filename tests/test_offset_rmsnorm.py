# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.offset_rmsnorm``."""

import inspect
import types
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import offset_rmsnorm as op

# (num_tokens, use): every use's dims at a few token counts.
CASES = [(t, use) for use in op.MODEL_DIMS for t in (256, 129, 2)]

# q_norm inputs that are the query half of Qwen35Attention's [query | gate] heads.
_GATED_QUERY_USES = {
    use
    for use in op.MODEL_DIMS
    if use.startswith(("Qwen3.5 ", "Qwen3.6 ", "Qwen3.8 ")) and use.endswith(" q_norm")
}


class TestOffsetRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.offset_rmsnorm)
    NATIVE = staticmethod(op.native_offset_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # weight_D

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model)

    def make_inputs(self, case, seed=0):
        num_tokens, use = case
        dims = op.MODEL_DIMS[use]
        num_heads, dim = dims.get("H"), dims["D"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        if use in _GATED_QUERY_USES:
            x_TD = torch.randn(num_tokens, num_heads, 2 * dim, **kw)[..., :dim]
        elif use.endswith("indexer.q_layernorm"):
            # The query columns of the indexer's [query | key] projection.
            x_TD = torch.randn(num_tokens, (num_heads + 1) * dim, **kw)
            x_TD = x_TD[:, : num_heads * dim].unflatten(-1, (num_heads, dim))
        else:
            heads = () if num_heads is None else (num_heads,)
            x_TD = torch.randn(num_tokens, *heads, dim, **kw)
        x_TD.requires_grad_(True)
        # FSDP mixed precision hands the fp32 weight to forward in bf16.
        weight_D = (0.1 * torch.randn(dim, **kw)).requires_grad_(True)
        return [x_TD, weight_D], [torch.randn(x_TD.shape, **kw)]

    def scalars(self, case):
        return {"eps": 1e-6}  # every OffsetRMSNorm in torchtitan's flavors

    def unsupported_inputs(self, backend):
        return []  # the triton backend runs native on inputs its kernels don't take

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels, in every layout the models hand
        # over; inputs they don't take run native, through the triton backend
        # too.
        native = op.native_offset_rmsnorm
        kw = self.scalars(CASES[0])
        flat = (256, "Qwen3.5 9B attention_norm/ffn_norm/norm")
        (x_TD, weight_D), (grad_TD,) = self.make_inputs(flat)
        (x_THD, weight_HD), (grad_THD,) = self.make_inputs(
            (256, "Qwen4 35B-A3B q_norm")
        )
        cases = [
            (f"{use} at {t} tokens", *self.make_inputs((t, use)), False)
            for t, use in CASES
            if t == 256
        ] + [
            ("fewer than 16 rows", [x_TD[:15], weight_D], [grad_TD[:15]], True),
            ("fp32 x", [x_TD.float(), weight_D], [grad_TD.float()], True),
            ("fp16 weight", [x_TD, weight_D.half()], [grad_TD], True),
            (
                "D not a multiple of 128",
                [x_TD[:, :1000], weight_D[:1000]],
                [grad_TD[:, :1000]],
                False,
            ),
            ("D below 128", [x_TD[:, :64], weight_D[:64]], [grad_TD[:, :64]], True),
            (
                "x [H, T, D] in memory",
                [x_THD.transpose(0, 1).contiguous().transpose(0, 1), weight_HD],
                [grad_THD],
                True,
            ),
        ]
        for name, primals, tangents, uses_native in cases:
            with self.subTest(name), mock.patch.object(
                op, "native_offset_rmsnorm", wraps=native
            ) as spy:
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents, **kw)
                )

    def test_triton_forward_row_counts(self):
        # The forward picks its kernel and launch by D and the row count
        # (kernels.forward); each pick, on both sides of its bounds, is bitwise
        # with native, with autograd and without (no rstd written), at row
        # counts that are and aren't multiples of the rows per program.
        kw = self.scalars(CASES[0])
        flat = "attention_norm/ffn_norm/norm"
        tokens = [
            # D = 1024: a row per program (lanes), 2 per warp, lanes again,
            # then blocks of rows
            (f"Qwen3.5 0.8B {flat}", (513, 1024, 1025, 1027, 4096, 4097, 8192, 8193)),
            (f"Qwen3.5 2B {flat}", (1025, 2048, 2049)),
            (f"Qwen3.5 4B {flat}", (1025, 2048, 2049, 8192, 8193)),
            (f"Qwen3.5 122B-A10B {flat}", (1024, 1025, 8192, 8193)),
            (f"Qwen3.5 9B {flat}", (16, 128, 129, 512, 513, 1024, 1025, 4097, 8193)),
            (f"Qwen3.5 27B {flat}", (512, 513, 1024, 1025, 2048, 2049, 4096, 4097)),
            (f"Qwen3.8 2.4T-A95B {flat}", (16, 128, 129, 256, 257, 8193)),
            # D = 256, rows = tokens: 4 rows per program, 8, then 16
            ("Qwen3.6 27B (TP4) k_norm", (16, 17, 1023, 4095, 4096, 4097, 4099)),
            ("Qwen3.6 27B (TP4) k_norm", (8193, 131071, 131072, 131073)),
            # the query half of [T, 32, 512]: 32 rows per token
            ("Qwen3.5 397B-A17B q_norm", (1, 127, 128, 129, 4096, 4097)),
            # D = 128: the query columns of the indexer's projection (4 rows
            # per token, not evenly spaced), and contiguous rows
            ("Qwen3.8 Flash Next 125B-A6B indexer.q_layernorm", (4, 1023, 1024, 1025)),
            ("Qwen3.8 Flash Next 125B-A6B indexer.q_layernorm", (32768, 32769)),
            ("Qwen3.8 Flash Next 125B-A6B indexer.k_layernorm", (16, 4095, 4097)),
            ("Qwen3.8 Flash Next 125B-A6B indexer.k_layernorm", (131073,)),
        ]
        for use, counts in tokens:
            for t in counts:
                primals, tangents = self.make_inputs((t, use))
                with self.subTest(use=use, tokens=t, grad=True):
                    self.assert_bitwise(
                        forward_backward(
                            self._op, primals, tangents, backend="triton", **kw
                        ),
                        forward_backward(
                            op.native_offset_rmsnorm, primals, tangents, **kw
                        ),
                    )
                with self.subTest(use=use, tokens=t, grad=False):
                    x_TD, weight_D = (p.detach() for p in primals)
                    with torch.inference_mode():
                        self.assert_bitwise(
                            [self._op(x_TD, weight_D, backend="triton", **kw)],
                            [op.native_offset_rmsnorm(x_TD, weight_D, **kw)],
                        )

    def test_triton_saves_rstd_only_for_autograd(self):
        # rstd only feeds the backward: a call autograd won't record doesn't
        # write or return it, and its output is the same.
        from torchtitan_kernels.kernels.triton.offset_rmsnorm import (
            kernels as triton_kernels,
        )

        kw = self.scalars(CASES[0])
        for t, use in [(256, "Qwen3.5 397B-A17B q_norm"), (64, "Qwen3.5 9B k_norm")]:
            (x_TD, weight_D), _ = self.make_inputs((t, use))
            x_TD, weight_D = x_TD.detach(), weight_D.detach()
            with self.subTest(use=use):
                out, rstd = triton_kernels.forward(x_TD, weight_D, **kw)
                out_nr, rstd_nr = triton_kernels.forward(
                    x_TD, weight_D, save_rstd=False, **kw
                )
                self.assertEqual(rstd.numel(), x_TD.numel() // x_TD.shape[-1])
                self.assertIsNone(rstd_nr)
                self.assert_bitwise([out_nr], [out])
                with mock.patch.object(
                    triton_kernels, "forward", wraps=triton_kernels.forward
                ) as spy:
                    with torch.no_grad():
                        self._op(x_TD, weight_D, backend="triton", **kw)
                    self.assertFalse(spy.call_args.kwargs["save_rstd"])
                    self._op(x_TD.requires_grad_(), weight_D, backend="triton", **kw)
                    self.assertTrue(spy.call_args.kwargs["save_rstd"])

    def test_triton_launch_paths(self):
        # After the forward's first launch for a shape, it launches the kernel
        # as compiled for that shape; an x that isn't 16-byte aligned and a
        # launch hook (a profiler's) take JITFunction's path. Every path, at
        # a shape of each forward kernel, with autograd and without, is
        # bitwise with native.
        from triton import knobs

        from torchtitan_kernels.kernels.triton.offset_rmsnorm import (
            kernels as triton_kernels,
        )

        def misaligned(t):
            # the same values and strides, 2 bytes past a 16-byte boundary
            size = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
            out = t.new_empty(size + 1).as_strided(t.shape, t.stride(), 1)
            out.copy_(t.detach())
            return out.requires_grad_(t.requires_grad)

        native = op.native_offset_rmsnorm
        kw = self.scalars(CASES[0])
        flat = "attention_norm/ffn_norm/norm"
        shapes = [
            # D = 256 in blocks of rows, D = 1024 two rows per warp, D = 128
            # 16 rows per program in ATen's lanes
            (64, "Qwen3.8 2.4T-A95B q_norm"),
            (2048, f"Qwen3.5 0.8B {flat}"),
            (131073, "Qwen3.8 Flash Next 125B-A6B indexer.k_layernorm"),
            # a row per program through shared memory, in ATen's lanes, in 512
            # lanes; blocks of rows read twice
            (64, f"Qwen3.5 9B {flat}"),
            (1024, f"Qwen3.5 9B {flat}"),
            (64, f"Qwen3.8 2.4T-A95B {flat}"),
            (2048, f"Qwen3.5 9B {flat}"),
        ]
        launches = []

        def hook(metadata):
            launches.append(metadata)

        triton_kernels._forward_plan.cache_clear()
        for t, use in shapes:
            (x_TD, weight_D), tangents = self.make_inputs((t, use))
            paths = [
                ("first", x_TD, False),
                ("compiled", x_TD, False),
                ("misaligned", misaligned(x_TD), False),
                ("hooked", x_TD, True),
            ]
            for path, x, hooked in paths:
                for grad in (True, False):
                    kernel = triton_kernels._forward_plan(
                        x.shape, x.stride(), grad
                    ).kernel
                    with (
                        self.subTest(use=use, tokens=t, path=path, grad=grad),
                        mock.patch.object(kernel, "run", wraps=kernel.run) as jit,
                    ):
                        if hooked:
                            knobs.runtime.launch_enter_hook.add(hook)
                        try:
                            if grad:
                                primals = [x, weight_D]
                                got = forward_backward(
                                    self._op, primals, tangents, backend="triton", **kw
                                )
                                want = forward_backward(native, primals, tangents, **kw)
                            else:
                                primals = [x.detach(), weight_D.detach()]
                                with torch.inference_mode():
                                    got = [self._op(*primals, backend="triton", **kw)]
                                    want = [native(*primals, **kw)]
                        finally:
                            knobs.runtime.launch_enter_hook.remove(hook)
                        self.assertEqual(jit.called, path != "compiled")
                        self.assert_bitwise(got, want)
        self.assertTrue(launches)

    def test_triton_keeps_denormals(self):
        # With eps = 0, a row below about 1e-19 has a denormal mean(x^2) + eps,
        # whose rsqrt native keeps finite; libdevice must not flush it to zero.
        # Every forward kernel: D = 4096 at 256 rows (shared memory), 1024
        # (ATen's lanes) and 2048 (blocks of rows), D = 8192 at 256 (512
        # lanes), and heads of D = 256.
        flat = "Qwen3.5 9B attention_norm/ffn_norm/norm"
        cases = [(256, flat), (1024, flat), (2048, flat)]
        cases += [(256, "Qwen3.8 2.4T-A95B attention_norm/ffn_norm/norm")]
        cases += [(256, "Qwen3.5 9B k_norm")]
        for t, use in cases:
            with self.subTest(use=use, tokens=t):
                primals, tangents = self.make_inputs((t, use))
                with torch.no_grad():
                    primals[0].mul_(1e-20)
                self.assert_bitwise(
                    forward_backward(
                        self._op, primals, tangents, backend="triton", eps=0.0
                    ),
                    forward_backward(
                        op.native_offset_rmsnorm, primals, tangents, eps=0.0
                    ),
                )

    def test_native_not_batch_invariant(self):
        # Why native claims no batch invariance; the contract's splits at the
        # production token counts happen to agree. At D 8192 the first k of 32
        # tokens alone get a different input gradient than in the batch for
        # some k (10 to 15 on GB300): the reduction schedule changes with the
        # number of rows.
        case = (32, "Qwen3.8 2.4T-A95B attention_norm/ffn_norm/norm")
        (x_TD, weight_D), tangents = self.make_inputs(case)
        kw = self.scalars(case)
        out_TD, grad_x_TD, _ = forward_backward(
            self._op, [x_TD, weight_D], tangents, **kw
        )
        mismatched = []
        for k in range(2, 32):
            [alone_x_TD] = self.slice_tokens([x_TD], k)
            alone_out_TD, alone_grad_x_TD, _ = forward_backward(
                self._op, [alone_x_TD, weight_D], self.slice_tokens(tangents, k), **kw
            )
            if not (
                torch.equal(alone_out_TD, out_TD[:k])
                and torch.equal(alone_grad_x_TD, grad_x_TD[:k])
            ):
                mismatched.append(k)
        self.assertTrue(mismatched)

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_5.model import OffsetRMSNorm

        forward = inspect.unwrap(OffsetRMSNorm.forward)

        def reference(x_TD, weight_D, *, eps):
            with torch.device("cuda"):
                norm = OffsetRMSNorm.Config(dim=x_TD.shape[-1], eps=eps).build()
            norm.forward = types.MethodType(forward, norm)
            return torch.func.functional_call(norm, {"weight": weight_D}, (x_TD,))

        return reference


if __name__ == "__main__":
    unittest.main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.mla_qk``."""

import inspect
import unittest

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from rope_inputs import complex_cache, MAX_CONTEXT_LENGTH, packed_positions
from torchtitan_kernels.interfaces import mla_qk as op
from torchtitan_kernels.kernels.inductor_triton.mla_qk import recipe, REGION
from torchtitan_kernels.kernels.triton.mla_qk import kernels

# (num_tokens, dims, with positions): every model's dims at a few token
# counts, with positions, as torchtitan's models call the op.
CASES = [(t, dims, True) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]
# Calls without positions (token t at position t), which native and triton
# support.
NO_POSITION_CASES = [(t, op.MODEL_DIMS["DeepSeek-V3 16B"], False) for t in (256, 129)]

_KV_LORA_RANK = recipe.KV_LORA_RANK


def _with_specials(x: torch.Tensor) -> torch.Tensor:
    """``x`` (bf16) with about a third of its elements replaced by signed
    zeros, bf16 denormals, values near bf16's largest (whose rotations
    overflow), inf, -inf and NaN."""
    specials = torch.tensor(
        [0.0, -0.0, 1e-39, -3e-40, 9.2e-41, 3.3e38, -3.3e38]
        + [float("inf"), float("-inf"), float("nan")],
        dtype=torch.bfloat16,
        device=x.device,
    )
    pick = torch.randint(0, 3 * len(specials), x.shape, device=x.device)
    return torch.where(
        pick < len(specials), specials[pick.clamp(max=len(specials) - 1)], x
    )


def _wide(shape: tuple[int, ...]) -> torch.Tensor:
    """bf16 values over the whole exponent range, with specials."""
    exponent = torch.randint(-133, 128, shape, device="cuda").float()
    x = torch.randn(shape, device="cuda") * torch.exp2(exponent)
    return _with_specials(x.to(torch.bfloat16))


def _caches(rope_dim: int, context_length: int = MAX_CONTEXT_LENGTH):
    """Complex64 caches ``[P, R / 2]``: as ``ComplexRoPE`` builds it, random
    angles and magnitudes, and exact quarter turns with signed-zero parts."""
    shape = (context_length, rope_dim // 2)
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, rope_dim, 2, device="cuda").float() / rope_dim)
    )
    rope = torch.outer(torch.arange(context_length, device="cuda").float(), inv_freq)
    angles = 100 * torch.randn(shape, device="cuda")
    magnitudes = torch.exp2(torch.randint(-20, 21, shape, device="cuda").float())
    units = torch.tensor([1.0, -1.0, 0.0, -0.0], device="cuda")
    parts = units[torch.randint(0, 4, (2, *shape), device="cuda")]
    turns = torch.complex(parts[0], parts[1])
    return {
        "rope": torch.polar(torch.ones_like(rope), rope),
        "random": torch.polar(magnitudes * torch.rand(shape, device="cuda"), angles),
        "quarter turns": turns,
    }


class TestMLAQK(OpContract, unittest.TestCase):
    OP = staticmethod(op.mla_qk)
    NATIVE = staticmethod(op.native_mla_qk)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # Widths no model uses (generate checks it bitwise with native there).
    UNRUN_KERNELS = ("bf16",)
    NON_TOKEN_PRIMALS = (3,)  # the cache, indexed by position

    def slice_tokens(self, tensors, k):
        # Copies with the same strides and storage offset: a k-token batch's
        # rope key is also the last R columns of wkv_a's output, which a dense
        # copy loses.
        copies = []
        for t in tensors:
            if isinstance(t, torch.Tensor):
                t = t[:k]
                end = sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1
                buffer = t.new_empty(t.storage_offset() + end)
                t = buffer.as_strided(t.shape, t.stride(), t.storage_offset()).copy_(t)
            copies.append(t)
        return copies

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, True)

    def make_inputs(self, case, seed=0):
        num_tokens, dims, with_positions = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        num_heads, rope_dim = dims["H"], dims["R"]
        head_dim = dims["N"] + rope_dim
        q_THK = torch.randn(num_tokens, num_heads, head_dim, **kw).requires_grad_(True)
        k_pe_TR = torch.randn(num_tokens, _KV_LORA_RANK + rope_dim, **kw)[
            :, _KV_LORA_RANK:
        ].requires_grad_(True)
        positions_T = packed_positions(num_tokens) if with_positions else None
        tangents = [
            torch.randn(num_tokens, num_heads, head_dim, **kw),
            torch.randn(num_tokens, 1, rope_dim, **kw),
        ]
        return [q_THK, k_pe_TR, positions_T, complex_cache(rope_dim)], tangents

    def torchtitan_reference(self):
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.models.deepseek_v3.attention import DeepSeekMLAAttention
        from torchtitan.models.deepseek_v3.flavors import build_model_config

        # The debug flavor's MLA has the production head dims (N 128, R 64);
        # the method reads only those and the RoPE cache.
        config = (
            build_model_config("debugmodel", parallelism=ParallelismConfig())
            .layers[0]
            .attention
        )
        self.assertEqual((config.qk_nope_head_dim, config.qk_rope_head_dim), (128, 64))
        with torch.device("cuda"):
            attention = config.build()
        method = inspect.unwrap(DeepSeekMLAAttention._apply_rope_to_q_and_k_pe)

        def reference(q_THK, k_pe_TR, positions_T, cache_PF):
            attention.rope.cache = cache_PF
            return method(attention, q_THK, k_pe_TR, positions_T)

        return reference

    def unsupported_inputs(self, backend):
        case = (64, op.MODEL_DIMS["DeepSeek-V3 16B"], True)
        q_THK, k_pe_TR, positions_T, cache_PF = self.make_inputs(case)[0]
        unsupported = [
            [q_THK, k_pe_TR, positions_T.int(), cache_PF],
            [q_THK.half(), k_pe_TR.half(), positions_T, cache_PF],
        ]
        if backend == "inductor_triton":
            return unsupported + [
                [q_THK, k_pe_TR, None, cache_PF],
                [q_THK, k_pe_TR.contiguous(), positions_T, cache_PF],
                # Inductor compiles each symbolic size as >= 2.
                self.make_inputs((1, *case[1:]))[0],
            ]
        return unsupported + [
            # A gradient the kernel would drop.
            [q_THK, k_pe_TR, positions_T, cache_PF.detach().requires_grad_(True)],
            [q_THK, k_pe_TR, positions_T, cache_PF.to(torch.complex128)],
            [q_THK, k_pe_TR[1:], positions_T, cache_PF],
            [q_THK, k_pe_TR[:, 2:], positions_T, cache_PF],
            # An odd number of nope columns: the rope pairs straddle words.
            [q_THK[..., 1:], k_pe_TR, positions_T, cache_PF],
            # Without positions, more tokens than cache rows.
            [q_THK, k_pe_TR, None, cache_PF[:63]],
        ]

    def _check_triton(self, primals, tangents):
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton"),
            forward_backward(self.NATIVE, primals, tangents),
        )

    def test_triton_without_positions(self):
        # Token t takes the cache's row t, as native's cache_PF[:T].
        for case in NO_POSITION_CASES:
            with self.subTest(case=case):
                self._check_triton(*self.make_inputs(case))

    def test_triton_layouts_without_a_copy(self):
        # Every model's query and rope key (the last R columns of wkv_a's
        # output) are read in place: the kernel's int32 pairs fit them.
        for model, dims in op.MODEL_DIMS.items():
            case = self.model_case(model, dims, 64)
            q_THK, k_pe_TR, _, _ = self.make_inputs(case)[0]
            for x in (q_THK, k_pe_TR):
                with self.subTest(model=model, shape=tuple(x.shape)):
                    self.assertIs(kernels.whole_pairs(x, 2), x)

    def test_triton_misaligned_and_strided(self):
        # The kernel loads each bf16 pair as one int32: a query one element
        # into its storage, a rope key with an odd row stride, or output
        # gradients that aren't contiguous are copied to whole pairs first,
        # not read misaligned; a query with padded rows is read in place.
        case = (129, op.MODEL_DIMS["DeepSeek-V3 16B"], True)
        (q_THK, k_pe_TR, positions_T, cache_PF), tangents = self.make_inputs(case)

        def shifted(t):
            out = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
            return out[1:].view(t.shape).copy_(t)

        odd_rows = torch.empty(129, 65, dtype=torch.bfloat16, device="cuda")
        odd_rows = odd_rows[:, 1:].copy_(k_pe_TR.detach())
        padded = torch.empty(129, 16, 200, dtype=torch.bfloat16, device="cuda")
        padded = padded[..., 4:196].copy_(q_THK.detach())
        grad_q = tangents[0].transpose(0, 1).contiguous().transpose(0, 1)
        for name, q, k, grads in [
            ("misaligned query", shifted(q_THK.detach()), k_pe_TR, tangents),
            ("odd key stride", q_THK, odd_rows, tangents),
            ("padded query rows", padded, k_pe_TR, tangents),
            ("strided tangents", q_THK, k_pe_TR, [grad_q, shifted(tangents[1])]),
        ]:
            with self.subTest(name=name):
                primals = [
                    q.detach().requires_grad_(True),
                    k.detach().requires_grad_(True),
                    positions_T,
                    cache_PF,
                ]
                self._check_triton(primals, grads)

    def test_triton_positions_and_caches(self):
        # Random and negative positions (a negative one counts from the
        # cache's end, as eager indexing), packed and absent ones, over
        # caches with arbitrary magnitudes and exact quarter turns, and a
        # longer and a shorter cache.
        dims = op.MODEL_DIMS["DeepSeek-V3 16B"]
        for context_length in (MAX_CONTEXT_LENGTH, 8192, 300):
            for name, cache_PF in _caches(dims["R"], context_length).items():
                for positions in ("packed", "random", "negative", None):
                    primals, tangents = self.make_inputs((257, dims, True))
                    primals[3] = cache_PF
                    if positions is None:
                        primals[2] = None
                    elif positions == "packed":
                        primals[2] = primals[2] % context_length
                    else:
                        primals[2] = torch.randint(
                            0, context_length, (257,), device="cuda"
                        )
                        if positions == "negative":
                            primals[2] -= context_length * (primals[2] % 2)
                    with self.subTest(
                        context_length=context_length, cache=name, positions=positions
                    ):
                        self._check_triton(primals, tangents)

    def test_triton_extreme_values(self):
        # Queries, keys and output gradients over the whole bf16 range with
        # signed zeros, denormals, values whose rotations overflow, inf, -inf
        # and NaN, rotated by each cache.
        for dims in {repr(d): d for d in op.MODEL_DIMS.values()}.values():
            for name, cache_PF in _caches(dims["R"]).items():
                for seed in range(2):
                    primals, tangents = self.make_inputs((129, dims, True), seed)
                    q_THK, k_pe_TR = primals[:2]
                    with torch.no_grad():
                        q_THK.copy_(_wide(q_THK.shape))
                        k_pe_TR.copy_(_wide(k_pe_TR.shape))
                    primals[3] = cache_PF
                    tangents = [_wide(t.shape) for t in tangents]
                    with self.subTest(dims=dims, cache=name, seed=seed):
                        self._check_triton(primals, tangents)

    def test_triton_other_widths(self):
        # Head counts, nope and rope widths no model uses: masked heads and
        # columns (not powers of 2), no nope columns, one head, one pair; at
        # odd token counts.
        for num_heads, nope_dim, rope_dim in [
            (3, 128, 64),
            (33, 128, 64),
            (1, 128, 64),
            (16, 96, 96),
            (5, 0, 64),
            (40, 2, 6),
            (2, 30, 2),
        ]:
            for num_tokens in (1, 3, 129):
                torch.manual_seed(num_tokens)
                kw = {"device": "cuda", "dtype": torch.bfloat16}
                head_dim = nope_dim + rope_dim
                primals = [
                    torch.randn(num_tokens, num_heads, head_dim, **kw),
                    torch.randn(num_tokens, _KV_LORA_RANK + rope_dim, **kw)[
                        :, _KV_LORA_RANK:
                    ],
                    packed_positions(num_tokens),
                    _caches(rope_dim)["random"],
                ]
                primals[0].requires_grad_(True)
                primals[1].requires_grad_(True)
                tangents = [
                    torch.randn(num_tokens, num_heads, head_dim, **kw),
                    torch.randn(num_tokens, 1, rope_dim, **kw),
                ]
                with self.subTest(
                    dims=(num_heads, nope_dim, rope_dim), num_tokens=num_tokens
                ):
                    self._check_triton(primals, tangents)

    def test_triton_saved_tensors(self):
        # The backward reads only the positions and the cache: the inputs and
        # outputs must not stay alive for it.
        case = (64, op.MODEL_DIMS["DeepSeek-V3 16B"], True)
        q_THK, k_pe_TR, positions_T, cache_PF = self.make_inputs(case)[0]
        q_out, k_out = op.mla_qk(
            q_THK, k_pe_TR, positions_T, cache_PF, backend="triton"
        )
        for out in (q_out, k_out):
            self.assertEqual(
                [t.data_ptr() for t in out.grad_fn.saved_tensors],
                [positions_T.data_ptr(), cache_PF.data_ptr()],
            )

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_native_matches_torchtitan_without_positions(self):
        reference = self.torchtitan_reference()
        for case in NO_POSITION_CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                self.assert_bitwise(
                    forward_backward(op.native_mla_qk, primals, tangents),
                    forward_backward(reference, primals, tangents),
                )

    def test_int64_indexing(self):
        # Shapes only: meta tensors. At 1M tokens queries span 2^31 elements;
        # the specialization indexes with int64 and runs them.
        num_tokens = 2**20
        kw = dict(device="meta", dtype=torch.bfloat16)
        for dims in op.MODEL_DIMS.values():
            rope_dim = dims["R"]
            primals = [
                torch.empty(num_tokens, dims["H"], dims["N"] + rope_dim, **kw),
                torch.empty(num_tokens, _KV_LORA_RANK + rope_dim, **kw)[
                    :, _KV_LORA_RANK:
                ],
                torch.empty(num_tokens, device="meta", dtype=torch.int64),
                torch.empty(
                    MAX_CONTEXT_LENGTH,
                    rope_dim // 2,
                    device="meta",
                    dtype=torch.complex64,
                ),
            ]
            with self.subTest(dims=dims):
                self.assertEqual(REGION.specialization(primals), "bf16_n128_r64")


if __name__ == "__main__":
    unittest.main()

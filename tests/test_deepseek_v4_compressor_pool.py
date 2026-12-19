# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.deepseek_v4_compressor_pool``."""

import inspect
import types
import unittest

import torch

from contract import OpContract
from rope_inputs import complex_cache, MAX_CONTEXT_LENGTH
from torchtitan_kernels.interfaces import deepseek_v4_compressor_pool as op

# (num_tokens, call site, dims): each distinct call site's dims (flash's and
# pro's are the same) at a few token counts, in groups of R.
_SITES: dict[str, tuple[str, dict[str, int]]] = {}
for _name, _dims in op.MODEL_DIMS.items():
    _SITES.setdefault(repr(_dims), (_name, _dims))
CASES = [
    (n * dims["R"] + extra, name, dims)
    for name, dims in _SITES.values()
    for n, extra in ((256, 0), (129, 3), (6, 1))
]


def _groups(num_tokens, ratio):
    """Packed documents of random lengths and their group slots as
    torchtitan's ``build_attention_metadata`` makes them: ``(positions_L
    int64, start_G int32, first_G bool)``, G = L // R slots, those past the
    documents' groups unused (start 0)."""
    lengths, total = [], 0
    while total < num_tokens:
        n = min(int(torch.randint(1, 3 * ratio, ())), num_tokens - total)
        lengths.append(n)
        total += n
    cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    positions = torch.cat(
        [
            torch.arange(p, p + n)
            for n in lengths
            for p in [int(torch.randint(0, MAX_CONTEXT_LENGTH - n + 1, ()))]
        ]
    )
    counts = torch.diff(cu) // ratio
    cu_compressed = torch.nn.functional.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    slots = torch.arange(num_tokens // ratio, dtype=torch.int32)
    doc = torch.searchsorted(cu_compressed[1:], slots, right=True, out_int32=True)
    group = slots - cu_compressed[doc]
    start = torch.where(slots < cu_compressed[-1], cu[doc] + group * ratio, 0)
    return positions.cuda(), start.to(torch.int32).cuda(), (group == 0).cuda()


class TestDeepSeekV4CompressorPool(OpContract, unittest.TestCase):
    OP = staticmethod(op.deepseek_v4_compressor_pool)
    NATIVE = staticmethod(op.native_deepseek_v4_compressor_pool)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    # The group slots (start_G, first_G) are the op's tokens; kv, score and
    # positions are indexed through them, as the cache is by position.
    NON_TOKEN_PRIMALS = (0, 1, 2, 3, 6, 7)

    def model_case(self, model, dims, num_tokens):
        # At least one group: Compressor returns early below R tokens, without
        # calling the function.
        return (max(num_tokens, dims["R"]), model, dims)

    def make_inputs(self, case, seed=0):
        num_tokens, _, dims = case
        ratio, d, rd = dims["R"], dims["head_dim"], dims["rope_head_dim"]
        c = 2 * d if ratio == 4 else d
        torch.manual_seed(seed)
        positions_L, start_G, first_G = _groups(num_tokens, ratio)
        # The fp32 wkv and wgate projections, ape (trunc_normal std 0.02), and
        # the norm weight in the stream dtype (FSDP's mixed precision).
        kv_LC = torch.randn(num_tokens, c, device="cuda")
        score_LC = torch.randn(num_tokens, c, device="cuda")
        ape_RC = 0.02 * torch.randn(ratio, c, device="cuda")
        norm_weight_D = (1 + 0.1 * torch.randn(d, device="cuda")).bfloat16()
        primals = [
            kv_LC.requires_grad_(True),
            score_LC.requires_grad_(True),
            ape_RC.requires_grad_(True),
            positions_L,
            start_G,
            first_G,
            norm_weight_D.requires_grad_(True),
            complex_cache(rd),
        ]
        tangent_GD = torch.randn(
            start_G.shape[0], d, device="cuda", dtype=torch.bfloat16
        )
        return primals, [tangent_GD]

    def scalars(self, case):
        _, _, dims = case
        return {
            "norm_eps": op.NORM_EPS,
            "overlap": dims["R"] == 4,
            "head_dim": dims["head_dim"],
            "rope_head_dim": dims["rope_head_dim"],
            "dtype": torch.bfloat16,
        }

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v4 import compressor

        if not hasattr(compressor, "_compress_pool"):
            return None  # torchtitan without the kernel override point
        from torchtitan.models.common.nn_modules import RMSNorm
        from torchtitan.models.common.rope import ComplexRoPE

        pool = inspect.unwrap(compressor._compress_pool)
        rope_forward = inspect.unwrap(ComplexRoPE.forward)

        class Pool(torch.nn.Module):
            """The function with torchtitan's norm and rope modules."""

            def __init__(self, head_dim, rope_head_dim, norm_eps, rope_cache_PF):
                super().__init__()
                with torch.device("cuda"):
                    self.norm = RMSNorm.Config(
                        normalized_shape=head_dim, eps=norm_eps
                    ).build()
                    self.rope = ComplexRoPE.Config(
                        dim=rope_head_dim, max_context_length=rope_cache_PF.shape[0]
                    ).build()
                # The eager forward, outside its local_compile region.
                self.rope.forward = types.MethodType(rope_forward, self.rope)
                self.rope.cache = rope_cache_PF

            def forward(self, *tensors, **kw):
                return pool(*tensors, norm=self.norm, rope=self.rope, **kw)

        def reference(
            kv_LC,
            score_LC,
            ape_RC,
            positions_L,
            start_G,
            first_G,
            norm_weight_D,
            rope_cache_PF,
            *,
            norm_eps,
            overlap,
            head_dim,
            rope_head_dim,
            dtype,
        ):
            module = Pool(head_dim, rope_head_dim, norm_eps, rope_cache_PF)
            return torch.func.functional_call(
                module,
                {"norm.weight": norm_weight_D},
                (kv_LC, score_LC, ape_RC, positions_L, start_G, first_G),
                dict(
                    overlap=overlap,
                    head_dim=head_dim,
                    rope_head_dim=rope_head_dim,
                    dtype=dtype,
                ),
            )

        return reference


if __name__ == "__main__":
    unittest.main()

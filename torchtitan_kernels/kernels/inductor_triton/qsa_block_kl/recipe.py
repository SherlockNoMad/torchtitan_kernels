# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.qsa_block_kl import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_qsa_block_kl,
)

REFERENCE = native_qsa_block_kl
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# Inductor's default math (fast exp, log and division), as torch.compile runs
# torchtitan's region: nothing here is bitwise with eager anyway (the
# reductions sum in Inductor's order), and strict_pointwise's eager math takes
# 1.5-1.8x torch.compile's time.
INDUCTOR_CONFIG = {"triton.prefer_nd_tiling": True}

# Every model selects 512 blocks, fewer only in a microbatch shorter than the
# token budget. Compiled with 512 static, a token's scores fit in registers
# instead of a loop: fp32_512_blocks pins them. It also declares the token
# count a multiple of 16, so the loss's sum over tokens (one program looping
# over them) loads 16 bytes at a time (1.6x faster at 256k tokens). fp32 has
# both dims symbolic, so it covers every other token count and block count up
# to 2^31 - 1 elements, and is compiled at sizes only it fits. Sizes are the
# hints Inductor picks the reductions' launch configs for.
SPECIALIZATIONS = {
    "fp32": dict(num_tokens=4096, num_selected=256),
    "fp32_512_blocks": dict(num_tokens=16384, num_selected=512),
}
SPECIALIZATION_STATIC_DIMS = {"fp32_512_blocks": ((0, 1), (1, 1))}
SPECIALIZATION_MULTIPLE_OF = {"fp32_512_blocks": {(0, 0): 16}}

# Every model's block count at 4k to 256k tokens.
TUNE_CASES = [
    dict(num_tokens=t, num_selected=b)
    for b in sorted({d["B"] for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
]

VERIFY_CASES = [
    dict(num_tokens=t, num_selected=b)
    for t, b in [(2, 512), (129, 512), (4096, 512), (1000, 64), (7, 3), (300, 37)]
]


def make_primals(*, num_tokens: int, num_selected: int) -> list[torch.Tensor]:
    """``scores_QB`` and ``teacher_QB`` as the QSA indexer produces them.

    Each token uses its first slots (the first token all, the last none, as
    padding); unused slots hold -inf scores and zero teacher weight, and some
    used blocks get no teacher weight either.
    """
    num_used_Q = torch.randint(num_selected + 1, (num_tokens,), device="cuda")
    num_used_Q[0], num_used_Q[-1] = num_selected, 0
    used_QB = torch.arange(num_selected, device="cuda") < num_used_Q[:, None]
    # Head-summed ReLU scores: non-negative, -inf in unused slots.
    scores_QB = (
        torch.randn(num_tokens, num_selected, device="cuda")
        .abs_()
        .mul_(4)
        .masked_fill_(~used_QB, -torch.inf)
        .requires_grad_(True)
    )
    # Max-pooled head-mean attention probabilities: 0 in unused slots, and some
    # blocks get none of the attention.
    teacher_QB = torch.rand(num_tokens, num_selected, device="cuda") * used_QB
    teacher_QB[torch.rand_like(teacher_QB) < 1 / 16] = 0.0
    teacher_QB /= num_selected
    return [scores_QB, teacher_QB]

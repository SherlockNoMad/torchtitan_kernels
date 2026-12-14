# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``tools/dump_local_compile.py`` generates this kernel."""

import torch

from torchtitan.models.common.activation import SwiGLU

LOCAL_COMPILE_REGION = "fused_binary_activation"
KERNEL_OVERRIDE = "fused_binary_activation"

SPECIALIZATIONS = {
    # llama3 debugmodel (torchtitan_recipes/tests/models/llama3.py): 8 x 2048
    # tokens per microbatch, FFN hidden dim 768, bf16 under autocast.
    "t16384_f768_bf16": dict(num_tokens=16384, hidden_dim=768, dtype=torch.bfloat16),
    # Half the tokens of the above, for the batch-invariance test.
    "t8192_f768_bf16": dict(num_tokens=8192, hidden_dim=768, dtype=torch.bfloat16),
    # Llama 3 8B FFN hidden dim at 8192 tokens.
    "t8192_f14336_bf16": dict(num_tokens=8192, hidden_dim=14336, dtype=torch.bfloat16),
}


def make_primals(
    *, num_tokens: int, hidden_dim: int, dtype: torch.dtype
) -> list[torch.Tensor]:
    """The region's tensor inputs, in Inductor's forward order: ``gate_up [T, 2, F]``."""
    gate_up = torch.randn(num_tokens, 2, hidden_dim, device="cuda", dtype=dtype)
    return [gate_up.requires_grad_(True)]


def call_region(primals: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Run the region; under ``local_compile`` this is the compiled region."""
    (gate_up,) = primals
    return (SwiGLU(SwiGLU.Config())(gate_up),)

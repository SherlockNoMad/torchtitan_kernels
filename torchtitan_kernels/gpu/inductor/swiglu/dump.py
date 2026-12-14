# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.gpu.inductor.dump_local_compile`` generates this kernel."""

import inspect

import torch

from torchtitan.models.common.activation import BinaryActivationFn, SwiGLU

LOCAL_COMPILE_REGION = "fused_binary_activation"
KERNEL_OVERRIDE = "fused_binary_activation"

# Inductor config applied while compiling the region, on top of its own
# local_compile options. strict_pointwise makes pointwise code round and compute
# as CUDA eager does (bf16 rounding between ops, accurate exp and division), so
# the kernel is bitwise identical to eager. Without it, ~27% of bf16 outputs and
# gradients differ from eager by one rounding step.
INDUCTOR_CONFIG = {"strict_pointwise": True}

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
    """Run the region, compiled by ``local_compile``."""
    (gate_up,) = primals
    return (SwiGLU(SwiGLU.Config())(gate_up),)


def call_eager(primals: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Run the eager reference: the region's body, without ``torch.compile``."""
    (gate_up,) = primals
    reference = inspect.unwrap(BinaryActivationFn.__call__)
    return (reference(SwiGLU(SwiGLU.Config()), gate_up),)

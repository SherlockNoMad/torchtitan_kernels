# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import struct

import torch

from torchtitan_kernels.interfaces.flux_cat_attn_gelu import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_flux_cat_attn_gelu,
)

REFERENCE = native_flux_cat_attn_gelu
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (fp32
# math, one bf16 rounding). avoid_32bit_indexing_guards indexes with int64
# wherever a size can't be proven to fit in int32, so each specialization runs
# every size (AGENTS.md, index width).
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "avoid_32bit_indexing_guards": True,
}


def _fp32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


# ATen's tanh-GELU constants (ActivationGeluKernel.cu), as fp32: kBeta
# (M_SQRT2 * M_2_SQRTPI * 0.5), kKappa, and 3 * kKappa as its fp32 product
# (which differs from the fp32 rounding of the double 3 * 0.044715).
_K_BETA = _fp32(1.41421356237309504880 * 1.12837916709551257390 * 0.5)
_K_KAPPA = _fp32(0.044715)
_K_3KAPPA = _fp32(3.0 * _K_KAPPA)


def _fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    # Inductor lowers addcmul(c, a, b) to fma(a, b, c).
    return torch.addcmul(c, a, b)


# ATen's CUDA GELU kernels compute in fp32, and nvcc contracts some of their
# multiply-adds into fmas; Inductor's decompositions (torch._decomp) compute
# the same formulas without them (the frozen kernels compile without fp
# fusion), and differ from eager in the fp32 result of 3 of the 65280 finite
# bf16 inputs forward and 331 backward. These put fmas at the multiply-adds
# that reproduce eager (of the 16 placements in the backward, only this one
# does), and match eager's fp32 result at every finite bf16 input.
# TODO: Inductor's strict_pointwise should compute these as eager does; drop
# these then.


def _gelu(x: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    if approximate != "tanh":
        return NotImplemented
    x_f = x.float()
    x_cube = x_f * x_f * x_f
    inner = _K_BETA * _fma(x_cube, torch.full_like(x_f, _K_KAPPA), x_f)
    return (0.5 * x_f * (1 + torch.tanh(inner))).to(x.dtype)


def _gelu_backward(
    grad: torch.Tensor, x: torch.Tensor, approximate: str = "none"
) -> torch.Tensor:
    if approximate != "tanh":
        return NotImplemented
    x_f = x.float()
    one = torch.ones_like(x_f)
    x_sq = x_f * x_f
    x_cube = x_sq * x_f
    inner = _K_BETA * _fma(x_cube, torch.full_like(x_f, _K_KAPPA), x_f)
    tanh_inner = torch.tanh(inner)
    left = 0.5 * x_f
    left_derivative = 0.5 * (1 + tanh_inner)
    tanh_derivative = _fma(-tanh_inner, tanh_inner, one)
    inner_derivative = _K_BETA * _fma(x_sq, torch.full_like(x_f, _K_3KAPPA), one)
    right_derivative = left * tanh_derivative * inner_derivative
    return (grad.float() * (left_derivative + right_derivative)).to(grad.dtype)


DECOMPOSITIONS = {
    torch.ops.aten.gelu.default: _gelu,
    torch.ops.aten.gelu_backward.default: _gelu_backward,
}


def _case(num_images: int, seq_len: int, model_dim: int, hidden_dim: int) -> dict:
    return dict(
        num_images=num_images,
        seq_len=seq_len,
        model_dim=model_dim,
        hidden_dim=hidden_dim,
    )


# Every dim is symbolic, and mlp_BLF's row stride too, so one specialization
# covers every image count, sequence length, model dim and MLP width. Its sizes
# are the hints Inductor picks launch configs for (flux-dev).
SPECIALIZATIONS = {"bf16": _case(32, 768, 3072, 12288)}

# Shapes the launch configs are tuned at: every recipe's dims at 4k to 256k
# tokens (B = tokens // L images).
TUNE_CASES = [
    _case(max(2, t // d["L"]), d["L"], d["D"], d["F"])
    for d in sorted(
        {tuple(sorted(d.items())): d for d in MODEL_DIMS.values()}.values(),
        key=str,
    )
    for t in (2**i for i in range(12, 19))
]

# Image counts, sequence lengths and widths other than the specialization's
# hints.
VERIFY_CASES = [
    _case(*shape)
    for shape in [
        (2, 2, 2, 2),
        (3, 129, 1536, 6144),
        (4, 256, 1536, 6144),
        (5, 7, 48, 192),
        (64, 512, 3072, 12288),
        (7, 1000, 40, 24),
    ]
]


def make_primals(
    *, num_images: int, seq_len: int, model_dim: int, hidden_dim: int
) -> list[torch.Tensor]:
    """``attn_BLD``, contiguous (the attention output), and ``mlp_BLF``, the
    last F columns of ``linear1``'s ``[B, L, 3 * D + F]`` output (after q, k
    and v), as ``SingleStreamBlock`` passes them. Both take a gradient."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    attn_BLD = torch.randn(num_images, seq_len, model_dim, **kw)
    linear1_BLC = torch.randn(num_images, seq_len, 3 * model_dim + hidden_dim, **kw)
    # detach: the view becomes a leaf.
    mlp_BLF = linear1_BLC[..., 3 * model_dim :].detach()
    return [attn_BLD.requires_grad_(True), mlp_BLF.requires_grad_(True)]

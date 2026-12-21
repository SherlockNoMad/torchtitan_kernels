# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``flux_apply_rope`` that match its native reference bit
for bit on the validated environment below.

Dims: B images, L tokens per image, T = B * L tokens, H heads, K = 128
channels per head, P = K / 2 channel pairs; I and J index a pair's 2x2
matrix ``M = freqs_cis[b, l, 0, p]`` by row and column.

Native promotes ``x`` and ``M`` to fp32 and computes ``out[2p + i] =
M[i, 0] * x[2p] + M[i, 1] * x[2p + 1]``: each product rounded to fp32, then
the sum, then the result to bf16. Its backward forms ``M[0, j] * g[2p] +
M[1, j] * g[2p + 1]`` the same way (the sum over the broadcast I), adds the
+0 that the select backward of the pair's other channel fills in (so a -0
comes out +0), and rounds to bf16.

One program rotates TB tokens by HB heads of both the queries and the keys,
reading each token's 64 matrices once for its HB heads of both tensors. It
loads and stores rows of 128 channels as 16-byte vectors; a channel pair sits
in one thread and splits in registers. A token's head blocks are consecutive
programs, so its ``freqs_cis`` comes from DRAM once.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103), Triton 3.9.0.
"""

import math

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, TritonLauncher

HEAD_DIM = 128

# 16 (token, head) rows of 128 channels per program: 2048 elements of each
# tensor, 16 per thread at 4 warps. Tuned on GB300 (at the elementwise
# bandwidth from 64k tokens); it doesn't change the bits.
_ROWS_PER_PROGRAM = 16
_MAX_HEADS_PER_PROGRAM = 8
_NUM_WARPS = 4
# No fma, and no flush of fp32 denormals: each product rounds as eager's.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@TritonLauncher
@triton.jit
def _forward_kernel(
    XQ,
    XK,
    FREQS,
    OUT_Q,
    OUT_K,
    num_tokens,
    H: tl.constexpr,
    TB: tl.constexpr,
    HB: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tokens_T = (pid // (H // HB)) * TB + tl.arange(0, TB)
    heads_H = (pid % (H // HB)) * HB + tl.arange(0, HB)
    mask_T = tokens_T < num_tokens
    freqs_TF = tl.load(
        FREQS + tokens_T[:, None] * (4 * 64) + tl.arange(0, 4 * 64)[None, :],
        mask=mask_T[:, None],
    )
    rows_TH = tokens_T[:, None] * H + heads_H[None, :]
    offs_THK = rows_TH[:, :, None] * 128 + tl.arange(0, 128)[None, None, :]
    mask_T11 = mask_T[:, None, None]
    xq_THK = tl.load(XQ + offs_THK, mask=mask_T11).to(tl.float32)
    xk_THK = tl.load(XK + offs_THK, mask=mask_T11).to(tl.float32)
    # After every load is issued: the matrices change layout through shared
    # memory, whose barriers would hold back loads issued after them.
    # M[p, i, 0] and M[p, i, 1]
    m0_TPI, m1_TPI = tl.split(tl.reshape(freqs_TF.to(tl.float32), [TB, 64, 2, 2]))
    m0_T1PI = m0_TPI[:, None, :, :]
    m1_T1PI = m1_TPI[:, None, :, :]
    q0_THP, q1_THP = tl.split(tl.reshape(xq_THK, [TB, HB, 64, 2]))
    k0_THP, k1_THP = tl.split(tl.reshape(xk_THK, [TB, HB, 64, 2]))
    out_q_THPI = m0_T1PI * q0_THP[:, :, :, None] + m1_T1PI * q1_THP[:, :, :, None]
    out_k_THPI = m0_T1PI * k0_THP[:, :, :, None] + m1_T1PI * k1_THP[:, :, :, None]
    out_q_THK = tl.reshape(out_q_THPI, [TB, HB, 128]).to(tl.bfloat16)
    out_k_THK = tl.reshape(out_k_THPI, [TB, HB, 128]).to(tl.bfloat16)
    tl.store(OUT_Q + offs_THK, out_q_THK, mask=mask_T11)
    tl.store(OUT_K + offs_THK, out_k_THK, mask=mask_T11)


@TritonLauncher
@triton.jit
def _backward_kernel(
    GRAD_Q,
    GRAD_K,
    FREQS,
    GRAD_XQ,
    GRAD_XK,
    num_tokens,
    H: tl.constexpr,
    TB: tl.constexpr,
    HB: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tokens_T = (pid // (H // HB)) * TB + tl.arange(0, TB)
    heads_H = (pid % (H // HB)) * HB + tl.arange(0, HB)
    mask_T = tokens_T < num_tokens
    freqs_TF = tl.load(
        FREQS + tokens_T[:, None] * (4 * 64) + tl.arange(0, 4 * 64)[None, :],
        mask=mask_T[:, None],
    )
    rows_TH = tokens_T[:, None] * H + heads_H[None, :]
    offs_THK = rows_TH[:, :, None] * 128 + tl.arange(0, 128)[None, None, :]
    mask_T11 = mask_T[:, None, None]
    gq_THK = tl.load(GRAD_Q + offs_THK, mask=mask_T11).to(tl.float32)
    gk_THK = tl.load(GRAD_K + offs_THK, mask=mask_T11).to(tl.float32)
    # After every load is issued, as in the forward.
    freqs_TPJI = tl.permute(
        tl.reshape(freqs_TF.to(tl.float32), [TB, 64, 2, 2]), (0, 1, 3, 2)
    )
    # M[p, 0, j] and M[p, 1, j]
    m0_TPJ, m1_TPJ = tl.split(freqs_TPJI)
    m0_T1PJ = m0_TPJ[:, None, :, :]
    m1_T1PJ = m1_TPJ[:, None, :, :]
    q0_THP, q1_THP = tl.split(tl.reshape(gq_THK, [TB, HB, 64, 2]))
    k0_THP, k1_THP = tl.split(tl.reshape(gk_THK, [TB, HB, 64, 2]))
    # + 0.0: the select backward's fill, which turns -0 into +0.
    grad_q_THPJ = (
        m0_T1PJ * q0_THP[:, :, :, None] + m1_T1PJ * q1_THP[:, :, :, None]
    ) + 0.0
    grad_k_THPJ = (
        m0_T1PJ * k0_THP[:, :, :, None] + m1_T1PJ * k1_THP[:, :, :, None]
    ) + 0.0
    grad_q_THK = tl.reshape(grad_q_THPJ, [TB, HB, 128]).to(tl.bfloat16)
    grad_k_THK = tl.reshape(grad_k_THPJ, [TB, HB, 128]).to(tl.bfloat16)
    tl.store(GRAD_XQ + offs_THK, grad_q_THK, mask=mask_T11)
    tl.store(GRAD_XK + offs_THK, grad_k_THK, mask=mask_T11)


def covers(xq, xk, freqs_cis) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 ``xq`` and
    ``xk`` of one shape ``[B, L, H, 128]`` with B, L, H >= 1, and a contiguous
    bf16 or fp32 ``freqs_cis`` ``[B, L, 1, 64, 2, 2]`` that takes no
    gradient."""
    return (
        xq.dtype == torch.bfloat16
        and xk.dtype == torch.bfloat16
        and freqs_cis.dtype in (torch.bfloat16, torch.float32)
        and xq.dim() == 4
        and xq.shape == xk.shape
        and xq.shape[-1] == HEAD_DIM
        and xq.numel() > 0
        and freqs_cis.shape == (*xq.shape[:2], 1, HEAD_DIM // 2, 2, 2)
        and not freqs_cis.requires_grad
        and xq.is_contiguous()
        and xk.is_contiguous()
        and freqs_cis.is_contiguous()
    )


def _launch(kernel, a_BLHK, b_BLHK, freqs_cis):
    num_images, seq_len, num_heads, _ = a_BLHK.shape
    num_tokens = num_images * seq_len
    # The largest power of two that divides H, up to 8: no partial head
    # blocks (H = 24 and 12 in the Flux recipes take 8 and 4).
    heads = math.gcd(num_heads, _MAX_HEADS_PER_PROGRAM)
    tokens = _ROWS_PER_PROGRAM // heads
    out_a = torch.empty_like(a_BLHK)
    out_b = torch.empty_like(b_BLHK)
    grid = (cdiv(num_tokens, tokens) * (num_heads // heads),)
    kernel[grid](
        a_BLHK,
        b_BLHK,
        freqs_cis,
        out_a,
        out_b,
        num_tokens,
        H=num_heads,
        TB=tokens,
        HB=heads,
        num_warps=_NUM_WARPS,
        **_OPTIONS,
    )
    return out_a, out_b


def forward(xq, xk, freqs_cis):
    """The rotated queries and keys, bf16 ``[B, L, H, 128]``."""
    return _launch(_forward_kernel, xq, xk, freqs_cis)


def backward(grad_q, grad_k, freqs_cis):
    """The gradients of ``xq`` and ``xk`` from the contiguous output
    gradients."""
    return _launch(_backward_kernel, grad_q, grad_k, freqs_cis)

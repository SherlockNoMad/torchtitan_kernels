# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``flux_cat_attn_gelu`` that match its native reference
bit for bit on the validated environment below.

Dims: B images, L tokens per image, D model dim (``attn_BLD``'s columns), F
MLP hidden dim (``mlp_BLF``'s columns), C = D + F output columns.

Native writes ``gelu_tanh(mlp_BLF)`` with ATen's CUDA GELU kernel, which
computes in fp32 with some multiply-adds contracted into fmas, then copies it
and ``attn_BLD`` into the output. Its backward passes ``grad_out[..., :D]``
on as ``attn_BLD``'s gradient (a view) and writes ATen's GELU backward of
``grad_out[..., D:]`` for ``mlp_BLF``. These kernels compute the same fp32
formulas, with fmas exactly where nvcc put them (the ``inductor_triton``
recipe's placements, which match eager at every finite bf16 input), and
compile with ``enable_fp_fusion=False`` (no other fma) and
``enable_reflect_ftz=False`` (subnormals kept). ``_tanh`` is libdevice's
``tanhf`` written out op for op, so that Triton pairs its multiply-adds into
f32x2 instructions: both kernels are bound by instruction issue as much as by
DRAM.

- Forward: one launch. A program writes TB rows of a CB-column block of the
  output: a block of ``attn_BLD``'s columns (a copy, every row's load issued
  before any store) or of ``mlp_BLF``'s (GELU, a software-pipelined loop
  over the rows).
- Backward: one launch, TB rows of a CB-column block of ``mlp_BLF``'s
  gradient, a software-pipelined loop over the rows.

Rows load and store as 16-byte vectors (8 bf16 columns per thread) when D, F
and the row strides are multiples of 8 (every Flux call site).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103), Triton 3.9.0.
"""

import struct

import torch
import triton
import triton.language as tl


def _fp32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


# ATen's tanh-GELU constants (ActivationGeluKernel.cu), as fp32: kBeta
# (M_SQRT2 * M_2_SQRTPI * 0.5), kKappa, and 3 * kKappa as its fp32 product
# (which differs from the fp32 rounding of the double 3 * 0.044715).
_K_BETA = tl.constexpr(_fp32(1.41421356237309504880 * 1.12837916709551257390 * 0.5))
_K_KAPPA = tl.constexpr(_fp32(0.044715))
_K_3KAPPA = tl.constexpr(_fp32(3.0 * _fp32(0.044715)))

# Launch shapes, tuned on GB300; they don't change the bits. 1024 columns
# are one 16-byte vector per thread at 4 warps. The backward takes 8 rows
# per program below 2^27 elements (more programs for a small batch) and 16
# from there.
_COLUMNS = 1024
_WARPS = 4
_FORWARD_ROWS = 8
_BACKWARD_ROWS_SMALL = 8
_BACKWARD_ROWS = 16
_BACKWARD_SMALL = 2**27
# Rows in flight per program in the pipelined loops.
_STAGES = 4
# No fma but the explicit ones, and no flush of fp32 subnormals.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@triton.jit
def _ex2_approx_ftz(x):
    return tl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _rcp_approx_ftz(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _tanh(x):
    # libdevice's tanhf (Triton 3.9's libdevice.tanh), op for op, with its
    # ex2 and rcp approximations: for |x| >= 0.6, 1 - 2 / (2^(2 |x| / ln 2)
    # + 1) with x's sign, else an odd polynomial. libdevice also selects 1
    # for |x| >= 9.0109, which the formula already gives: identical at all
    # 2^32 fp32 inputs on GB300.
    # TODO: call libdevice.tanh once Triton pairs the fp32 math of libdevice
    # calls into f32x2 instructions (it emits them one element at a time).
    a = tl.abs(x)
    r = _rcp_approx_ftz(_ex2_approx_ftz(a * 2.885390043258667) + 1.0)
    sign = x.to(tl.int32, bitcast=True) & -2147483648
    big = tl.fma(r, -2.0, 1.0)
    big = (big.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)
    s = x * x
    p = tl.fma(s, 0.01573968306183815, -0.05230396240949631)
    p = tl.fma(p, s, 0.13315297663211823)
    p = tl.fma(p, s, -0.33332768082618713)
    p = tl.fma(p, s, 0.0)
    small = tl.fma(p, x, x)
    return tl.where(a >= 0.6000000238418579, big, small)


@triton.jit
def _block(L, N: tl.constexpr, TB: tl.constexpr, CB: tl.constexpr):
    # program p: column block p % NC of row block (p // NC) % NR of image
    # p // (NC * NR), NC = cdiv(N, CB) and NR = cdiv(L, TB). Returns the
    # image, the block's first row, its row count and its column block.
    NC: tl.constexpr = (N + CB - 1) // CB
    p = tl.program_id(0)
    num_row_blocks = tl.cdiv(L, TB)
    b = (p // NC // num_row_blocks).to(tl.int64)
    row0 = ((p // NC) % num_row_blocks) * TB
    return b, row0.to(tl.int64), tl.minimum(TB, L - row0), p % NC


@triton.jit
def _forward_kernel(
    ATTN,
    MLP,
    OUT,
    L,
    attn_strides,
    mlp_strides,
    D: tl.constexpr,
    F: tl.constexpr,
    TB: tl.constexpr,
    CB: tl.constexpr,
    STAGES: tl.constexpr,
):
    # Column blocks: NCA over attn_BLD's D columns, then over mlp_BLF's F.
    NCA: tl.constexpr = (D + CB - 1) // CB
    b, row0, n, c = _block(L, NCA * CB + F, TB, CB)
    out = OUT + (b * L + row0) * (D + F)
    # Each branch names its own values: Triton unifies a name assigned in
    # both branches.
    if c < NCA:
        cols_a = c * CB + tl.arange(0, CB)
        a_ptr = ATTN + b * attn_strides[0] + row0 * attn_strides[1] + cols_a
        if D % CB == 0:
            mask_a = None
        else:
            mask_a = cols_a < D
        if n == TB:
            vals = ()
            for i in tl.static_range(TB):
                vals += (tl.load(a_ptr + i * attn_strides[1], mask=mask_a),)
            for i in tl.static_range(TB):
                tl.store(out + i * (D + F) + cols_a, vals[i], mask=mask_a)
        else:  # the last rows of an image
            for i in range(n):
                a = tl.load(a_ptr + i * attn_strides[1], mask=mask_a)
                tl.store(out + i * (D + F) + cols_a, a, mask=mask_a)
    else:
        cols_g = (c - NCA) * CB + tl.arange(0, CB)
        if F % CB == 0:
            mask_g = None
        else:
            mask_g = cols_g < F
        x_ptr = MLP + b * mlp_strides[0] + row0 * mlp_strides[1] + cols_g
        for i in tl.range(0, n, num_stages=STAGES):
            x = tl.load(x_ptr + i * mlp_strides[1], mask=mask_g).to(tl.float32)
            x_cube = x * x * x
            inner = _K_BETA * tl.fma(x_cube, _K_KAPPA, x)
            y = (0.5 * x) * (1.0 + _tanh(inner))
            tl.store(out + i * (D + F) + D + cols_g, y.to(tl.bfloat16), mask=mask_g)


@triton.jit
def _backward_kernel(
    GRAD,
    MLP,
    GRAD_MLP,
    L,
    grad_strides,
    mlp_strides,
    D: tl.constexpr,
    F: tl.constexpr,
    TB: tl.constexpr,
    CB: tl.constexpr,
    STAGES: tl.constexpr,
):
    b, row0, n, c = _block(L, F, TB, CB)
    cols = c * CB + tl.arange(0, CB)
    if F % CB == 0:
        mask = None
    else:
        mask = cols < F
    g_ptr = GRAD + b * grad_strides[0] + row0 * grad_strides[1] + D + cols
    x_ptr = MLP + b * mlp_strides[0] + row0 * mlp_strides[1] + cols
    out = GRAD_MLP + (b * L + row0) * F + cols
    for i in tl.range(0, n, num_stages=STAGES):
        g = tl.load(g_ptr + i * grad_strides[1], mask=mask).to(tl.float32)
        x = tl.load(x_ptr + i * mlp_strides[1], mask=mask).to(tl.float32)
        x_sq = x * x
        x_cube = x_sq * x
        inner = _K_BETA * tl.fma(x_cube, _K_KAPPA, x)
        tanh_inner = _tanh(inner)
        left = 0.5 * x
        tanh_derivative = tl.fma(-tanh_inner, tanh_inner, 1.0)
        inner_derivative = _K_BETA * tl.fma(x_sq, _K_3KAPPA, 1.0)
        right_derivative = left * tanh_derivative * inner_derivative
        # left_derivative + right_derivative, left_derivative = 0.5 * (1 +
        # tanh_inner): halving 1 + tanh_inner (0 or at least 2^-24) is exact,
        # so the fma rounds once, as the add does.
        derivative = tl.fma(0.5, 1.0 + tanh_inner, right_derivative)
        tl.store(out + i * F, (g * derivative).to(tl.bfloat16), mask=mask)


def covers(attn_BLD, mlp_BLF) -> bool:
    """Whether these kernels take the inputs: bf16 ``attn_BLD`` ``[B, L, D]``
    and ``mlp_BLF`` ``[B, L, F]`` with unit stride along the last dim (any
    other strides) and B, L, D, F >= 1."""
    return (
        attn_BLD.dtype == mlp_BLF.dtype == torch.bfloat16
        and attn_BLD.dim() == mlp_BLF.dim() == 3
        and attn_BLD.shape[:2] == mlp_BLF.shape[:2]
        and attn_BLD.numel() > 0
        and mlp_BLF.numel() > 0
        and attn_BLD.stride(2) == mlp_BLF.stride(2) == 1
    )


def forward(attn_BLD, mlp_BLF):
    """``cat(attn_BLD, gelu_tanh(mlp_BLF))``, a contiguous bf16 ``[B, L, C]``."""
    b, seq_len, d = attn_BLD.shape
    f = mlp_BLF.shape[2]
    out_BLC = attn_BLD.new_empty(b, seq_len, d + f)
    num_cols = triton.cdiv(d, _COLUMNS) + triton.cdiv(f, _COLUMNS)
    grid = (b * triton.cdiv(seq_len, _FORWARD_ROWS) * num_cols,)
    _forward_kernel[grid](
        attn_BLD,
        mlp_BLF,
        out_BLC,
        seq_len,
        attn_BLD.stride()[:2],
        mlp_BLF.stride()[:2],
        D=d,
        F=f,
        TB=_FORWARD_ROWS,
        CB=_COLUMNS,
        STAGES=_STAGES,
        num_warps=_WARPS,
        **_OPTIONS,
    )
    return out_BLC


def backward(grad_BLC, mlp_BLF):
    """``mlp_BLF``'s gradient, a contiguous bf16 ``[B, L, F]``, from the output
    gradient ``grad_BLC`` (unit stride along C)."""
    b, seq_len, f = mlp_BLF.shape
    d = grad_BLC.shape[2] - f
    grad_mlp_BLF = mlp_BLF.new_empty(b, seq_len, f)
    rows = _BACKWARD_ROWS_SMALL if mlp_BLF.numel() < _BACKWARD_SMALL else _BACKWARD_ROWS
    grid = (b * triton.cdiv(seq_len, rows) * triton.cdiv(f, _COLUMNS),)
    _backward_kernel[grid](
        grad_BLC,
        mlp_BLF,
        grad_mlp_BLF,
        seq_len,
        grad_BLC.stride()[:2],
        mlp_BLF.stride()[:2],
        D=d,
        F=f,
        TB=rows,
        CB=_COLUMNS,
        STAGES=_STAGES,
        num_warps=_WARPS,
        **_OPTIONS,
    )
    return grad_mlp_BLF

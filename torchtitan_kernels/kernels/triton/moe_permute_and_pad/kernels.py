# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``moe_permute_and_pad`` and ``moe_unpermute_and_unpad``,
bitwise with native.

The padded permute and its inverse move rows between the rank-major order
of the received rows and the padded expert-major order of the grouped GEMM,
by the permuted indices ``perm`` (the input row of each padded row, -1 for
padding):

- ``_layout_kernel`` (one program) turns the rank-major counts into the
  group sizes and a table of the segments in expert-major order: each
  segment's first padded row, first input row and count.
- ``_index_kernel`` finds ``perm[p]``: p's segment is the last whose first
  padded row is at or before p (a binary search of the table); p is real if
  it falls within the segment's count.
- ``_gather_kernel``: ``out[p] = src[perm[p]]``, a zero row where
  ``perm[p] = -1``. The permute's forward and the unpermute's backward.
- ``_scatter_kernel``: ``out[perm[p]] = src[p]`` where ``perm[p] >= 0``.
  The unpermute's forward, and the permute's backward, which adds the row to
  +0.0 as the reference's accumulating ``index_put`` does (a -0.0 becomes
  +0.0; a NaN comes out as the add makes it). Each output row is written
  once: ``perm`` holds every input row once.

The row kernels run over the flattened rows, 2048 elements per program (D is
a compile-time constant, so the row of an element is a multiply and shift).

Copies, integer work and the one add only (``enable_fp_fusion=False``,
``enable_reflect_ftz=False`` anyway). Indexing is int64.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl

_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)

DTYPES = (torch.bfloat16, torch.float16, torch.float32)
COUNT_DTYPES = (torch.int32, torch.int64)
MAX_SEGMENTS = 4096

# Launch shapes (tuned on GB300): the row kernels take 2048 elements of the
# flattened rows per program, 16 per thread; the index kernel 1024 rows.
_XBLOCK = 2048
_WARPS = 4
_INDEX_BLOCK = 1024


def _round_up(x: int, y: int) -> int:
    return (x + y - 1) // y * y


def padded_rows(num_rows: int, num_local_experts: int, pad_multiple: int) -> int:
    """P, the padded rows: a bound on the groups' total set by the shapes."""
    return _round_up(num_rows + num_local_experts * pad_multiple, pad_multiple)


def _rows_ok(x_RD: torch.Tensor) -> bool:
    return (
        x_RD.is_cuda
        and x_RD.dim() == 2
        and x_RD.dtype in DTYPES
        and (x_RD.shape[1] <= 1 or x_RD.stride(1) == 1)
    )


def covers_permute(
    routed_input_RD: torch.Tensor,
    counts_E: torch.Tensor,
    ep_size: int,
    pad_multiple: int,
) -> bool:
    """Whether the permute kernels take these inputs: CUDA rows ``[R, D]`` in
    bf16, fp16 or fp32 with contiguous rows; contiguous int32 or int64 counts
    ``[EP * e]`` on the same device, at most 4096; EP >= 1 dividing them;
    ``pad_multiple >= 1``."""
    return (
        _rows_ok(routed_input_RD)
        and counts_E.device == routed_input_RD.device
        and counts_E.dim() == 1
        and counts_E.dtype in COUNT_DTYPES
        and counts_E.is_contiguous()
        and 1 <= counts_E.shape[0] <= MAX_SEGMENTS
        and ep_size >= 1
        and counts_E.shape[0] % ep_size == 0
        and pad_multiple >= 1
    )


def covers_unpermute(
    routed_output_PD: torch.Tensor, permuted_indices_P: torch.Tensor, num_rows: int
) -> bool:
    """Whether the unpermute kernels take these inputs: CUDA rows ``[P, D]``
    in bf16, fp16 or fp32 with contiguous rows; contiguous int32 indices
    ``[P]`` on the same device; R >= 0."""
    return (
        _rows_ok(routed_output_PD)
        and permuted_indices_P.device == routed_output_PD.device
        and permuted_indices_P.dtype == torch.int32
        and permuted_indices_P.shape == routed_output_PD.shape[:1]
        and permuted_indices_P.is_contiguous()
        and num_rows >= 0
    )


@triton.jit
def _layout_kernel(
    COUNTS,
    SIZES,
    SEG,
    EP,
    E,
    PAD,
    BLOCK_EP: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """``SIZES[j] = round_up(max(sum_r count[r, j], PAD), PAD)``; for segment
    ``s = j * EP + r`` (expert-major), ``SEG[s]`` its first padded row,
    ``SEG[S + s]`` its first input row and ``SEG[2 S + s]`` its count."""
    r = tl.arange(0, BLOCK_EP)
    j = tl.arange(0, BLOCK_E)
    mask = (r < EP)[:, None] & (j < E)[None, :]
    count = tl.load(COUNTS + r[:, None] * E + j[None, :], mask=mask, other=0)
    count = count.to(tl.int64)
    # Input rows are rank-major: (r, j) after every (r', j') with
    # r' * E + j' < r * E + j. The padding columns count 0.
    flat = tl.reshape(count, [BLOCK_EP * BLOCK_E])
    first_input = tl.reshape(tl.cumsum(flat, axis=0) - flat, [BLOCK_EP, BLOCK_E])
    total = tl.sum(count, axis=0)
    size = tl.where(j < E, (tl.maximum(total, PAD) + PAD - 1) // PAD * PAD, 0)
    tl.store(SIZES + j, size.to(tl.int32), mask=j < E)
    group_start = tl.cumsum(size, axis=0) - size
    first_padded = group_start[None, :] + tl.cumsum(count, axis=0) - count
    num_segments = EP * E
    s = j[None, :] * EP + r[:, None]
    tl.store(SEG + s, first_padded, mask=mask)
    tl.store(SEG + num_segments + s, first_input, mask=mask)
    tl.store(SEG + 2 * num_segments + s, count, mask=mask)


@triton.jit
def _index_kernel(SEG, PERM, P, R, S, LOG_S: tl.constexpr, BLOCK: tl.constexpr):
    """``PERM[p]``: the input row of padded row p, or -1. Its segment is the
    last whose first padded row is at or before p (segment 0's is 0); p is
    real if it falls within the segment's count."""
    p = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    pmask = p < P
    seg = tl.zeros([BLOCK], tl.int64)
    for i in tl.static_range(LOG_S):
        cand = seg + (1 << (LOG_S - 1 - i))
        first = tl.load(SEG + cand, mask=pmask & (cand < S), other=P)
        seg = tl.where(first <= p, cand, seg)
    local = p - tl.load(SEG + seg, mask=pmask, other=0)
    count = tl.load(SEG + 2 * S + seg, mask=pmask, other=0)
    row = tl.load(SEG + S + seg, mask=pmask, other=0) + local
    row = tl.where((local < count) & (row < R), row, -1)
    tl.store(PERM + p, row.to(tl.int32), mask=pmask)


@triton.jit
def _gather_kernel(
    SRC, OUT, PERM, N, stride_src, D: tl.constexpr, XBLOCK: tl.constexpr
):
    """``OUT[p] = SRC[perm[p]]``, zeros where ``perm[p] = -1``; over the
    N = P * D elements of ``OUT``."""
    x = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)
    mask = x < N
    p = x // D
    row = tl.load(PERM + p, mask=mask, other=-1).to(tl.int64)
    v = tl.load(SRC + row * stride_src + x % D, mask=mask & (row >= 0), other=0.0)
    tl.store(OUT + x, v, mask=mask)


@triton.jit
def _scatter_kernel(
    SRC,
    OUT,
    PERM,
    N,
    stride_src,
    D: tl.constexpr,
    ADD_ZERO: tl.constexpr,
    XBLOCK: tl.constexpr,
):
    """``OUT[perm[p]] = SRC[p]`` (``0.0 + SRC[p]`` in fp32 with ``ADD_ZERO``)
    where ``perm[p] >= 0``; over the N = P * D elements of ``SRC``."""
    x = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)
    p = x // D
    d = x % D
    row = tl.load(PERM + p, mask=x < N, other=-1).to(tl.int64)
    mask = (x < N) & (row >= 0)
    v = tl.load(SRC + p * stride_src + d, mask=mask)
    if ADD_ZERO:
        v = (tl.zeros(v.shape, tl.float32) + v.to(tl.float32)).to(OUT.dtype.element_ty)
    tl.store(OUT + row * D + d, v, mask=mask)


def permute(
    routed_input_RD: torch.Tensor,
    counts_E: torch.Tensor,
    ep_size: int,
    pad_multiple: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(padded_PD, permuted_indices_P, group_sizes_e)``."""
    num_rows, dim = routed_input_RD.shape
    num_segments = counts_E.shape[0]
    num_local_experts = num_segments // ep_size
    p = padded_rows(num_rows, num_local_experts, pad_multiple)
    device = routed_input_RD.device
    perm_P = torch.empty(p, dtype=torch.int32, device=device)
    sizes_e = torch.empty(num_local_experts, dtype=torch.int32, device=device)
    seg = torch.empty(3 * num_segments, dtype=torch.int64, device=device)
    _layout_kernel[(1,)](
        counts_E,
        sizes_e,
        seg,
        ep_size,
        num_local_experts,
        pad_multiple,
        BLOCK_EP=triton.next_power_of_2(ep_size),
        BLOCK_E=triton.next_power_of_2(num_local_experts),
        num_warps=4,
        **_OPTIONS,
    )
    _index_kernel[(triton.cdiv(p, _INDEX_BLOCK),)](
        seg,
        perm_P,
        p,
        num_rows,
        num_segments,
        LOG_S=max(1, (num_segments - 1).bit_length()),
        BLOCK=_INDEX_BLOCK,
        num_warps=4,
        **_OPTIONS,
    )
    return gather(routed_input_RD, perm_P), perm_P, sizes_e


def gather(src_RD: torch.Tensor, perm_P: torch.Tensor) -> torch.Tensor:
    """``out[p] = src[perm[p]]``, zero rows where ``perm[p] = -1``."""
    p, dim = perm_P.shape[0], src_RD.shape[1]
    out_PD = src_RD.new_empty(p, dim)
    n = p * dim
    if n == 0:
        return out_PD
    # The kernel steps rows by stride(0) and columns by 1; moe_unpermute_and_
    # unpad's backward passes the output gradient in any layout.
    if dim > 1 and src_RD.stride(1) != 1:
        src_RD = src_RD.contiguous()
    _gather_kernel[(triton.cdiv(n, _XBLOCK),)](
        src_RD,
        out_PD,
        perm_P,
        n,
        src_RD.stride(0),
        D=dim,
        XBLOCK=_XBLOCK,
        num_warps=_WARPS,
        **_OPTIONS,
    )
    return out_PD


def scatter(
    src_PD: torch.Tensor, perm_P: torch.Tensor, num_rows: int, add_zero: bool
) -> torch.Tensor:
    """``out[perm[p]] = src[p]`` (``0.0 + src[p]`` if ``add_zero``) where
    ``perm[p] >= 0``: ``[R, D]``, each row written once."""
    p, dim = src_PD.shape
    out_RD = src_PD.new_empty(num_rows, dim)
    n = p * dim
    if n == 0 or num_rows == 0:
        return out_RD
    if dim > 1 and src_PD.stride(1) != 1:
        src_PD = src_PD.contiguous()
    _scatter_kernel[(triton.cdiv(n, _XBLOCK),)](
        src_PD,
        out_RD,
        perm_P,
        n,
        src_PD.stride(0),
        D=dim,
        ADD_ZERO=add_zero,
        XBLOCK=_XBLOCK,
        num_warps=_WARPS,
        **_OPTIONS,
    )
    return out_RD

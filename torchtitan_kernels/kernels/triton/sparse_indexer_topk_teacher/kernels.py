# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel for ``sparse_indexer_topk_teacher`` (the key gather), and
the forward that runs it with native's GEMMs and the chunk op's kernel.

Dims: T tokens, H heads of this rank, D key width, K slots, S key-pool rows.

Native gathers each chunk's keys with ``cmp_k_SD[gather_TK]`` (ATen's
``index``) into a contiguous ``[T, K, D]`` for its bmm. ``_gather_kernel``
copies the same rows into the same layout, bit for bit: it moves 16-bit words
(NaN payloads and signed zeros pass unchanged) and does no arithmetic on them.
A negative index counts from the end of the pool, as ATen's does (torchtitan
passes 0 for unused slots).

``forward`` works in steps of whole chunks (``STEP_BYTES``): one gather for
the step, native's bmm call per chunk (cuBLAS's bits for a token can change
with the number of tokens per call, e.g. at K = 33 or 129, so the calls keep
native's chunks), and the chunk op's kernel over the step's whole chunks in
one launch.

Kernels are compiled without fp contraction (``enable_fp_fusion=False``)
and without flushing denormals (``enable_reflect_ftz=False``).
"""

import torch
import triton
import triton.language as tl

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan_kernels.interfaces.sparse_indexer_teacher import (
    native_sparse_indexer_teacher,
)
from torchtitan_kernels.kernels.triton.sparse_indexer_teacher import (
    kernels as chunk_kernels,
)

_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)
# Launch shape only (tuned on GB300): rows per program and warps.
_ROWS = 8
_WARPS = 4
# The most gathered-key and logit bytes per step (whole chunks of chunk_size
# tokens, at least one): one gather and one chunk-op launch per step instead of
# per chunk, so the host keeps ahead of the GPU. Launch shape only.
STEP_BYTES = 2**30

COVERED = (
    "triton sparse_indexer_topk_teacher takes, on CUDA outside batch-invariant "
    "mode (native's fp32-output bmm; batch-invariant mode runs an fp32 einsum): "
    "q_THD [T, H, D] (T >= 1) and cmp_k_SD [S, D] in bf16 or fp16 (one dtype, the key "
    "pool's rows contiguous), int32 or int64 topk_indices_TK and contiguous "
    f"gather_TK [T, K], fp32 attn_lse_TH [T, H], 1 <= H <= {chunk_kernels.MAX_HEADS}, a bool "
    "[T] padding_mask_T or None, chunk_size >= 1, 1 <= num_heads < 2^24, all on "
    "one device, and no input that requires grad"
)


@triton.jit
def _gather_kernel(
    SRC,
    IDX,
    OUT,
    num_rows,
    num_src_rows,
    src_stride,
    D: tl.constexpr,
    BD: tl.constexpr,
    ROWS: tl.constexpr,
):
    # Output rows [r0, r0 + ROWS) of the [T * K, D]: row r copies source row
    # IDX[r], as int16 words.
    r = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    rmask = r < num_rows
    idx = tl.load(IDX + r, mask=rmask, other=0).to(tl.int64)
    idx = tl.where(idx < 0, idx + num_src_rows, idx)
    cols = tl.arange(0, BD)
    mask = rmask[:, None] & (cols < D)[None, :]
    x = tl.load(SRC + idx[:, None] * src_stride + cols[None, :], mask=mask)
    tl.store(OUT + r[:, None] * D + cols[None, :], x, mask=mask)


def covers(
    q_THD: torch.Tensor,
    cmp_k_SD: torch.Tensor,
    topk_indices_TK: torch.Tensor,
    gather_TK: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
    *,
    num_heads: int,
    chunk_size: int,
) -> bool:
    """Whether the backend takes the inputs (``COVERED``)."""
    if q_THD.dim() != 3 or cmp_k_SD.dim() != 2 or gather_TK.dim() != 2:
        return False
    t, h, d = q_THD.shape
    tensors = [q_THD, cmp_k_SD, topk_indices_TK, gather_TK, attn_lse_TH]
    if padding_mask_T is not None:
        tensors.append(padding_mask_T)
    return (
        not is_in_batch_invariant_mode()
        and all(
            x.is_cuda and x.device == q_THD.device and not x.requires_grad
            for x in tensors
        )
        and q_THD.dtype in (torch.bfloat16, torch.float16)
        and cmp_k_SD.dtype == q_THD.dtype
        and cmp_k_SD.shape[1] == d
        and cmp_k_SD.stride(1) == 1
        and topk_indices_TK.dtype in (torch.int32, torch.int64)
        and gather_TK.dtype in (torch.int32, torch.int64)
        and topk_indices_TK.shape == gather_TK.shape
        and gather_TK.shape[0] == t
        and gather_TK.is_contiguous()
        and attn_lse_TH.dtype == torch.float32
        and attn_lse_TH.shape == (t, h)
        and (
            padding_mask_T is None
            or (padding_mask_T.dtype == torch.bool and padding_mask_T.shape == (t,))
        )
        and t >= 1
        and 1 <= h <= chunk_kernels.MAX_HEADS
        and chunk_size >= 1
        and 1 <= num_heads < 2**24
    )


def _gather(cmp_k_SD: torch.Tensor, gather_TK: torch.Tensor, out_TKD: torch.Tensor):
    """``out_TKD[...] = cmp_k_SD[gather_TK]``."""
    t, k = gather_TK.shape
    s, d = cmp_k_SD.shape
    _gather_kernel[(triton.cdiv(t * k, _ROWS),)](
        cmp_k_SD.view(torch.int16),
        gather_TK,
        out_TKD.view(torch.int16),
        t * k,
        s,
        cmp_k_SD.stride(0),
        D=d,
        BD=triton.next_power_of_2(d),
        ROWS=_ROWS,
        num_warps=_WARPS,
        **_OPTIONS,
    )


def tokens_per_step(chunk_size: int, num_tokens: int, token_bytes: int) -> int:
    """Whole chunks per step, as many as keep a step's keys and logits within
    ``STEP_BYTES`` (at least one)."""
    chunks = max(1, STEP_BYTES // (chunk_size * token_bytes))
    return min(chunks * chunk_size, -(-num_tokens // chunk_size) * chunk_size)


def forward(
    q_THD: torch.Tensor,
    cmp_k_SD: torch.Tensor,
    gather_TK: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    valid_TK: torch.Tensor,
    *,
    softmax_scale: float,
    num_heads: int,
    chunk_size: int,
) -> torch.Tensor:
    """The teacher ``[T, K]`` fp32, for inputs ``covers`` takes (``valid_TK``
    is native's mask, contiguous)."""
    num_tokens, num_local_heads, head_dim = q_THD.shape
    num_slots = gather_TK.shape[1]
    out_TK = q_THD.new_empty((num_tokens, num_slots), dtype=torch.float32)
    if num_slots == 0:
        return out_TK
    key_bytes = head_dim * cmp_k_SD.element_size()
    step = tokens_per_step(
        chunk_size, num_tokens, num_slots * (key_bytes + 4 * num_local_heads)
    )
    # One key and one logit buffer for every step; the targets are written in
    # place.
    keys_TKD = cmp_k_SD.new_empty((min(step, num_tokens), num_slots, head_dim))
    logits_THK = q_THD.new_empty(
        (min(step, num_tokens), num_local_heads, num_slots), dtype=torch.float32
    )
    scalars = dict(softmax_scale=softmax_scale, num_heads=num_heads)
    # Whether the chunk op's kernel takes a whole chunk: then its order for a
    # token doesn't depend on the chunk (only T * K < 128 and K % 4 change
    # ATen's, and it takes neither), and one launch runs a step's whole chunks.
    chunk = min(chunk_size, num_tokens)
    whole_chunks = chunk == chunk_size and chunk_kernels.covers(
        logits_THK[:chunk], attn_lse_TH[:chunk], valid_TK[:chunk], num_heads=num_heads
    )

    def teacher(start: int, lo: int, hi: int) -> None:
        # The chunk op on tokens [lo, hi) of the step at ``start``.
        piece = (
            logits_THK[lo - start : hi - start],
            attn_lse_TH[lo:hi],
            valid_TK[lo:hi],
        )
        if chunk_kernels.covers(*piece, num_heads=num_heads):
            chunk_kernels.forward(*piece, **scalars, out=out_TK[lo:hi])
        else:
            # A chunk the kernel doesn't take (K % 4 != 0, T * K < 128): the
            # chunk op's native.
            out_TK[lo:hi] = native_sparse_indexer_teacher(*piece, **scalars)

    # Each chunk's operands and logits (views, made at once): native's.
    q_chunks = q_THD.split(chunk_size)
    keys_chunks = keys_TKD.transpose(-1, -2).split(chunk_size)
    logits_chunks = logits_THK.split(chunk_size)
    with torch.autocast(device_type="cuda", enabled=False):
        for start in range(0, num_tokens, step):
            stop = min(start + step, num_tokens)
            _gather(cmp_k_SD, gather_TK[start:stop], keys_TKD[: stop - start])
            # Native's GEMM, the same call per chunk (cuBLAS can pick another
            # kernel, with other bits, for another number of tokens).
            first = start // chunk_size
            for i, q_chunk in enumerate(q_chunks[first : -(-stop // chunk_size)]):
                n = q_chunk.shape[0]
                torch.bmm(
                    q_chunk,
                    keys_chunks[i][:n],
                    out_dtype=torch.float32,
                    out=logits_chunks[i][:n],
                )
            # Native's chunks: the whole ones at once if the kernel takes
            # them, then a shorter last one.
            whole_end = start + (stop - start) // chunk_size * chunk_size
            span = (whole_end - start) * num_local_heads * num_slots
            if whole_chunks and 0 < span < 2**31:
                teacher(start, start, whole_end)
            else:
                for lo in range(start, whole_end, chunk_size):
                    teacher(start, lo, lo + chunk_size)
            if whole_end < stop:
                teacher(start, whole_end, stop)
    return out_TK

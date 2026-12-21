# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sparse indexer teacher, whole: head-averaged main-attention probability of
each selected key, from the queries and the key pool.

``p_TK = sum_h exp(softmax_scale * q_THD[t, h] . cmp_k_SD[gather_TK[t, k]]
- attn_lse_TH[t, h]) / num_heads`` for valid slots, 0 elsewhere. A slot is
valid when ``topk_indices_TK >= 0`` and its token isn't padding
(``padding_mask_T``).

Copies torchtitan's ``sparse_indexer_topk_teacher`` kernel override point
(``torchtitan.models.deepseek_v4.compressor._sparse_indexer_teacher``, called
by ``SparseIndexerLoss._teacher``): the distillation target of the sparse
indexer in DeepSeek-V4's compressed sparse attention (CSA) layers and Kimi
K3.1's DSA layers, computed without gradient. It runs in chunks of
``chunk_size`` tokens (128 in every flavor): it gathers each chunk's selected
keys ``[chunk, K, D]``, takes the logits ``[chunk, H, K]`` with one batched
GEMM (``torch.bmm`` of the bf16 inputs with float32 output on CUDA; a float32
``einsum`` on CPU and in batch-invariant mode), and passes them to the
``sparse_indexer_teacher`` point (its own op here,
``interfaces/sparse_indexer_teacher.py``) for the scale, exp and head sum.

Dims: T tokens (dynamic, rank-local), H query heads of this rank, ``num_heads``
all heads (H = num_heads / TP), D the query-key width (DeepSeek-V4's 512-wide
latent; Kimi K3.1's 512 latent + 64 rope channels), S rows of the key pool
(T / R: DeepSeek-V4 compresses R = 4 tokens per row; Kimi K3.1 doesn't, R =
1), K selected slots per token: ``min(index_topk, max_k // R)``, where
``max_k`` is the attention metadata's longest document (the context length
when the metadata is static). ``MODEL_DIMS`` lists each flavor's
``index_topk``; K is smaller when ``max_k < index_topk * R``. ``attn_lse_TH``
is fp32, a transposed view of the attention kernel's ``[H, T]`` output.
DeepSeek-V4's sparse attention kernel and Kimi K3.1's pair kernel take 16 to
128 query heads per rank, so ``MODEL_DIMS`` lists the TP degrees (powers of
two) that leave at least 16.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function,
      both modes (the fp32-output bmm and the fp32 einsum).
    - TRITON: native's mode on CUDA, the fp32-output bmm (raises
      ``ValueError`` in batch-invariant mode, where native takes the fp32
      einsum): a hand-written Triton gather of the keys
      (``kernels/triton/sparse_indexer_topk_teacher``), native's
      ``torch.bmm`` call per chunk (the same cuBLAS GEMM), and the
      ``sparse_indexer_teacher`` op's triton kernel; the gather and that
      kernel each take several chunks per launch. Default: a kernel override
      calls the op without ``backend=``. Bitwise with native on GB300
      (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0; other
      builds or GPUs can change native's order. Nothing checks the target at
      run time. Inputs it doesn't take (``kernels.covers``) raise
      ``ValueError``.
"""

import enum

import torch

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.sparse_indexer_teacher import (
    native_sparse_indexer_teacher,
)
from torchtitan_kernels.kernels.triton.sparse_indexer_topk_teacher import (
    sparse_indexer_topk_teacher as _triton_sparse_indexer_topk_teacher,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#17,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor, rank-local: H heads of the rank, num_heads all
# heads, D query-key width, K = index_topk, R tokens per key-pool row.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V4 deepseek_v4_flash": {
        "H": 64,
        "num_heads": 64,
        "D": 512,
        "K": 512,
        "R": 4,
    },
    "DeepSeek-V4 deepseek_v4_flash (TP2)": {
        "H": 32,
        "num_heads": 64,
        "D": 512,
        "K": 512,
        "R": 4,
    },
    "DeepSeek-V4 deepseek_v4_flash (TP4)": {
        "H": 16,
        "num_heads": 64,
        "D": 512,
        "K": 512,
        "R": 4,
    },
    "DeepSeek-V4 deepseek_v4_pro": {
        "H": 128,
        "num_heads": 128,
        "D": 512,
        "K": 1024,
        "R": 4,
    },
    "DeepSeek-V4 deepseek_v4_pro (TP2)": {
        "H": 64,
        "num_heads": 128,
        "D": 512,
        "K": 1024,
        "R": 4,
    },
    "DeepSeek-V4 deepseek_v4_pro (TP4)": {
        "H": 32,
        "num_heads": 128,
        "D": 512,
        "K": 1024,
        "R": 4,
    },
    "DeepSeek-V4 deepseek_v4_pro (TP8)": {
        "H": 16,
        "num_heads": 128,
        "D": 512,
        "K": 1024,
        "R": 4,
    },
    "Kimi K3.1 Kimi-K3.1-Pro": {
        "H": 96,
        "num_heads": 96,
        "D": 576,
        "K": 2048,
        "R": 1,
    },
    "Kimi K3.1 Kimi-K3.1-Pro (TP2)": {
        "H": 48,
        "num_heads": 96,
        "D": 576,
        "K": 2048,
        "R": 1,
    },
    "Kimi K3.1 Kimi-K3.1-Pro (TP4)": {
        "H": 24,
        "num_heads": 96,
        "D": 576,
        "K": 2048,
        "R": 1,
    },
}

# Every flavor's chunk_size (SparseIndexerLoss's default).
CHUNK_SIZE = 128


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

_NUMERICS: dict[str, Numerics] = {
    # A token's logits and head sum depend on its chunk's length (a short
    # last chunk, so on the batch's): cuBLAS can pick another kernel, with
    # other bits, for another number of tokens per bmm (e.g. at K = 33 or
    # 129), and below 128 (token, slot) pairs per chunk the head sum's ATen
    # layout changes its order at 64 heads or more.
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    # Bitwise on the target above (native's head-sum order, so not batch
    # invariant either).
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_sparse_indexer_topk_teacher(
    q_THD: torch.Tensor,
    cmp_k_SD: torch.Tensor,
    topk_indices_TK: torch.Tensor,
    gather_TK: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
    *,
    softmax_scale: float,
    num_heads: int,
    chunk_size: int,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's function; each
    chunk's scale, exp and head sum are ``sparse_indexer_teacher``'s native
    reference."""
    use_fp32_output_bmm = (
        q_THD.is_cuda
        and q_THD.dtype in (torch.bfloat16, torch.float16)
        and not is_in_batch_invariant_mode()
    )
    targets = []
    with torch.autocast(device_type=q_THD.device.type, enabled=False):
        for start in range(0, q_THD.size(0), chunk_size):
            stop = start + chunk_size
            valid_TK = topk_indices_TK[start:stop] >= 0
            if padding_mask_T is not None:
                valid_TK = valid_TK & ~padding_mask_T[start:stop, None]
            keys_TKD = cmp_k_SD[gather_TK[start:stop]]
            if use_fp32_output_bmm:
                logits_THK = torch.bmm(
                    q_THD[start:stop],
                    keys_TKD.transpose(-1, -2),
                    out_dtype=torch.float32,
                )
            else:
                logits_THK = torch.einsum(
                    "thd,tkd->thk", q_THD[start:stop].float(), keys_TKD.float()
                )
            targets.append(
                native_sparse_indexer_teacher(
                    logits_THK,
                    attn_lse_TH[start:stop],
                    valid_TK,
                    softmax_scale=softmax_scale,
                    num_heads=num_heads,
                )
            )
    return torch.cat(targets)


def sparse_indexer_topk_teacher(
    q_THD: torch.Tensor,
    cmp_k_SD: torch.Tensor,
    topk_indices_TK: torch.Tensor,
    gather_TK: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
    *,
    softmax_scale: float,
    num_heads: int,
    chunk_size: int,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Head-averaged main-attention probability of each selected key.

    Args:
        q_THD: The attention queries, ``[T, H, D]`` (bf16 in training).
        cmp_k_SD: The key pool, ``[S, D]``, q's dtype.
        topk_indices_TK: The indexer's selections, ``[T, K]`` int32, -1 in
            unused slots.
        gather_TK: Each slot's row of ``cmp_k_SD``, ``[T, K]`` int32, 0 in
            unused slots.
        attn_lse_TH: The main attention's log-sum-exp, ``[T, H]`` fp32 (a
            transposed view of the kernel's ``[H, T]`` output).
        padding_mask_T: True for padding tokens, ``[T]`` bool, or None.
        softmax_scale: The main attention's softmax scale.
        num_heads: The number of attention heads over all TP ranks.
        chunk_size: Tokens per step of the reference.
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        The target weights, ``[T, K]`` fp32, 0 in invalid slots, with the
        numerics ``get_numerics(backend)`` declares (it takes no gradient).

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    args = (q_THD, cmp_k_SD, topk_indices_TK, gather_TK, attn_lse_TH, padding_mask_T)
    scalars = dict(
        softmax_scale=softmax_scale, num_heads=num_heads, chunk_size=chunk_size
    )
    if backend == Backend.NATIVE.value:
        return native_sparse_indexer_topk_teacher(*args, **scalars)
    _NUMERICS[backend].check()
    return _triton_sparse_indexer_topk_teacher(*args, **scalars)

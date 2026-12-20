# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4 compressor pooling: each compression group's softmax-weighted
sum of its candidates, RMS-normalized and rotated.

Copies torchtitan's ``deepseek_v4_compressor_pool`` kernel override point
(``torchtitan.models.deepseek_v4.compressor._compress_pool``, called by
``Compressor``). Group ``g`` covers the R tokens from ``start_G[g]``. There
are G = L // R group slots, packed by document; a document's trailing
partial group forms none, and the slots past the last group are unused
(start 0):

- Candidates, float32: row ``r`` of group ``g`` is token ``start_G[g] + r``,
  scored ``score[t] + ape[r]``. Without ``overlap`` the R rows are the
  candidates. With ``overlap`` (``compress_ratio == 4``) there are 2R
  candidates of width D: channels ``[0, D)`` of group ``g - 1``'s rows (kv 0
  and score ``-inf`` when ``g == 0`` or ``first_G[g]``), then channels
  ``[D, 2D)`` of group ``g``'s rows.
- ``y[g] = sum_j kv_j * softmax_j(score_j)`` over the candidates, in
  float32, rounded once to ``dtype``; then ``F.rms_norm`` over D with
  ``norm_weight`` (torchtitan's ``RMSNorm``); then in the last
  ``rope_head_dim`` channels each pair ``(y[2k], y[2k + 1])`` is multiplied,
  as a complex number, by ``rope_cache[positions[start_G[g]], k]`` in
  float32 and rounded once to ``dtype`` (``ComplexRoPE``'s eager path).

Backward: gradients for ``kv``, ``score``, ``ape`` and ``norm_weight``.
Within a slot, each element of ``kv`` and ``score`` feeds at most one
candidate, and the groups don't share tokens; but the unused slots (start 0)
read tokens ``[0, R)`` too, so those tokens' gradients sum every slot's that
covers them (their own group's, if any, then the unused slots'), in slot
order from +0, as the gather's backward (``index_put`` with accumulate)
adds them. ``ape``'s and ``norm_weight``'s gradients sum over the slots.

Dims: L tokens and G groups (dynamic), R = ``compress_ratio`` tokens per
group, D = ``head_dim``, C = 2D with ``overlap``, else D; P positions and
F = ``rope_head_dim`` / 2 in the RoPE cache. The groups are the op's tokens:
each group's output depends on its own tokens (and, with ``overlap``, the
previous group's). ``MODEL_DIMS`` lists the fixed dims of each model's call
sites: the compressed sparse attention's compressor (CSA, R = 4), the heavily
compressed attention's (HCA, R = 128), and the CSA indexer's (R = 4,
D = 128). Every flavor passes ``norm_eps`` = 1e-6.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/deepseek_v4_compressor_pool``): the forward pools,
      normalizes and rotates in one pass (two for R = 128), the backward
      runs the norm's backward, then the pooling's, then the sums over slots
      (``ape``'s gradient and the tokens the unused slots share), each in
      native's order. Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132, nvidia-cutlass-dsl 4.8.1 and Triton 3.9.0;
      other builds or GPUs can change native's order. Nothing checks the
      target at run time. Inputs the kernels don't take raise ``ValueError``.
      Default: a kernel override calls the op without ``backend``.

torchtitan's function takes the ``RMSNorm`` and ``ComplexRoPE`` modules, not
their tensors: map the kernel override to
``deepseek_v4_compressor_pool_from_modules``, which passes ``norm.weight``,
``norm.eps`` and ``rope.cache`` on.
"""

import enum

import torch
import torch.nn.functional as F

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.triton.deepseek_v4_compressor_pool import (
    deepseek_v4_compressor_pool as _triton_deepseek_v4_compressor_pool,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#34,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model call site. The compressor's parameters are replicated
# and its inputs are the rank's own tokens.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V4 deepseek_v4_flash CSA compressor": {
        "R": 4,
        "head_dim": 512,
        "rope_head_dim": 64,
    },
    "DeepSeek-V4 deepseek_v4_flash HCA compressor": {
        "R": 128,
        "head_dim": 512,
        "rope_head_dim": 64,
    },
    "DeepSeek-V4 deepseek_v4_flash indexer compressor": {
        "R": 4,
        "head_dim": 128,
        "rope_head_dim": 64,
    },
    "DeepSeek-V4 deepseek_v4_pro CSA compressor": {
        "R": 4,
        "head_dim": 512,
        "rope_head_dim": 64,
    },
    "DeepSeek-V4 deepseek_v4_pro HCA compressor": {
        "R": 128,
        "head_dim": 512,
        "rope_head_dim": 64,
    },
    "DeepSeek-V4 deepseek_v4_pro indexer compressor": {
        "R": 4,
        "head_dim": 128,
        "rope_head_dim": 64,
    },
}

# The norm's epsilon every flavor passes.
NORM_EPS = 1e-6


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    # Bitwise on the target above.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def _overlap_transform(tensor, value, first_G, *, head_dim):
    # torchtitan's _overlap_transform: [G, R, 2D] -> [G, 2R, D], the previous
    # group's first D channels (``value`` for a group with none), then this
    # group's last D.
    d = head_dim
    prev = torch.cat(
        [
            torch.full_like(tensor[:1, :, :d], value),
            tensor[:-1, :, :d],
        ],
        dim=0,
    )
    if first_G is not None:
        prev = prev.masked_fill(first_G[:, None, None], value)
    curr = tensor[:, :, d:]
    return torch.cat([prev, curr], dim=1)


def native_deepseek_v4_compressor_pool(
    kv_LC: torch.Tensor,
    score_LC: torch.Tensor,
    ape_RC: torch.Tensor,
    positions_L: torch.Tensor,
    start_G: torch.Tensor,
    first_G: torch.Tensor,
    norm_weight_D: torch.Tensor,
    rope_cache_PF: torch.Tensor,
    *,
    norm_eps: float,
    overlap: bool,
    head_dim: int,
    rope_head_dim: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's function, with
    its ``RMSNorm`` and ``ComplexRoPE`` modules' eager ops."""
    ratio = ape_RC.size(0)
    rd = rope_head_dim
    token_GR = start_G.unsqueeze(1) + torch.arange(ratio, device=kv_LC.device)
    kv, score = kv_LC[token_GR], score_LC[token_GR]
    comp_positions = positions_L[start_G]
    score = score + ape_RC
    if overlap:
        kv = _overlap_transform(kv, 0, first_G, head_dim=head_dim)
        score = _overlap_transform(score, float("-inf"), first_G, head_dim=head_dim)
    kv = (kv * score.softmax(dim=1)).sum(dim=1)
    # RMSNorm (nn.RMSNorm) over head_dim.
    kv = F.rms_norm(kv.to(dtype), (head_dim,), norm_weight_D, norm_eps)
    kv_nope, kv_rope = torch.split(kv, [head_dim - rd, rd], dim=-1)
    # ComplexRoPE on [G, 1, rd] at the groups' positions.
    query = kv_rope.unsqueeze(1)
    cache = rope_cache_PF[comp_positions].view(
        comp_positions.shape[0], 1, rope_cache_PF.shape[-1]
    )
    query_F = torch.view_as_complex(query.float().reshape(*query.shape[:-1], -1, 2))
    kv_rope = torch.view_as_real(query_F * cache).flatten(-2).type_as(query)
    kv = torch.cat([kv_nope, kv_rope.squeeze(1)], dim=-1)
    return kv


def deepseek_v4_compressor_pool(
    kv_LC: torch.Tensor,
    score_LC: torch.Tensor,
    ape_RC: torch.Tensor,
    positions_L: torch.Tensor,
    start_G: torch.Tensor,
    first_G: torch.Tensor,
    norm_weight_D: torch.Tensor,
    rope_cache_PF: torch.Tensor,
    *,
    norm_eps: float,
    overlap: bool,
    head_dim: int,
    rope_head_dim: int,
    dtype: torch.dtype,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Pool each compression group into one KV entry, normalize and rotate it.

    Args:
        kv_LC: The ``wkv`` projection, ``[L, C]`` float32.
        score_LC: The ``wgate`` projection, ``[L, C]`` float32.
        ape_RC: The compressor's position scores, ``[R, C]`` float32.
        positions_L: Position ids, ``[L]`` int64.
        start_G: Each group slot's first token, ``[G]`` int32; every group
            has R tokens in range.
        first_G: Groups that start a packed document, ``[G]`` bool.
        norm_weight_D: The ``RMSNorm`` weight, ``[D]`` (``dtype`` under
            mixed precision).
        rope_cache_PF: ``ComplexRoPE``'s cache, ``[P, F]`` complex64.
        norm_eps: The ``RMSNorm`` epsilon.
        overlap: Whether the previous group's rows are candidates too
            (``compress_ratio == 4``); C = 2D with it, else D.
        head_dim: D, the entry's width.
        rope_head_dim: The rotated trailing channels, 2F.
        dtype: The output dtype (bf16 in mixed-precision training).
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        The pooled entries, ``[G, D]`` in ``dtype``, forward and backward,
        with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    tensors = (
        kv_LC,
        score_LC,
        ape_RC,
        positions_L,
        start_G,
        first_G,
        norm_weight_D,
        rope_cache_PF,
    )
    kw = dict(
        norm_eps=norm_eps,
        overlap=overlap,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        dtype=dtype,
    )
    if backend == Backend.NATIVE.value:
        return native_deepseek_v4_compressor_pool(*tensors, **kw)
    _NUMERICS[backend].check()
    return _triton_deepseek_v4_compressor_pool(*tensors, **kw)


def deepseek_v4_compressor_pool_from_modules(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    positions: torch.Tensor,
    start_G: torch.Tensor,
    first_G: torch.Tensor,
    *,
    norm: torch.nn.RMSNorm,
    rope: torch.nn.Module,
    overlap: bool,
    head_dim: int,
    rope_head_dim: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """``deepseek_v4_compressor_pool`` (default backend) with torchtitan's
    function's arguments: the kernel to map its ``deepseek_v4_compressor_pool``
    override to. ``norm`` is the ``RMSNorm`` (its weight and eps), ``rope``
    the ``ComplexRoPE`` (its ``cache``)."""
    return deepseek_v4_compressor_pool(
        kv,
        score,
        ape,
        positions,
        start_G,
        first_G,
        norm.weight,
        rope.cache,
        norm_eps=norm.eps,
        overlap=overlap,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        dtype=dtype,
    )

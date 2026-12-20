# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Flux qkv head split and QK RMSNorm: split the fused qkv into heads, norm q and k.

Implements torchtitan's ``flux_qkv_split_qk_norm`` kernel override
(``flux.layers._split_qkv_and_qk_norm``, which ``QKNorm.forward`` calls)::

    --override flux_qkv_split_qk_norm:torchtitan_kernels.interfaces.flux_qkv_split_qk_norm.flux_qkv_split_qk_norm

::

    q_BLHK, k_BLHK, v_BLHV = qkv split along its channels as (3, H, K)
    q_BLHK = rms_norm(q_BLHK, (K,), query_weight_K, query_eps)
    k_BLHK = rms_norm(k_BLHK, (K,), key_weight_K, key_eps)

``v_BLHV`` is a view of ``qkv``. The norms are torch's fused RMSNorm over each
head's K values (on sm_90 and newer, ``torch._native``'s CuTe-DSL kernel):
fp32 statistics and normalization, rounded once to ``qkv``'s dtype. Its
backward is that kernel's input gradient and weight gradient: each weight's is
an fp32 sum over B, L and H, in partial sums whose blocking depends on the row
count (B * L * H) and the GPU's SM count, rounded once. The ``qkv`` gradient is
the q, k and v gradients stacked into a contiguous tensor.

Call sites, every block of every flavor: each double block's image and text
streams (``qkv`` contiguous, the attention's qkv projection) and each single
block's joint stream (``qkv`` a view of ``linear1``'s output, whose last
4 * H * K channels are the MLP's). ``qkv`` and the norm weights are bf16
(FSDP mixed precision, every Flux recipe), and both epsilons are 1e-5
(``RMSNorm.Config``'s default). Flux has no tensor parallelism; context
parallelism shards L.

Dims: B images (dynamic: the microbatch's), L tokens per image, H heads, K
head dim. ``MODEL_DIMS`` lists each call site's fixed dims: L, H, K and
``token_stride``, the stride of ``qkv``'s L dim (3 * H * K where it is
contiguous, 7 * H * K in the single blocks). The Flux recipes train on
256-pixel images (256 image tokens) with 512 text tokens (flux-dev) or 256
(flux-schnell, flux-debug), at 32 (flux-dev), 64 (flux-schnell) and 4
(flux-debug) images per microbatch.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/flux_qkv_split_qk_norm``), one launch forward and one
      pass backward (plus the weight gradients' final sums), that add in the
      order of native's fused RMSNorm, its weight gradient's blocking
      included. The value is a copy. Bitwise with native on GB300 (sm_103,
      152 SMs) with torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl 4.8.1
      and Triton 3.9.0; other builds or GPUs can change native's order.
      Nothing checks the target at run time. Inputs the kernels don't take
      raise ``ValueError``. Default: a kernel override calls the op without
      ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.triton.flux_qkv_split_qk_norm import (
    flux_qkv_split_qk_norm as _triton_flux_qkv_split_qk_norm,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#30,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per call site, per rank (FSDP only, except the flux-debug
# integration test's context parallelism 2, which halves L).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Flux flux-dev double block image": {
        "L": 256,
        "H": 24,
        "K": 128,
        "token_stride": 9216,
    },
    "Flux flux-dev double block text": {
        "L": 512,
        "H": 24,
        "K": 128,
        "token_stride": 9216,
    },
    "Flux flux-dev single block": {"L": 768, "H": 24, "K": 128, "token_stride": 21504},
    "Flux flux-schnell double block image": {
        "L": 256,
        "H": 24,
        "K": 128,
        "token_stride": 9216,
    },
    "Flux flux-schnell double block text": {
        "L": 256,
        "H": 24,
        "K": 128,
        "token_stride": 9216,
    },
    "Flux flux-schnell single block": {
        "L": 512,
        "H": 24,
        "K": 128,
        "token_stride": 21504,
    },
    "Flux flux-debug double block image": {
        "L": 256,
        "H": 12,
        "K": 128,
        "token_stride": 4608,
    },
    "Flux flux-debug double block text": {
        "L": 256,
        "H": 12,
        "K": 128,
        "token_stride": 4608,
    },
    "Flux flux-debug single block": {
        "L": 512,
        "H": 12,
        "K": 128,
        "token_stride": 10752,
    },
    "Flux flux-debug CP2 double block image": {
        "L": 128,
        "H": 12,
        "K": 128,
        "token_stride": 4608,
    },
    "Flux flux-debug CP2 double block text": {
        "L": 128,
        "H": 12,
        "K": 128,
        "token_stride": 4608,
    },
    "Flux flux-debug CP2 single block": {
        "L": 256,
        "H": 12,
        "K": 128,
        "token_stride": 10752,
    },
}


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


def native_flux_qkv_split_qk_norm(
    qkv: torch.Tensor,
    query_weight_K: torch.Tensor,
    key_weight_K: torch.Tensor,
    *,
    num_heads: int,
    query_eps: float | None,
    key_eps: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's
    ``_split_qkv_and_qk_norm`` (its einops ``rearrange`` is this view)."""
    q_BLHK, k_BLHK, v_BLHV = qkv.unflatten(-1, (3, num_heads, -1)).permute(
        2, 0, 1, 3, 4
    )
    q_BLHK = torch.nn.functional.rms_norm(
        q_BLHK, (q_BLHK.shape[-1],), query_weight_K, query_eps
    )
    k_BLHK = torch.nn.functional.rms_norm(
        k_BLHK, (k_BLHK.shape[-1],), key_weight_K, key_eps
    )
    return q_BLHK.to(v_BLHV), k_BLHK.to(v_BLHV), v_BLHV


def flux_qkv_split_qk_norm(
    qkv: torch.Tensor,
    query_weight_K: torch.Tensor,
    key_weight_K: torch.Tensor,
    *,
    num_heads: int,
    query_eps: float | None,
    key_eps: float | None,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split Flux's fused qkv into heads and RMS-normalize the queries and keys.

    Args:
        qkv: ``[B, L, 3 * H * K]``, channels ordered (q, k, v), then head,
            then K; contiguous or a view with unit channel stride.
        query_weight_K: The query norm's weight, ``[K]``.
        key_weight_K: The key norm's weight, ``[K]``.
        num_heads: H.
        query_eps: The query norm's epsilon (None: fp32's machine epsilon).
        key_eps: The key norm's epsilon (None: fp32's machine epsilon).
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        ``q_BLHK`` and ``k_BLHK``, ``[B, L, H, K]`` contiguous, and
        ``v_BLHV``, ``[B, L, H, K]`` (a view of ``qkv`` on native, a
        contiguous copy on triton), all in ``qkv``'s dtype, forward and
        backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        implementation = native_flux_qkv_split_qk_norm
    else:
        _NUMERICS[backend].check()
        implementation = _triton_flux_qkv_split_qk_norm
    return implementation(
        qkv,
        query_weight_K,
        key_weight_K,
        num_heads=num_heads,
        query_eps=query_eps,
        key_eps=key_eps,
    )

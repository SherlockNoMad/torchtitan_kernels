# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MLA query/key RoPE: rotate the query's rope columns and the shared rope key.

Copies torchtitan's ``mla_qk`` local_compile region
(``torchtitan.models.deepseek_v3.attention.DeepSeekMLAAttention._apply_rope_to_q_and_k_pe``),
in eager: split each query head into its ``N`` nope and ``R`` rope columns,
rotate the rope columns and the head-shared key with ``ComplexRoPE``
(``complex_rope``), and concatenate the query back::

    q_nope_THN, q_pe_THR = split(q_THK, [N, R])
    q_pe_THR, k_pe_T1R = complex_rope(q_pe_THR, k_pe_TR.unsqueeze(1), positions_T, cache_PF)
    q_out_THK = cat([q_nope_THN, q_pe_THR], -1)

``N`` and ``R`` come from the input shapes (``R`` is ``k_pe_TR``'s width).
DeepSeek-V3 and Kimi K2.7 (which reuses ``DeepSeekMLAAttention``) run it.

Dims: T tokens (dynamic), H heads, N nope columns per head, R rope columns,
K = N + R query head width, F = R / 2 frequency pairs, P cache positions (the
run's max context length). ``MODEL_DIMS`` lists the fixed dims of each model
that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/mla_qk``). Needs ``positions_T``,
      which torchtitan's models pass.
    - TRITON: a hand-written Triton kernel (``kernels/triton/mla_qk``), one
      launch forward and one backward for the query and key: it copies the
      nope columns and rotates the rope pairs with ``complex_rope``'s
      triton arithmetic (eager's FMAs), loading and storing whole bf16
      pairs. Bitwise with native. 1.6x to 2.0x INDUCTOR_TRITON's speed
      at every model's dims from 4k tokens (2.0x to 2.9x right after
      GEMMs). Takes any T, H > 0, even N and R, any strides, and calls
      with or without ``positions_T``; other inputs raise ``ValueError``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.complex_rope import native_complex_rope
from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.mla_qk import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.mla_qk import mla_qk as _triton_mla_qk

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V3 16B": {"H": 16, "N": 128, "R": 64},
    "DeepSeek-V3 236B": {"H": 128, "N": 128, "R": 64},
    "DeepSeek-V3 671B": {"H": 128, "N": 128, "R": 64},
    "Kimi K2.7 moonlight-16B-A3B": {"H": 16, "N": 128, "R": 64},
    "Kimi K2.7 Kimi-VL-A3B": {"H": 16, "N": 128, "R": 64},
    "Kimi K2.7 Kimi-K2.5": {"H": 64, "N": 128, "R": 64},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_mla_qk(
    q_THK: torch.Tensor,
    k_pe_TR: torch.Tensor,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's eager region."""
    rope_dim = k_pe_TR.shape[-1]
    k_pe_T1R = k_pe_TR.unsqueeze(1)
    q_nope_THN, q_pe_THR = torch.split(
        q_THK, [q_THK.shape[-1] - rope_dim, rope_dim], dim=-1
    )
    q_pe_THR, k_pe_T1R = native_complex_rope(q_pe_THR, k_pe_T1R, positions_T, cache_PF)
    return torch.cat([q_nope_THN, q_pe_THR], dim=-1), k_pe_T1R


def mla_qk(
    q_THK: torch.Tensor,
    k_pe_TR: torch.Tensor,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate the rope columns of each query head and the shared rope key.

    Args:
        q_THK: The query, ``[T, H, N + R]``: nope columns, then rope columns.
        k_pe_TR: The rope key shared by all heads, ``[T, R]``.
        positions_T: Each token's position, ``[T]`` int64, or ``None`` for
            ``0..T-1``.
        cache_PF: The complex64 ``ComplexRoPE`` cache, ``[P, R / 2]``.
        backend: ``"native"``, ``"inductor_triton"`` or ``"triton"``.

    Returns:
        The query with its rope columns rotated, ``[T, H, N + R]``, and the
        rotated key, ``[T, 1, R]``, each in its input's dtype, forward and
        backward (the cache and positions take no gradient), with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_mla_qk(q_THK, k_pe_TR, positions_T, cache_PF)
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        return _triton_mla_qk(q_THK, k_pe_TR, positions_T, cache_PF)
    q_out_THK, k_pe_T1R = _INDUCTOR_TRITON_REGION(q_THK, k_pe_TR, positions_T, cache_PF)
    return q_out_THK, k_pe_T1R

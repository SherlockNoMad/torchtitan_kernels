# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cos/sin RoPE: rotate-half rotation by an fp32 cos/sin cache.

Copies torchtitan's ``rope`` local_compile region for ``CosSinRoPE``
(``torchtitan.models.common.rope.CosSinRoPE.forward``): gather each token's
row of the cache (``cache_PC[positions_T]``, or its first ``T`` rows without
positions), split it into ``cos`` and ``sin``, rotate in fp32, and cast back::

    x = query_TNR.float()
    out_TNR = (x * cos_T1R + cat(-x[..., R/2:], x[..., :R/2]) * sin_T1R).type_as(query_TNR)

``key_TKR`` may be ``None``: only the query is rotated and returned. The cache
takes no gradient (it is a buffer). torchtitan's async bounds check on
``positions_T`` is left out; it does not change any output.

Qwen3.5, Qwen3.6 and Qwen3.8 run this region through ``MRoPE`` (a
``CosSinRoPE``) on the first R channels of each head, inside
``partial_rope``. With ``[T]`` positions ``MRoPE`` computes exactly this op;
its ``[T, 3]`` multimodal positions build a different cache (see
``partial_rope``).

Dims: T tokens (dynamic), N query heads, K key heads, R rotary width,
C = 2 * R cache row (cos then sin), P cache positions (the run's max context
length). ``MODEL_DIMS`` lists the fixed dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/cos_sin_rope``). Needs
      ``key_TKR`` and ``positions_T``, which torchtitan's models pass.
    - TRITON: a hand-written Triton kernel (``kernels/triton/cos_sin_rope``),
      one launch forward and one backward for the query and key, each thread
      rotating 8 columns of a head's halves together. Bitwise with native.
      Needs ``positions_T`` too; takes any T, N and K (1 included), any even
      R and any strides; other inputs raise ``ValueError``.

Example:
    >>> query_TNR, key_TKR = cos_sin_rope(query_TNR, key_TKR, positions_T, cache_PC)
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.cos_sin_rope import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.cos_sin_rope import (
    cos_sin_rope as _triton_cos_sin_rope,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, including observed TP cases.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3 0.6B": {"N": 16, "K": 8, "R": 128},
    "Qwen3 1.7B": {"N": 16, "K": 8, "R": 128},
    "Qwen3 4B": {"N": 32, "K": 8, "R": 128},
    "Qwen3 8B": {"N": 32, "K": 8, "R": 128},
    "Qwen3 14B": {"N": 40, "K": 8, "R": 128},
    "Qwen3 32B": {"N": 64, "K": 8, "R": 128},
    "Qwen3 30B-A3B": {"N": 32, "K": 4, "R": 128},
    "Qwen3 235B-A22B": {"N": 64, "K": 4, "R": 128},
    "GPT-OSS 20b": {"N": 64, "K": 8, "R": 64},
    "GPT-OSS 120b": {"N": 64, "K": 8, "R": 64},
    # MRoPE with [T] positions, inside partial_rope (the first R of 256
    # channels per head).
    "Qwen3.5 0.8B": {"N": 8, "K": 2, "R": 64},
    "Qwen3.5 2B": {"N": 8, "K": 2, "R": 64},
    "Qwen3.5 4B": {"N": 16, "K": 4, "R": 64},
    "Qwen3.5 9B": {"N": 16, "K": 4, "R": 64},
    "Qwen3.5 27B": {"N": 24, "K": 4, "R": 64},
    "Qwen3.5 35B-A3B": {"N": 16, "K": 2, "R": 64},
    "Qwen3.5 122B-A10B": {"N": 32, "K": 2, "R": 64},
    "Qwen3.5 397B-A17B": {"N": 32, "K": 2, "R": 64},
    "Qwen3.6 27B": {"N": 24, "K": 4, "R": 64},
    "Qwen3.6 27B (TP4)": {"N": 6, "K": 1, "R": 64},
    "Qwen3.6 35B-A3B": {"N": 16, "K": 2, "R": 64},
    "Qwen3.6 35B-A3B (TP2)": {"N": 8, "K": 1, "R": 64},
    "Qwen3.8 27B": {"N": 24, "K": 4, "R": 64},
    "Qwen3.8 27B (TP4)": {"N": 6, "K": 1, "R": 64},
    "Qwen3.8 2.4T-A95B": {"N": 64, "K": 4, "R": 64},
    "Qwen3.8 2.4T-A95B (TP4)": {"N": 16, "K": 1, "R": 64},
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


def _rotate_half(x_TNR: torch.Tensor) -> torch.Tensor:
    x1_TNR = x_TNR[..., : x_TNR.shape[-1] // 2]
    x2_TNR = x_TNR[..., x_TNR.shape[-1] // 2 :]
    return torch.cat((-x2_TNR, x1_TNR), dim=-1)


def native_cos_sin_rope(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions_T: torch.Tensor | None,
    cache_PC: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's region."""
    num_tokens = query_TNR.shape[0]
    if positions_T is None:
        cache_TC = cache_PC[:num_tokens]
    else:
        cache_TC = cache_PC[positions_T]
    cache_T1C = cache_TC.view(num_tokens, 1, cache_PC.shape[-1])
    if inverse:
        raise NotImplementedError("CosSinRoPE does not support inverse rotation.")

    rotary_dim = query_TNR.shape[-1]
    cos_T1R = cache_T1C[..., :rotary_dim]
    sin_T1R = cache_T1C[..., rotary_dim:]
    query_f_TNR = query_TNR.float()
    query_out_TNR = (query_f_TNR * cos_T1R) + (_rotate_half(query_f_TNR) * sin_T1R)
    if key_TKR is None:
        return query_out_TNR.type_as(query_TNR)

    key_f_TKR = key_TKR.float()
    key_out_TKR = (key_f_TKR * cos_T1R) + (_rotate_half(key_f_TKR) * sin_T1R)
    return query_out_TNR.type_as(query_TNR), key_out_TKR.type_as(key_TKR)


def cos_sin_rope(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions_T: torch.Tensor | None,
    cache_PC: torch.Tensor,
    *,
    inverse: bool = False,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Rotate the query (and key) by each token's row of a cos/sin RoPE cache.

    Args:
        query_TNR: The query, ``[T, N, R]``.
        key_TKR: The key, ``[T, K, R]``, or ``None`` to rotate only the query.
        positions_T: Each token's position, ``[T]`` int64, or ``None`` for
            ``0..T-1``.
        cache_PC: The fp32 RoPE cache, ``[P, 2 * R]``: each position's cos,
            then sin, of its angles (each frequency twice).
        inverse: Must be False: like torchtitan's ``CosSinRoPE``, the op has
            no inverse rotation.
        backend: ``"native"``, ``"inductor_triton"`` or ``"triton"``.

    Returns:
        The rotated query ``[T, N, R]`` if ``key_TKR`` is ``None``, else the
        rotated query and key, each in its input's dtype, forward and backward
        (the cache and positions take no gradient), with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support
            (``inductor_triton``: no ``key_TKR`` or ``positions_T``;
            ``triton``: no ``positions_T``, see its ``kernels.covers``).
        NotImplementedError: ``inverse``, as torchtitan raises.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_cos_sin_rope(
            query_TNR, key_TKR, positions_T, cache_PC, inverse=inverse
        )
    _NUMERICS[backend].check()
    if inverse:
        raise NotImplementedError("CosSinRoPE does not support inverse rotation.")
    if backend == Backend.TRITON.value:
        outputs = _triton_cos_sin_rope(query_TNR, key_TKR, positions_T, cache_PC)
        return outputs[0] if key_TKR is None else outputs
    if key_TKR is None or positions_T is None:
        raise ValueError(
            f"The {backend} backend needs key_TKR and positions_T; torchtitan's "
            "models pass both."
        )
    query_out_TNR, key_out_TKR = _INDUCTOR_TRITON_REGION(
        query_TNR, key_TKR, positions_T, cache_PC
    )
    return query_out_TNR, key_out_TKR

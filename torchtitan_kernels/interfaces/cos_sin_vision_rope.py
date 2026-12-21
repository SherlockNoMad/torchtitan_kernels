# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Vision 2D cos/sin RoPE: rotate-half rotation by each patch's gathered
fp32 cos/sin row.

Implements torchtitan's ``cos_sin_vision_rope`` kernel override
(``CosSinVisionRoPE.apply_rotary_emb`` in
``torchtitan/models/common/rope.py``, which every Qwen3.5-family ViT layer's
``VisionAttention`` calls through ``RoPE.forward``, eagerly)::

    --override cos_sin_vision_rope:torchtitan_kernels.interfaces.cos_sin_vision_rope.cos_sin_vision_rope

For each of the query and the key, with ``cos = rope_cache[..., :D]`` and
``sin = rope_cache[..., D:]``::

    x = x_THD.float()
    out_THD = (x * cos + cat(-x[..., D/2:], x[..., :D/2]) * sin).type_as(x_THD)

both products rounded to fp32 before the add, cast once to the input's
dtype. The backward is eager autograd's: the output gradient, upcast to
fp32, times ``cos``, plus the rotated-back ``sin`` product, summed in fp32
and cast once; ``rope_cache`` takes no gradient. ``key`` may be ``None``:
only the query is rotated and returned. ``inverse=True`` raises
``NotImplementedError``, as torchtitan does. This copies
``CosSinRoPE.apply_rotary_emb``, which the override function calls (no
``local_compile`` region covers it).

Call sites: the ViT of Qwen3.5 (and Qwen3.6, Qwen3.8, which build it with
Qwen3.5's flavors) and of Qwen3.8 Flash-Next's multimodal flavors.
``query`` and ``key`` are the q and k projections split into heads,
contiguous bf16 ``[T, H, D]``. ``rope_cache`` is
``CosSinVisionRoPE._reshape_cache``'s ``cat(cos, sin).unsqueeze(1)``:
contiguous fp32 ``[T, 1, 2D]``, the row and column angles of each patch's
``(row, column)`` position, concatenated, then repeated once along D. Every
caller passes a key and ``inverse=False``.

Dims: T patches (dynamic: the ViT's patches per microbatch), H heads,
rank-local (the q and k projections are colwise TP-sharded), D head dim.
``MODEL_DIMS`` lists each model's fixed dims.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: a hand-written Triton kernel
      (``kernels/triton/cos_sin_vision_rope``) with eager's fp32 products and
      adds, one launch forward and one backward for the query and the key,
      reading each patch's ``rope_cache`` row once for both. Bitwise with
      native. Default: a kernel override calls the op without ``backend=``.
      Takes what every caller passes: a bf16 query and key of one shape
      ``[T, H, D]``, ``inverse=False`` and a contiguous fp32 ``rope_cache``
      that takes no gradient, for any T, H and even D; other inputs raise
      ``ValueError`` (``inverse=True``: ``NotImplementedError``, as native).

Example:
    >>> q_out, k_out = cos_sin_vision_rope(query, key, rope_cache)
    >>> ref_q, ref_k = cos_sin_vision_rope(query, key, rope_cache, backend="native")
    >>> assert torch.equal(q_out, ref_q)  # TRITON declares is_bitwise
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.triton.cos_sin_vision_rope import (
    cos_sin_vision_rope as _triton_cos_sin_vision_rope,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#21,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor with a ViT, rank-local. TP entries are the
# recipes' tensor parallel degrees: Qwen3.6 / Qwen3.8 27B (TP4), Qwen3.6
# 35B-A3B (TP2), and the multimodal debug models' TP2 recipes and
# integration tests. The other recipes shard no heads (FSDP, EP).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.5 debugmodel_mm": {"H": 4, "D": 64},
    "Qwen3.5 debugmodel_mm (TP2)": {"H": 2, "D": 64},
    "Qwen3.5 debugmodel_moe_mm": {"H": 4, "D": 64},
    "Qwen3.5 debugmodel_moe_mm (TP2)": {"H": 2, "D": 64},
    "Qwen3.5 0.8B_mm": {"H": 12, "D": 64},
    "Qwen3.5 2B_mm": {"H": 16, "D": 64},
    "Qwen3.5 4B_mm": {"H": 16, "D": 64},
    "Qwen3.5 9B_mm": {"H": 16, "D": 72},
    "Qwen3.5 27B_mm": {"H": 16, "D": 72},
    "Qwen3.5 35B-A3B_mm": {"H": 16, "D": 72},
    "Qwen3.5 122B-A10B_mm": {"H": 16, "D": 72},
    "Qwen3.5 397B-A17B_mm": {"H": 16, "D": 72},
    "Qwen3.6 debugmodel": {"H": 4, "D": 64},
    "Qwen3.6 debugmodel_moe": {"H": 4, "D": 64},
    "Qwen3.6 debugmodel_moe (TP2)": {"H": 2, "D": 64},
    "Qwen3.6 27B": {"H": 16, "D": 72},
    "Qwen3.6 27B (TP4)": {"H": 4, "D": 72},
    "Qwen3.6 35B-A3B": {"H": 16, "D": 72},
    "Qwen3.6 35B-A3B (TP2)": {"H": 8, "D": 72},
    "Qwen3.8 debugmodel": {"H": 4, "D": 64},
    "Qwen3.8 debugmodel_moe": {"H": 4, "D": 64},
    "Qwen3.8 debugmodel_moe (TP2)": {"H": 2, "D": 64},
    "Qwen3.8 27B": {"H": 16, "D": 72},
    "Qwen3.8 27B (TP4)": {"H": 4, "D": 72},
    "Qwen3.8 Flash-Next debugmodel_mm": {"H": 4, "D": 32},
    "Qwen3.8 Flash-Next 125B-A6B": {"H": 16, "D": 72},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def _rotate_half(x_THD: torch.Tensor) -> torch.Tensor:
    x1_THD = x_THD[..., : x_THD.shape[-1] // 2]
    x2_THD = x_THD[..., x_THD.shape[-1] // 2 :]
    return torch.cat((-x2_THD, x1_THD), dim=-1)


def native_cos_sin_vision_rope(
    query: torch.Tensor,
    key: torch.Tensor | None,
    rope_cache: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's eager function."""
    if inverse:
        raise NotImplementedError("CosSinRoPE does not support inverse rotation.")

    head_dim = query.shape[-1]
    cos_T1D = rope_cache[..., :head_dim]
    sin_T1D = rope_cache[..., head_dim:]
    query_f_THD = query.float()
    query_out_THD = (query_f_THD * cos_T1D) + (_rotate_half(query_f_THD) * sin_T1D)
    if key is None:
        return query_out_THD.type_as(query)

    key_f_THD = key.float()
    key_out_THD = (key_f_THD * cos_T1D) + (_rotate_half(key_f_THD) * sin_T1D)
    return query_out_THD.type_as(query), key_out_THD.type_as(key)


def cos_sin_vision_rope(
    query: torch.Tensor,
    key: torch.Tensor | None,
    rope_cache: torch.Tensor,
    *,
    inverse: bool = False,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Rotate the query (and key) by each patch's 2D cos/sin RoPE row.

    Args:
        query: The query, ``[T, H, D]``.
        key: The key, ``[T, H, D]``, or ``None`` to rotate only the query.
        rope_cache: Each patch's fp32 cos, then sin, ``[T, 1, 2 * D]``
            (``CosSinVisionRoPE._reshape_cache``); no gradient.
        inverse: Must be False: like torchtitan's ``CosSinRoPE``, the op has
            no inverse rotation.
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        The rotated query ``[T, H, D]`` if ``key`` is ``None``, else the
        rotated query and key, each in its input's dtype, forward and backward,
        with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
        NotImplementedError: ``inverse``, as torchtitan raises.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_cos_sin_vision_rope(query, key, rope_cache, inverse=inverse)
    _NUMERICS[backend].check()
    if inverse:
        raise NotImplementedError("CosSinRoPE does not support inverse rotation.")
    return _triton_cos_sin_vision_rope(query, key, rope_cache)

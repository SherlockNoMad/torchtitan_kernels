# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Vision 2D RoPE: rotate adjacent ``(x[2j], x[2j + 1])`` pairs by each
token's gathered rotation, as a complex multiply.

Implements torchtitan's ``complex_vision_rope`` kernel override
(``ComplexVisionRoPE.apply_rotary_emb`` in
``torchtitan/models/common/rope.py``, which every ViT layer's
``VisionAttention`` calls through ``RoPE.forward``, eagerly)::

    --override complex_vision_rope:torchtitan_kernels.interfaces.complex_vision_rope.complex_vision_rope

For each of the query and the key, with ``rope_cache[t, 0, j] = c + i s``::

    out_THD = view_as_real(view_as_complex(x_THD.float()) * rope_cache).type_as(x_THD)

that is, in fp32, ``out[2j] = x[2j] c - x[2j + 1] s`` and
``out[2j + 1] = x[2j] s + x[2j + 1] c``, cast once to the input's dtype.
Eager CUDA's complex multiply rounds the ``s`` products to fp32 and fuses
the ``c`` products: ``fma(x[2j], c, -(x[2j + 1] s))`` and
``fma(x[2j + 1], c, x[2j] s)``. ``inverse`` rotates by ``conj(rope_cache)``.
The backward rotates each output gradient, upcast to fp32, by the conjugate
the same way and casts it once to the input's dtype; ``rope_cache`` takes no
gradient. ``key`` may be ``None``: only the query is rotated and returned.
This copies the eager branch of ``ComplexRoPE.apply_rotary_emb``, which the
override function calls (no ``local_compile`` region covers it).

Call sites: the 2D RoPE of the Muse Spark NaViT (also Muse Glimmer 1.0 and
1.5, column pairs before row pairs) and of the Kimi K2.5 / K2.7 MoonViT
(also Kimi-VL) and the Kimi K3 ViT (column and row pairs interleaved). The
pair layout is applied when ``ComplexVisionRoPE._reshape_cache`` gathers
``rope_cache`` from the tokens' ``(row, column)`` positions, so the rotation
itself is the same for both. ``query`` and ``key`` are the q and k
projections split into heads, contiguous bf16 ``[T, H, D]``; every caller
passes a key and ``inverse=False``.

Dims: T patches (dynamic: the ViT's patches per microbatch), H heads,
rank-local (the q and k projections are colwise TP-sharded), D head dim,
F = D / 2 pairs. ``rope_cache`` is complex64 ``[T, 1, F]``. ``MODEL_DIMS``
lists each model's fixed dims.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/complex_vision_rope``): one kernel
      forward and one backward, each rotating the query and the key and
      reading ``rope_cache`` once. Bitwise with native. Takes what every
      caller passes: a contiguous bf16 query and key of one shape,
      ``inverse=False`` and a contiguous complex64 ``rope_cache`` that takes
      no gradient; other inputs raise ``ValueError``.
    - TRITON: a hand-written Triton kernel
      (``kernels/triton/complex_vision_rope``) with eager's FMAs, one launch
      forward and one backward, loading and storing whole bf16 pairs. Bitwise
      with native, and faster than INDUCTOR_TRITON at every model's dims.
      Default: a kernel override calls the op without ``backend=``. Takes the
      same inputs as INDUCTOR_TRITON, and any T, H and even D (1 included);
      other inputs raise ``ValueError``.

Example:
    >>> q_out, k_out = complex_vision_rope(query, key, rope_cache)
    >>> ref_q, ref_k = complex_vision_rope(query, key, rope_cache, backend="native")
    >>> assert torch.equal(q_out, ref_q)  # TRITON declares is_bitwise
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.complex_vision_rope import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.complex_vision_rope import (
    complex_vision_rope as _triton_complex_vision_rope,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#39,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor with a vision encoder, rank-local. TP entries
# are the recipes' tensor parallel degrees: Muse Spark's SLAKE RL generators
# (TP4), Muse Glimmer 1.5's Geometry3K RL trainer and generators (TP2), and
# the multimodal debug models' integration tests (TP2). The other recipes
# shard no heads (FSDP, EP).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Muse Spark 816B-A42B_mm": {"H": 16, "D": 96},
    "Muse Spark 816B-A42B_mm (TP4)": {"H": 4, "D": 96},
    "Muse Spark debugmodel_mm": {"H": 4, "D": 16},
    "Muse Spark debugmodel_mm (TP2)": {"H": 2, "D": 16},
    "Muse Glimmer 30B_mm": {"H": 16, "D": 96},
    "Muse Glimmer debugmodel_mm": {"H": 4, "D": 16},
    "Muse Glimmer debugmodel_mm (TP2)": {"H": 2, "D": 16},
    "Muse Glimmer 1.5 30B_mm": {"H": 16, "D": 96},
    "Muse Glimmer 1.5 30B_mm (TP2)": {"H": 8, "D": 96},
    "Muse Glimmer 1.5 debugmodel_mm": {"H": 4, "D": 16},
    "Kimi K2.7 Kimi-VL-A3B": {"H": 16, "D": 72},
    "Kimi K2.7 Kimi-K2.5": {"H": 16, "D": 72},
    "Kimi K2.7 debugmodel": {"H": 4, "D": 64},
    "Kimi K3 Kimi-K3_mm": {"H": 12, "D": 128},
    "Kimi K3 debugmodel_mm": {"H": 4, "D": 128},
    "Kimi K3.1 Kimi-K3.1-Pro_mm": {"H": 12, "D": 128},
    "Kimi K3.1 debugmodel_mm": {"H": 4, "D": 128},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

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


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/complex_vision_rope.json.
_SAFETY: dict[str, Safety] = {
    Backend.INDUCTOR_TRITON.value: Safety(
        memory_safe=True,
        race_free=True,
        terminates=True,
        initialized=True,
        schedule_deterministic=True,
    ),
    Backend.TRITON.value: Safety(
        memory_safe=True,
        race_free=True,
        terminates=True,
        initialized=True,
        schedule_deterministic=True,
    ),
}


def get_safety(backend: str) -> Safety | None:
    """What ``backend``'s kernels guarantee about how they execute, as ptxv
    checked them; None for native, which is PyTorch's own code."""
    return _SAFETY.get(backend)


def native_complex_vision_rope(
    query: torch.Tensor,
    key: torch.Tensor | None,
    rope_cache: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's eager function."""
    if inverse:
        rope_cache = rope_cache.conj()

    query_THF = torch.view_as_complex(query.float().reshape(*query.shape[:-1], -1, 2))
    query_out_THD = (
        torch.view_as_real(query_THF * rope_cache).flatten(-2).type_as(query)
    )
    if key is None:
        return query_out_THD

    key_THF = torch.view_as_complex(key.float().reshape(*key.shape[:-1], -1, 2))
    key_out_THD = torch.view_as_real(key_THF * rope_cache).flatten(-2).type_as(key)
    return query_out_THD, key_out_THD


def complex_vision_rope(
    query: torch.Tensor,
    key: torch.Tensor | None,
    rope_cache: torch.Tensor,
    *,
    inverse: bool = False,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Rotate the query (and key) by each token's 2D RoPE rotation.

    Args:
        query: The query, ``[T, H, D]``.
        key: The key, ``[T, H, D]``, or ``None`` to rotate only the query.
        rope_cache: Each token's rotation per pair, complex64 ``[T, 1, D / 2]``
            (``ComplexVisionRoPE._reshape_cache``); no gradient.
        inverse: Rotate by the opposite angles (the conjugate rotation).
        backend: ``"triton"`` (default), ``"inductor_triton"`` or ``"native"``.

    Returns:
        The rotated query ``[T, H, D]`` if ``key`` is ``None``, else the
        rotated query and key, each in its input's dtype, forward and backward,
        with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_complex_vision_rope(query, key, rope_cache, inverse=inverse)
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        if inverse:
            raise ValueError("complex_vision_rope (triton) takes inverse=False.")
        return _triton_complex_vision_rope(query, key, rope_cache)
    query_out, key_out = _INDUCTOR_TRITON_REGION(
        query, key, rope_cache, inverse=inverse
    )
    return query_out, key_out

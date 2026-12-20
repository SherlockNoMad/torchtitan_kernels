# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Spark attention input preparation: split the fused qkv, norm, scale and rotate.

Copies torchtitan's ``muse_spark_attention_qk`` local_compile region
(``torchtitan.models.muse_spark.model.MuseSparkAttention._prepare_query_key_value``)::

    qkv_TKSH = qkv_TC.view(T, -1, G + 2, H)
    query_TNH, key_TKH, value_TKH = split(qkv_TKSH, [G, 1, 1], -2), each made contiguous
    query_TNH = rms_norm(query_TNH, eps) * scale_query_by
    key_TKH = rms_norm(key_TKH, eps)
    query_TNH = (query_TNH * temperature_T).to(query dtype)   # if position temperature
    query_TNH, key_TKH = complex_rope(query_TNH, key_TKH, positions_T, cache_PF)  # if RoPE

The query and key norms are weightless RMSNorms (every Muse Spark flavor's
``qk_norm``). The position temperature, applied when both its scales are
given, is ``max(1, log((positions_T + 1) / floor_scale) * query_scale + 1)``
in fp32. RoPE is ``ComplexRoPE`` (``complex_rope``); ``cache_PF`` is ``None``
on layers without RoPE. Muse Spark 816B-A42B rotates its sliding-window
layers and leaves its global layers unrotated, without position temperature.

Dims: T tokens (dynamic), N query heads, K KV heads, G = N / K query heads per
KV head, S = G + 2 heads per KV head in the fused projection (G queries, a key,
a value), H head dim, C = K * S * H fused qkv channels, F = H / 2 frequency
pairs, P cache positions (the run's max context length).
``MODEL_DIMS`` lists the fixed dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/muse_spark_attention_qk``), one pass per direction
      over the fused qkv, that add in the order of native's RMSNorm, torch's
      fused CuTe-DSL kernel (``torch._native``). Bitwise with native on GB300
      (sm_103) with torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl 4.8.1
      and Triton 3.9.0; other builds or GPUs can change native's order.
      Nothing checks the target at run time. Inputs the kernels don't take
      run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.complex_rope import native_complex_rope
from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.muse_spark_attention_qk import (
    covers as _triton_covers,
    muse_spark_attention_qk as _triton_muse_spark_attention_qk,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, including observed tensor-parallel cases.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Muse Spark 816B-A42B": {"N": 128, "K": 16, "H": 64},
    "Muse Spark 816B-A42B (TP4)": {"N": 32, "K": 4, "H": 64},
    "Muse Spark 816B-A42B (TP8)": {"N": 16, "K": 2, "H": 64},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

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


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/muse_spark_attention_qk.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _backward_kernel (backward at Muse
    # Spark 816B-A42B (TP4) @ 1 tokens): ptxv can't check it: error: Error: sass 0x03c0:
    # FFMA2 operand R30.F32x2.HI_LO.NP not modeled `FMUL2 R30, R30.F32x2.HI_LO.NP,
    # R28.F32x2.HI_LO`
    Backend.TRITON.value: Safety(
        memory_safe=False,
        race_free=False,
        terminates=False,
        initialized=False,
        schedule_deterministic=False,
    ),
}


def get_safety(backend: str) -> Safety | None:
    """What ``backend``'s kernels guarantee about how they execute, as ptxv
    checked them; None for native, which is PyTorch's own code."""
    return _SAFETY.get(backend)


def native_muse_spark_attention_qk(
    qkv_TC: torch.Tensor,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor | None,
    *,
    heads_per_kv: int,
    head_dim: int,
    norm_eps: float,
    scale_query_by: float,
    position_temperature_floor_scale: float | None,
    position_temperature_query_scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's eager region."""
    num_tokens = qkv_TC.shape[0]
    qkv_TKSH = qkv_TC.view(num_tokens, -1, heads_per_kv + 2, head_dim)
    query_TKGH, key_TK1H, value_TK1H = torch.split(
        qkv_TKSH, [heads_per_kv, 1, 1], dim=-2
    )
    query_TNH = query_TKGH.reshape(num_tokens, -1, head_dim).contiguous()
    key_TKH = key_TK1H.reshape(num_tokens, -1, head_dim).contiguous()
    value_TKH = value_TK1H.reshape(num_tokens, -1, head_dim).contiguous()

    query_TNH = (
        torch.nn.functional.rms_norm(query_TNH, (head_dim,), None, norm_eps)
        * scale_query_by
    )
    key_TKH = torch.nn.functional.rms_norm(key_TKH, (head_dim,), None, norm_eps)

    floor_scale = position_temperature_floor_scale
    query_scale = position_temperature_query_scale
    if floor_scale is not None and query_scale is not None:
        if positions_T is None:
            raise ValueError("positions are required for attention temperature tuning")
        temperature_T = (
            torch.log((positions_T.float() + 1.0) / floor_scale) * query_scale + 1.0
        ).clamp_min(1.0)
        query_TNH = (query_TNH * temperature_T.reshape(-1, 1, 1)).to(query_TNH.dtype)

    if cache_PF is not None:
        query_TNH, key_TKH = native_complex_rope(
            query_TNH, key_TKH, positions_T, cache_PF
        )
    return query_TNH, key_TKH, value_TKH


def muse_spark_attention_qk(
    qkv_TC: torch.Tensor,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor | None,
    *,
    heads_per_kv: int,
    head_dim: int,
    norm_eps: float,
    scale_query_by: float,
    position_temperature_floor_scale: float | None,
    position_temperature_query_scale: float | None,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split Muse Spark's fused qkv projection into the query, key and value attention reads.

    Args:
        qkv_TC: The fused ``wqkv`` output, ``[T, (N + 2 * K) * H]``: per KV
            head, its G query heads, its key, then its value.
        positions_T: Each token's position, ``[T]`` int64, or ``None`` for
            ``0..T-1`` (required with position temperature).
        cache_PF: The complex64 ``ComplexRoPE`` cache, ``[P, H / 2]``, or
            ``None`` for a layer without RoPE.
        heads_per_kv: G, the query heads per KV head.
        head_dim: H.
        norm_eps: The query and key RMSNorms' epsilon.
        scale_query_by: The query's scale after its norm.
        position_temperature_floor_scale: The position temperature's floor
            scale, or ``None`` for no temperature.
        position_temperature_query_scale: The position temperature's query
            scale, or ``None`` for no temperature.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        The query ``[T, N, H]``, key ``[T, K, H]`` and value ``[T, K, H]``,
        contiguous, in ``qkv_TC``'s dtype, forward and backward (the cache and
        positions take no gradient), with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), inputs it doesn't support, or
            position temperature without positions.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        implementation = native_muse_spark_attention_qk
    else:
        _NUMERICS[backend].check()
        covered = _triton_covers(
            qkv_TC, positions_T, cache_PF, heads_per_kv=heads_per_kv, head_dim=head_dim
        )
        # Inputs the kernels don't take: native, which is bitwise with itself.
        implementation = (
            _triton_muse_spark_attention_qk
            if covered
            else native_muse_spark_attention_qk
        )
    return implementation(
        qkv_TC,
        positions_T,
        cache_PF,
        heads_per_kv=heads_per_kv,
        head_dim=head_dim,
        norm_eps=norm_eps,
        scale_query_by=scale_query_by,
        position_temperature_floor_scale=position_temperature_floor_scale,
        position_temperature_query_scale=position_temperature_query_scale,
    )

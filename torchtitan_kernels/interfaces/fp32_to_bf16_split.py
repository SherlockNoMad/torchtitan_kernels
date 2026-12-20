# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Split fp32 ``x_TO`` into bf16 pieces that sum back to it, concatenated along ``dim``.

``hi = bf16(x)``, ``mid = bf16(x - hi)``, ``lo = bf16(x - hi - mid)``, each
rounded to nearest, ties to even, and subtracted in fp32. ``num_pieces = 2``
returns ``[hi, mid]``, ``3`` returns ``[hi, mid, lo]``; ``dim = 0`` stacks the
pieces along rows, ``[P * T, O]``, ``dim = 1`` along columns, ``[T, P * O]``.
The bf16 -> fp32 upcasts shift the bits rather than cast.

Copies torchtitan's ``fp32_to_bf16_split`` local_compile region
(``torchtitan.models.common.linear.hi_mid_lo_linear._split_into_bf16_pieces``):
``HiMidLoLinear``'s backward splits its fp32 ``grad_output`` this way for bf16
GEMMs, along rows when out_features > tokens (an LM head), else along columns
(a router). It runs only in backward, on a tensor that takes no gradient.

Dims: T rows, tokens (dynamic); O columns, out_features; P pieces
(``num_pieces``: 3 for routers, ``backward_mode="hi_mid_lo"``, 2 for Muse
Spark's LM head, ``"hi_mid"``). ``MODEL_DIMS`` lists the fixed dims of each
model that runs the op. Inkling 2's router keeps an fp32 weight, so its
backward takes the fp32 fallback and never splits.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/fp32_to_bf16_split``).
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.fp32_to_bf16_split import (
    REGION as _INDUCTOR_TRITON_REGION,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, including observed TP cases.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Muse Spark 816B-A42B LM head": {"O": 202048, "P": 2},
    "Muse Spark 816B-A42B (TP4) LM head": {"O": 50512, "P": 2},
    "Muse Spark 816B-A42B (TP8) LM head": {"O": 25256, "P": 2},
    "Muse Spark 816B-A42B router": {"O": 256, "P": 3},
    "Qwen3 30B-A3B router": {"O": 128, "P": 3},
    "Qwen3 235B-A22B router": {"O": 128, "P": 3},
    "Qwen3.5 35B-A3B router": {"O": 256, "P": 3},
    "Qwen3.5 122B-A10B router": {"O": 256, "P": 3},
    "Qwen3.5 397B-A17B router": {"O": 512, "P": 3},
    "Qwen3.6 35B-A3B router": {"O": 256, "P": 3},
    "Qwen3.8 2.4T-A95B router": {"O": 512, "P": 3},
    "Qwen3.8-Flash-Next 125B-A6B-text router": {"O": 512, "P": 3},
    "Qwen4 35B-A3B router": {"O": 256, "P": 3},
    "DeepSeek-V3 16B router": {"O": 64, "P": 3},
    "DeepSeek-V3 236B router": {"O": 160, "P": 3},
    "DeepSeek-V3 671B router": {"O": 256, "P": 3},
    "DeepSeek-V4 deepseek_v4_flash router": {"O": 256, "P": 3},
    "DeepSeek-V4 deepseek_v4_pro router": {"O": 384, "P": 3},
    "gpt-oss 20b router": {"O": 32, "P": 3},
    "gpt-oss 120b router": {"O": 128, "P": 3},
    "Kimi K2.7 moonlight-16B-A3B router": {"O": 64, "P": 3},
    "Kimi K2.7 Kimi-VL-A3B router": {"O": 64, "P": 3},
    "Kimi K2.7 Kimi-K2.5 router": {"O": 384, "P": 3},
    "Kimi K3 Kimi-K3 router": {"O": 896, "P": 3},
    "Kimi K3.1 Kimi-K3.1-Pro router": {"O": 896, "P": 3},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/fp32_to_bf16_split.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First:
    # triton_poi_fused___lshift____to_copy_sub_view_0 (forward): not checked: first runs
    # at 32769 tokens with 51955200 threads, over the 1048576 ptxv can simulate here
    Backend.INDUCTOR_TRITON.value: Safety(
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


def _upcast_to_fp32_by_shift(x_bf16: torch.Tensor) -> torch.Tensor:
    return (x_bf16.view(torch.int16).to(torch.int32) << 16).view(torch.float32)


def native_fp32_to_bf16_split(
    x_TO: torch.Tensor, num_pieces: int, dim: int
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    hi_TO = x_TO.to(torch.bfloat16)
    rest_TO = x_TO - _upcast_to_fp32_by_shift(hi_TO)
    if num_pieces == 2:
        return torch.cat([hi_TO, rest_TO.to(torch.bfloat16)], dim=dim)
    mid_TO = rest_TO.to(torch.bfloat16)
    lo_TO = (rest_TO - _upcast_to_fp32_by_shift(mid_TO)).to(torch.bfloat16)
    return torch.cat([hi_TO, mid_TO, lo_TO], dim=dim)


def fp32_to_bf16_split(
    x_TO: torch.Tensor,
    num_pieces: int,
    dim: int,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Split an fp32 tensor into bf16 pieces that sum back to it.

    Args:
        x_TO: The fp32 tensor, ``[T, O]``.
        num_pieces: 2 for ``[hi, mid]`` (about 16 of the 24 significant
            bits), 3 for ``[hi, mid, lo]`` (exact for ``|x| >= 2^-110``).
        dim: 0 to stack the pieces along rows, 1 along columns.
        backend: ``"native"`` or ``"inductor_triton"``.

    Returns:
        The pieces, bf16, ``[P * T, O]`` (``dim = 0``) or ``[T, P * O]``
        (``dim = 1``), with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_fp32_to_bf16_split(x_TO, num_pieces, dim)
    _NUMERICS[backend].check()
    (pieces,) = _INDUCTOR_TRITON_REGION(x_TO, num_pieces, dim)
    return pieces

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Scatter of packed vision features into the text sequence.

Copies torchtitan's ``scatter_vision_embeds`` kernel override point
(``torchtitan.models.common.multimodal.scatter_vision_embeds``): a
multimodal model writes each image's (or video's) vision encoder rows over
its placeholder tokens. Entry ``i`` of ``vision_positions`` is ``(_, s_i,
n_i)``, Python ints, the runs disjoint; it owns the vision rows ``[o_i, o_i +
n_i)``, ``o_i`` the sum of ``n`` over the entries before it. The output is a
new ``[T, D]`` tensor: ``out[s_i + j] = vision_embeds[o_i + j]`` cast to
``inputs_embeds``' dtype, and ``inputs_embeds`` elsewhere. The backward is
autograd's: ``inputs_embeds`` gets ``grad_out`` with the run rows zeroed, and
``vision_embeds`` the run rows of ``grad_out`` in vision row order, cast to
its dtype. That gradient is a sum of one zero-padded gradient per entry, so
with two entries or more (empty runs included) a -0.0 in it becomes +0.0.
Runs that don't consume exactly ``vision_embeds.shape[0]`` rows raise a
ValueError.

Dims: T tokens (the TP-gathered sequence; dynamic), D the model dim, V the
packed vision rows (dynamic; every image's tokens, after the 2x2 patch
merge). ``MODEL_DIMS`` lists D for each Qwen3.6 flavor; Qwen3.5's,
Qwen3.8-Flash-Next's, Kimi K2.7's and Kimi K3's multimodal models call the
same function.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/scatter_vision_embeds``), one pass over the tokens
      each way, every row finding its run in a table of the runs. Pure data
      movement and casts, which keep the -0.0 rule above: bitwise with native.
      Inputs the kernels don't take, and runs that leave the sequence or
      overlap, raise ``ValueError``. Default: torchtitan's kernel override
      passes no ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.scatter_vision_embeds import (
    scatter_vision_embeds as _triton_scatter_vision_embeds,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#32,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor. The scatter runs on the TP-gathered sequence,
# so D is the full model dim at every TP degree.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.6 27B": {"D": 5120},
    "Qwen3.6 35B-A3B": {"D": 2048},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

_NUMERICS: dict[str, Numerics] = {
    # Not batch invariant: whether the vision gradient keeps a -0.0 depends on
    # how many images the batch packs (one keeps it, two or more don't).
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/scatter_vision_embeds.json.
_SAFETY: dict[str, Safety] = {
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


def native_scatter_vision_embeds(
    inputs_embeds: torch.Tensor,
    vision_embeds: torch.Tensor,
    *,
    vision_positions: list[tuple[int, int, int]],
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's function."""
    inputs_embeds = inputs_embeds.clone()
    vision_offset = 0
    for _, vision_start, num_tokens in vision_positions:
        inputs_embeds[vision_start : vision_start + num_tokens] = vision_embeds[
            vision_offset : vision_offset + num_tokens
        ].to(inputs_embeds.dtype)
        vision_offset += num_tokens

    if vision_offset != vision_embeds.shape[0]:
        raise ValueError(
            f"Vision placeholder runs consume {vision_offset} embeddings but "
            f"the packed vision output contains {vision_embeds.shape[0]}."
        )
    return inputs_embeds


def scatter_vision_embeds(
    inputs_embeds: torch.Tensor,
    vision_embeds: torch.Tensor,
    *,
    vision_positions: list[tuple[int, int, int]],
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Copy packed vision features into the text sequence at placeholder runs.

    torchtitan passes ``vision_embeds`` by keyword; it can be passed either
    way.

    Args:
        inputs_embeds: ``[T, D]`` text embeddings; left unchanged.
        vision_embeds: ``[V, D]`` packed vision features.
        vision_positions: ``(_, s_i, n_i)`` per run, from torchtitan's
            ``get_vision_positions``: run ``i`` writes ``n_i`` vision rows at
            token ``s_i``.
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        ``[T, D]`` in ``inputs_embeds``' dtype, forward and backward, with the
        numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), inputs it doesn't support, or
            runs that don't consume exactly ``V`` vision rows.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_scatter_vision_embeds(
            inputs_embeds, vision_embeds, vision_positions=vision_positions
        )
    _NUMERICS[backend].check()
    return _triton_scatter_vision_embeds(
        inputs_embeds, vision_embeds, vision_positions=vision_positions
    )

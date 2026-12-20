# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling 2 block mix: ``sum_B softmax_B(s_TBD . q_QD / sqrt(D)) * s_TBD``.

Copies torchtitan's ``inkling2_block_mix`` local_compile region in Inkling 2
(``inkling2.model._mix_blocks``): each of Q learned queries attends, at each
token, over the block snapshots and the current partial block, in fp32 with
autocast off. The states ``s_TBD`` are the snapshots (already RMS-normalized,
fp32) followed by the RMS-normalized partial block.

Call sites: a layer's attention input (Q = 1, or Q = 3 for the query, key and
value of a full-attention layer; bf16 partial), its MLP input (Q = 1; fp32
partial) and the final mix before the LM head (Q = 1; bf16 partial). The
queries are fp32 parameters.

Dims: T tokens (dynamic), Q queries (1 or 3, by call site), B block snapshots
(dynamic: 1 to 8 in Inkling 2 2-small, one per block of 6 layers so far),
D model dim. ``MODEL_DIMS`` lists the fixed dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - TRITON: hand-written Triton kernels (``kernels/triton/inkling2_block_mix``)
      that add, round and order every reduction as ATen's kernels do for
      native: its row sums over D, warp softmax, sums over the queries,
      the query gradient's sums over tokens and autograd's accumulation of
      them. Bitwise with native on GB300 (sm_103) with
      torch 2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs
      can change native's order. Nothing checks the target at run time.
      Inputs the kernels don't take run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.inkling2_block_mix import (
    covers as _triton_covers,
    inkling2_block_mix as _triton_inkling2_block_mix,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Inkling 2 2-small": {"D": 4608},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

# Not batch invariant: with a few tokens (2), eager's fp32 reductions over D
# schedule differently and change the scores' bits.
_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    # Bitwise on the target above, so batch variant as native is: below 16
    # rows (tokens, or tokens x queries) the row sums' layout changes.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/inkling2_block_mix.json.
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


def native_inkling2_block_mix(
    query: torch.Tensor,
    partial_TD: torch.Tensor,
    *blocks_TD: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    with torch.autocast(partial_TD.device.type, enabled=False):
        query_QD = query.reshape(-1, partial_TD.size(-1))
        partial_float_TD = partial_TD.float()
        normed_TD = partial_float_TD * torch.rsqrt(
            partial_float_TD.square().mean(dim=-1, keepdim=True) + eps
        )
        states = [*blocks_TD, normed_TD]
        scores_TQB = torch.stack(
            [(s_TD.unsqueeze(1) * query_QD).sum(-1) for s_TD in states], -1
        )
        probs_TQB = (scores_TQB * query_QD.size(-1) ** -0.5).softmax(-1)
        out_TQD = probs_TQB[..., 0, None] * states[0].unsqueeze(1)
        for b, s_TD in enumerate(states[1:], 1):
            out_TQD = out_TQD + probs_TQB[..., b, None] * s_TD.unsqueeze(1)
        return out_TQD


def inkling2_block_mix(
    query: torch.Tensor,
    partial_TD: torch.Tensor,
    *blocks_TD: torch.Tensor,
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Mix the block snapshots and the current partial block at each token.

    Args:
        query: The learned queries, ``[Q, D]``, or ``[D]`` for Q = 1.
        partial_TD: The current partial block, ``[T, D]``, not yet normalized.
        *blocks_TD: The block snapshots, each ``[T, D]``, RMS-normalized.
        eps: The RMS normalization's eps for the partial block.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        The mix for each query, ``[T, Q, D]``, fp32, forward and backward,
        with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_inkling2_block_mix(query, partial_TD, *blocks_TD, eps=eps)
    _NUMERICS[backend].check()
    if not _triton_covers(query, partial_TD, *blocks_TD):
        # Inputs the kernels don't take: native, which is bitwise with itself.
        return native_inkling2_block_mix(query, partial_TD, *blocks_TD, eps=eps)
    return _triton_inkling2_block_mix(query, partial_TD, *blocks_TD, eps=eps)

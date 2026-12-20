# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MoE padded permute: received rows from rank-major to padded expert-major order.

Copies torchtitan's ``moe_permute_and_pad`` kernel override point
(``torchtitan.models.common.moe.token_dispatcher._permute_and_pad``), which
``TorchAOTokenDispatcher`` (the dispatcher of quantized grouped GEMMs, MXFP8
or NVFP4, without DeepEP or HybridEP) runs after the dispatch all-to-all. It
calls torchao's ``permute_and_pad``.

The R input rows arrive rank-major: segment ``(r, j)`` holds the
``num_global_tokens_per_local_expert_E[r * e + j]`` rows that rank r sent to
local expert j (EP ranks, e local experts). Expert j's group gets ``m[j] =
round_up(max(sum_r count[r, j], pad_multiple), pad_multiple)`` rows. The
padded output has ``P = round_up(R + e * pad_multiple, pad_multiple)`` rows,
a bound on ``sum_j m[j]`` set by the shapes alone: expert j's group starts at
``sum_{i < j} m[i]`` and holds its rows from rank 0, 1, ..., EP - 1, each
segment in input order, then zero rows up to ``m[j]``; rows after the last
group are zero. Also returned: the int32 ``[P]`` input row of each output row
(-1 for zero rows) and the int32 ``[e]`` group sizes ``m``.

The backward is the input's gradient: ``grad_input[i] = 0 + grad_output[p]``
for the one ``p`` whose input row is ``i``. The reference's gather backward
adds each row's gradient into a zero-filled buffer (an accumulating
``index_put``), so a -0.0 becomes +0.0, and the padding rows' gradients are
dropped.

Dims: R received rows (dynamic; about T * K for T tokens per rank under
balanced routing), D the model dim, EP the expert-parallel degree, e local
experts (E / EP), ``pad`` the quantized grouped GEMM's group multiple. None
of them shards further. ``MODEL_DIMS`` lists the layouts the dispatcher runs.

Backends:
    - NATIVE: eager PyTorch and torchao, the reference. Reproduces
      torchtitan's function (needs torchao).
    - TRITON: hand-written Triton kernels
      (``kernels/triton/moe_permute_and_pad``, shared with
      ``moe_unpermute_and_unpad``): the layout from the counts in one small
      kernel, then one pass that writes each padded row (a copy or zeros)
      and its index; the backward copies each row's gradient back, added to
      +0.0 as native's. Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0. Nothing checks the target
      at run time. Inputs the kernels don't take raise ``ValueError``.
      Default: a kernel override calls the op without ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.moe_permute_and_pad import (
    moe_permute_and_pad as _triton_moe_permute_and_pad,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#36,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Layouts per model and recipe: the model dim, top-k (the received rows are
# about T * K), the EP degree, the local experts and the group multiple. No
# shipped recipe uses this dispatcher; DeepSeek V3 671B's NVFP4 recipe uses
# HybridEP, with the same padding (128). These are its EP 64 layout with
# NVFP4's padding and with MXFP8's (32).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek V3 671B NVFP4 (EP64)": {"D": 7168, "K": 8, "EP": 64, "e": 4, "pad": 128},
    "DeepSeek V3 671B MXFP8 (EP64)": {"D": 7168, "K": 8, "EP": 64, "e": 4, "pad": 32},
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


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/moe_permute_and_pad.json.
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


def native_moe_permute_and_pad(
    routed_input_RD: torch.Tensor,
    num_global_tokens_per_local_expert_E: torch.Tensor,
    *,
    ep_size: int,
    pad_multiple: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference implementation: the same calls as torchtitan's function."""
    from torchao.prototype.moe_training.ep.permute import permute_and_pad

    num_local_experts = num_global_tokens_per_local_expert_E.shape[0] // ep_size
    (
        _padded_input_shape,
        padded_PD,
        permuted_indices_P,
        group_sizes_e,
        _group_offsets,
    ) = permute_and_pad(
        routed_input_RD,
        num_global_tokens_per_local_expert_E,
        ep_size,
        num_local_experts,
        pad_multiple,
    )
    return padded_PD, permuted_indices_P, group_sizes_e


def moe_permute_and_pad(
    routed_input_RD: torch.Tensor,
    num_global_tokens_per_local_expert_E: torch.Tensor,
    *,
    ep_size: int,
    pad_multiple: int,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reorder received rows to expert-major order, each expert's group padded.

    Args:
        routed_input_RD: The received rows ``[R, D]``, rank-major.
        num_global_tokens_per_local_expert_E: Integer ``[EP * e]``, the rows
            of each (rank, local expert) segment, rank-major; sums to R.
        ep_size: EP, the expert-parallel degree (1 without EP).
        pad_multiple: Each expert's group is a multiple of it, at least one.
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        ``(padded_PD, permuted_indices_P, group_sizes_e)``: the padded rows
        ``[P, D]`` in the input's dtype, the int32 input row of each (-1 for
        zero rows) and the int32 group sizes ``[e]``. Only ``padded_PD`` has a
        gradient. The numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    kwargs = dict(ep_size=ep_size, pad_multiple=pad_multiple)
    if backend == Backend.NATIVE.value:
        return native_moe_permute_and_pad(
            routed_input_RD, num_global_tokens_per_local_expert_E, **kwargs
        )
    _NUMERICS[backend].check()
    return _triton_moe_permute_and_pad(
        routed_input_RD, num_global_tokens_per_local_expert_E, **kwargs
    )

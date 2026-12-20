# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MoE padded unpermute: expert outputs back to rank-major order, padding dropped.

Copies torchtitan's ``moe_unpermute_and_unpad`` kernel override point
(``torchtitan.models.common.moe.token_dispatcher._unpermute_and_unpad``),
which ``TorchAOTokenDispatcher`` (the dispatcher of quantized grouped GEMMs,
MXFP8 or NVFP4, without DeepEP or HybridEP) runs before the combine
all-to-all. It undoes ``moe_permute_and_pad``: ``out[permuted_indices[p]] =
routed_output_RD[p]`` for every padded row ``p`` with ``permuted_indices[p] >=
0``, each of the R output rows written once (a copy); padding rows are
dropped.

The backward is ``routed_output_RD``'s gradient: ``grad_output[
permuted_indices[p]]`` for real rows and zero for padding rows (the
reference gathers from the output gradient with a zero row appended).

Dims: R rows (dynamic; about T * K for T tokens per rank under balanced
routing), P = ``round_up(R + e * pad, pad)`` padded rows, D the model dim, EP
the expert-parallel degree, e local experts (E / EP), ``pad`` the quantized
grouped GEMM's group multiple. Only R, P and D reach the op (the layout is in
``permuted_indices``); ``MODEL_DIMS`` lists the layouts the dispatcher runs.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels (``moe_permute_and_pad``'s, in
      ``kernels/triton/moe_permute_and_pad``): one pass that copies each real
      padded row to its output row, and a backward that gathers the output
      gradient's rows, zero rows for padding. Bitwise with native on GB300
      (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
      Nothing checks the target at run time. Inputs the kernels don't take
      raise ``ValueError``. Default: a kernel override calls the op without
      ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.moe_unpermute_and_unpad import (
    moe_unpermute_and_unpad as _triton_moe_unpermute_and_unpad,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#37,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Layouts per model and recipe: the model dim, top-k (the rows are about
# T * K), the EP degree, the local experts and the group multiple. No shipped
# recipe uses this dispatcher; DeepSeek V3 671B's NVFP4 recipe uses HybridEP,
# with the same padding (128). These are its EP 64 layout with NVFP4's
# padding and with MXFP8's (32).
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
# keeps it equal to the op's record, verification/records/moe_unpermute_and_unpad.json.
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


def native_moe_unpermute_and_unpad(
    routed_output_RD: torch.Tensor,
    permuted_indices: torch.Tensor,
    *,
    input_shape: torch.Size,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's function."""
    num_rows, *feature_shape = input_shape
    out_unpermuted_RD = routed_output_RD.new_empty((num_rows + 1, *feature_shape))
    out_unpermuted_RD[permuted_indices, :] = routed_output_RD
    return out_unpermuted_RD[:-1]


def moe_unpermute_and_unpad(
    routed_output_RD: torch.Tensor,
    permuted_indices: torch.Tensor,
    *,
    input_shape: torch.Size,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Restore rank-major order and drop the padding rows.

    Args:
        routed_output_RD: The expert outputs ``[P, D]``, padded expert-major.
        permuted_indices: The int32 ``[P]`` row of each padded row in the
            output: every row in ``[0, R)`` once, -1 for padding rows.
        input_shape: ``(R, D)``.
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        The rows ``[R, D]`` in ``routed_output_RD``'s dtype. The numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_moe_unpermute_and_unpad(
            routed_output_RD, permuted_indices, input_shape=input_shape
        )
    _NUMERICS[backend].check()
    return _triton_moe_unpermute_and_unpad(
        routed_output_RD, permuted_indices, input_shape=input_shape
    )

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4 HC post mixing: ``y[t, j] = post[t, j] * x[t] + sum_i comb[t, i, j] * residual[t, i]``.

Copies torchtitan's ``deepseek_v4_hc_post`` kernel override point
(``torchtitan.models.deepseek_v4.mhc._hc_post``, called by ``HcPost``): after
an attention or MoE block, its output ``x`` is written into each of the M
hyper-connection branches, scaled by ``post``, on top of the branches'
mixture ``comb`` of the residual branches. ``post`` and ``comb`` come from
``HcPre`` (``deepseek_v4_hc_split_sinkhorn``).

Both products and the sum over ``i`` are float32 (the bf16 operands promote
exactly), the two terms add in float32, and the result rounds once to
``x``'s dtype. Backward: gradients for all four inputs; ``x``'s and
``residual``'s sum over ``j`` in float32 and round once to their dtype,
``post``'s and ``comb``'s sum over D in float32.

Dims: T tokens (dynamic; sequence parallelism shards them), M = ``hc_mult``
hyper-connection branches, D model dim. ``MODEL_DIMS`` lists the fixed dims
of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels (``kernels/triton/deepseek_v4_hc_post``)
      that sum over the branches and over D in the order of ATen's reductions.
      Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs can
      change native's order. Nothing checks the target at run time. It raises
      ``ValueError`` for inputs it doesn't take (``covers``: other dtypes or
      layouts, D outside 128-8064 or not a multiple of 4). Default: a kernel
      override calls the op without ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.deepseek_v4_hc_post import (
    deepseek_v4_hc_post as _triton_deepseek_v4_hc_post,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#7,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor. The residual stream isn't tensor-parallel: TP
# (with sequence parallelism) shards T only.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V4 deepseek_v4_flash": {"M": 4, "D": 4096},
    "DeepSeek-V4 deepseek_v4_pro": {"M": 4, "D": 7168},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    # Bitwise on the target above, so batch-variant as native is.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/deepseek_v4_hc_post.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: <2 launches together> (backward at
    # DeepSeek-V4 deepseek_v4_flash @ 1 tokens): ptxv can't check it: error: Error: sass
    # 0x0d40: FFMA2 operand R26.F32x2.HI_LO.NP not modeled `FADD2 R24,
    # R26.F32x2.HI_LO.NP, -R24.F32x2.HI_LO.NP`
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


def native_deepseek_v4_hc_post(
    x_TD: torch.Tensor,
    residual_TMD: torch.Tensor,
    post_TM: torch.Tensor,
    comb_TMM: torch.Tensor,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's function."""
    y_TMD = post_TM.unsqueeze(-1) * x_TD.unsqueeze(-2) + torch.sum(
        comb_TMM.unsqueeze(-1) * residual_TMD.unsqueeze(-2), dim=1
    )
    return y_TMD.type_as(x_TD)


def deepseek_v4_hc_post(
    x_TD: torch.Tensor,
    residual_TMD: torch.Tensor,
    post_TM: torch.Tensor,
    comb_TMM: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Write a block's output into the HC branches on top of their mixture.

    Args:
        x_TD: The block's output, ``[T, D]`` in the stream dtype (bf16 in
            mixed-precision training).
        residual_TMD: The HC branches, ``[T, M, D]`` in ``x_TD``'s dtype.
        post_TM: Each branch's weight for ``x_TD``, ``[T, M]`` float32.
        comb_TMM: The branch mixing weights, ``[T, M, M]`` float32:
            ``comb_TMM[t, i, j]`` weighs branch ``i`` in output branch ``j``.
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        ``post * x + sum_i comb[:, i] * residual[:, i]``, ``[T, M, D]`` in
        ``x_TD``'s dtype, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_deepseek_v4_hc_post(x_TD, residual_TMD, post_TM, comb_TMM)
    _NUMERICS[backend].check()
    return _triton_deepseek_v4_hc_post(x_TD, residual_TMD, post_TM, comb_TMM)

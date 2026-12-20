# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4 HC branch reduction: ``y[t] = sum_m pre[t, m] * x[t, m]``.

Copies torchtitan's ``deepseek_v4_hc_pre_reduce`` kernel override point
(``torchtitan.models.deepseek_v4.mhc._hc_pre_reduce``, called by ``HcPre``):
before an attention or MoE block, the M hyper-connection branches are
reduced to the block's single input, weighted by ``pre`` (from
``deepseek_v4_hc_split_sinkhorn``).

``x`` is the branches already cast to float32 by the caller. The products
and the sum over ``m`` are float32, rounded once to ``out_dtype`` (the stream
dtype). Backward: ``x``'s gradient is ``pre * g`` and ``pre``'s sums over D,
both in float32 (``g`` the output gradient promoted to float32).

Dims: T tokens (dynamic; sequence parallelism shards them), M = ``hc_mult``
hyper-connection branches, D model dim. ``MODEL_DIMS`` lists the fixed dims
of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/deepseek_v4_hc_pre_reduce``) that sum over the
      branches and over D in the order of ATen's reductions. Bitwise with
      native on GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton
      3.9.0; other builds or GPUs can change native's order. Nothing checks
      the target at run time. It raises ``ValueError`` for inputs it doesn't
      take (``covers``: other dtypes or layouts, ``out_dtype`` other than
      bf16, M other than 4, D outside 128-8064 or not a multiple of 4).
      Default: a kernel override calls the op without ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.deepseek_v4_hc_pre_reduce import (
    deepseek_v4_hc_pre_reduce as _triton_deepseek_v4_hc_pre_reduce,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#13,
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
# keeps it equal to the op's record,
# verification/records/deepseek_v4_hc_pre_reduce.json.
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


def native_deepseek_v4_hc_pre_reduce(
    x_TMD: torch.Tensor, pre_TM: torch.Tensor, *, out_dtype: torch.dtype
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's function."""
    return torch.sum(pre_TM.unsqueeze(-1) * x_TMD, dim=-2).to(out_dtype)


def deepseek_v4_hc_pre_reduce(
    x_TMD: torch.Tensor,
    pre_TM: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Reduce the HC branches to one, weighted by ``pre``.

    Args:
        x_TMD: The HC branches, ``[T, M, D]`` float32 (cast by the caller).
        pre_TM: Each branch's weight, ``[T, M]`` float32.
        out_dtype: The output dtype, the stream dtype (bf16 in mixed-precision
            training).
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        ``sum_m pre[:, m] * x[:, m]``, ``[T, D]`` in ``out_dtype``, forward
        and backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_deepseek_v4_hc_pre_reduce(x_TMD, pre_TM, out_dtype=out_dtype)
    _NUMERICS[backend].check()
    return _triton_deepseek_v4_hc_pre_reduce(x_TMD, pre_TM, out_dtype=out_dtype)

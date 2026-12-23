# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4 HC mixing logits:
``mixes = (x @ hc_fn.T) * rsqrt(mean(x * x, -1) + norm_eps)``.

Copies torchtitan's ``deepseek_v4_hc_pre_mixes`` kernel override point
(``torchtitan.models.deepseek_v4.mhc._hc_pre_mixes``, called by ``HcPre``):
before an attention or MoE block, the M hyper-connection branches, flattened
to one row of F = M * D values per token and cast to float32 by the caller,
are projected onto C = (2 + M) * M mixing logits (which
``deepseek_v4_hc_split_sinkhorn`` turns into ``pre``, ``post`` and
``comb``), scaled by each row's RMS factor. The scale multiplies the GEMM's
output; it is not applied to ``x`` first.

Everything is float32: the GEMM ``F.linear(x, hc_fn)`` runs in full fp32 as
long as TF32 is off for matmuls (``torch.backends.cuda.matmul.allow_tf32``,
off by default in PyTorch and in torchtitan); TF32 changes the GEMM's bits.
Eager's backward runs autograd's formula per op: the product's (``g * r``
into the GEMM's backward, two GEMMs; ``sum(g * L, -1)`` into the RMS chain),
then rsqrt's, the mean's and the square's backward, each rounded in fp32.
``x`` reaches autograd as two gradient terms, the GEMM's and then the
square's, which autograd adds to ``x``'s other gradients (``HcPre`` also
reads ``x`` in ``deepseek_v4_hc_pre_reduce``) one at a time.

Dims: T tokens (dynamic; sequence parallelism shards them), M = ``hc_mult``
hyper-connection branches, D model dim; the op sees F = M * D and C =
(2 + M) * M = 24. ``MODEL_DIMS`` lists the fixed dims of each model that
runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: native's GEMM, the same call (the same cuBLAS kernels and
      bits, TF32 or not; autograd runs its backward as native's), then
      hand-written Triton kernels (``kernels/triton/deepseek_v4_hc_pre_mixes``)
      for the rest: the sum of squares over F in the order of ATen's mean, the
      RMS factor and the product, and their backward, rounded per op as
      native's. ``x``'s two gradient terms reach autograd from two nodes, in
      native's order. Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs can
      change native's order. Nothing checks the target at run time. It raises
      ``ValueError`` for inputs it doesn't take (``covers``: other dtypes or
      layouts, T below 16, F outside 128-32768 or not a multiple of 4).
      Default: a kernel override calls the op without ``backend``.
"""

import enum

import torch
import torch.nn.functional as F

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.triton.deepseek_v4_hc_pre_mixes import (
    deepseek_v4_hc_pre_mixes as _triton_deepseek_v4_hc_pre_mixes,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#10,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor (F = M * D, C = (2 + M) * M). The residual
# stream isn't tensor-parallel and hc_fn is replicated: TP (with sequence
# parallelism) shards T only, and EP doesn't touch the op.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V4 deepseek_v4_flash": {"M": 4, "D": 4096},
    "DeepSeek-V4 deepseek_v4_pro": {"M": 4, "D": 7168},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

_NUMERICS: dict[str, Numerics] = {
    # The GEMMs are per token in math, but eager's fp32 GEMMs pick their
    # kernel by the token count (and the mean over F changes order below 16
    # rows), so a token's logits and gradient change with T.
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    # Bitwise on the target above; native's GEMMs, so not batch invariant.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_deepseek_v4_hc_pre_mixes(
    x: torch.Tensor, hc_fn: torch.Tensor, *, norm_eps: float
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's function."""
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
    return F.linear(x, hc_fn) * rsqrt


def deepseek_v4_hc_pre_mixes(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    *,
    norm_eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """The HC mixing logits of each token's flattened branches.

    Args:
        x: The HC branches flattened per token, ``[T, F]`` float32 (cast by
            the caller).
        hc_fn: The mixing projection, ``[C, F]`` float32 (an ``HcPre``
            parameter).
        norm_eps: The RMS epsilon.
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        ``(x @ hc_fn.T) * rsqrt(mean(x * x, -1) + norm_eps)``, ``[T, C]``
        float32, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_deepseek_v4_hc_pre_mixes(x, hc_fn, norm_eps=norm_eps)
    _NUMERICS[backend].check()
    return _triton_deepseek_v4_hc_pre_mixes(x, hc_fn, norm_eps=norm_eps)

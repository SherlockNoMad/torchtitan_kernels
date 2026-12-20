# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4 HC Sinkhorn split: mixing logits to ``pre``, ``post`` and Sinkhorn-normalized ``comb``.

Copies torchtitan's ``deepseek_v4_hc_split_sinkhorn`` kernel override point
(``torchtitan.models.deepseek_v4.mhc._hc_split_sinkhorn``, called by
``HcSplitSinkhorn`` in ``HcPre``). With ``a, b, c = mixes.split([M, M, M * M],
-1)``, all in float32:

- ``pre = sigmoid(a * hc_scale[0] + hc_base[:M]) + eps``, ``[T, M]``;
- ``post = 2 * sigmoid(b * hc_scale[1] + hc_base[M:2M])``, ``[T, M]``;
- ``comb``, ``[T, M, M]``: ``z = c.view(T, M, M) * hc_scale[2] +
  hc_base[2M:].view(M, M)``, ``comb = softmax(z, -1) + eps``, a column
  normalization ``comb / (comb.sum(-2) + eps)``, then ``sinkhorn_iters - 1``
  rounds of a row normalization (``sum(-1)``) and a column normalization
  (``sum(-2)``), each dividing by the sum plus ``eps``.

Backward: gradients for ``mixes`` and for the parameters ``hc_scale`` and
``hc_base``, which sum over all T tokens.

Dims: T tokens (dynamic; sequence parallelism shards them), M = ``hc_mult``
hyper-connection branches, C = (2 + M) * M mixing logits per token.
``MODEL_DIMS`` lists the fixed dims of each model that runs the op; every
flavor runs ``sinkhorn_iters = 20`` and ``eps = 1e-6``.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/deepseek_v4_hc_split_sinkhorn``) that replay native's
      ops with its rounding and ATen's summation orders, the sums over T of
      the parameters' gradients included. Bitwise with native on GB300
      (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0; other
      builds or GPUs can change native's order. Nothing checks the target at
      run time. It raises ``ValueError`` for inputs it doesn't take
      (``covers``: other dtypes or layouts, M other than 4). Default: a
      kernel override calls the op without ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.deepseek_v4_hc_split_sinkhorn import (
    deepseek_v4_hc_split_sinkhorn as _triton_deepseek_v4_hc_split_sinkhorn,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#8,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor (the mixing is replicated across TP ranks).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V4 deepseek_v4_flash": {"M": 4},
    "DeepSeek-V4 deepseek_v4_pro": {"M": 4},
}

# The scalars every flavor passes.
SINKHORN_ITERS = 20
EPS = 1e-6


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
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
# keeps it equal to the op's record,
# verification/records/deepseek_v4_hc_split_sinkhorn.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _backward_kernel (backward at
    # DeepSeek-V4 deepseek_v4_flash @ 1 tokens): ptxv can't check it: error: Error: sass
    # 0x37f0: FFMA2 operand R38.F32x2.HI_LO.NP not modeled `FADD2 R46, R46.F32x2.HI_LO,
    # R38.F32x2.HI_LO.NP`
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


def native_deepseek_v4_hc_split_sinkhorn(
    mixes_TC: torch.Tensor,
    hc_scale_3: torch.Tensor,
    hc_base_C: torch.Tensor,
    *,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's function."""
    pre, post, comb = mixes_TC.split([hc_mult, hc_mult, hc_mult * hc_mult], dim=-1)
    comb = comb.unflatten(-1, (hc_mult, hc_mult))

    pre = (
        torch.sigmoid(
            pre * hc_scale_3[0]
            + hc_base_C[:hc_mult].view(*([1] * (pre.ndim - 1)), hc_mult)
        )
        + eps
    )
    post = 2 * torch.sigmoid(
        post * hc_scale_3[1]
        + hc_base_C[hc_mult : 2 * hc_mult].view(*([1] * (post.ndim - 1)), hc_mult)
    )
    comb = comb * hc_scale_3[2] + hc_base_C[2 * hc_mult :].view(
        *([1] * (comb.ndim - 2)), hc_mult, hc_mult
    )

    # eps goes after the softmax, not in its denominator, as torchtitan's.
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def deepseek_v4_hc_split_sinkhorn(
    mixes_TC: torch.Tensor,
    hc_scale_3: torch.Tensor,
    hc_base_C: torch.Tensor,
    *,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split HC mixing logits into ``pre``, ``post`` and ``comb`` weights.

    Args:
        mixes_TC: The mixing logits, ``[T, C]`` float32, C = (2 + M) * M.
        hc_scale_3: The ``HcPre`` scale parameter, ``[3]`` float32.
        hc_base_C: The ``HcPre`` bias parameter, ``[C]`` float32.
        hc_mult: M, the number of HC branches.
        sinkhorn_iters: Sinkhorn rounds: one column normalization after the
            softmax, then ``sinkhorn_iters - 1`` row-then-column rounds.
        eps: Added after the sigmoid of ``pre``, after the softmax, and to
            every normalizing sum.
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        ``(pre [T, M], post [T, M], comb [T, M, M])`` float32, forward and
        backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_deepseek_v4_hc_split_sinkhorn(
            mixes_TC,
            hc_scale_3,
            hc_base_C,
            hc_mult=hc_mult,
            sinkhorn_iters=sinkhorn_iters,
            eps=eps,
        )
    _NUMERICS[backend].check()
    return _triton_deepseek_v4_hc_split_sinkhorn(
        mixes_TC,
        hc_scale_3,
        hc_base_C,
        hc_mult=hc_mult,
        sinkhorn_iters=sinkhorn_iters,
        eps=eps,
    )

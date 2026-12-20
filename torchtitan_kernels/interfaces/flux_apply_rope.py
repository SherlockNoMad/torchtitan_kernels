# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Flux RoPE: rotate each query/key channel pair by its explicit 2x2 matrix.

Implements torchtitan's ``flux_apply_rope`` kernel override (Flux's
``apply_rope`` in ``torchtitan/models/flux/layers.py``, which every
``DoubleStreamBlock``, ``SingleStreamBlock`` and ``SelfAttention`` calls)::

    --override flux_apply_rope:torchtitan_kernels.interfaces.flux_apply_rope.flux_apply_rope

For each head and channel pair ``(x0, x1) = (x[..., 2p], x[..., 2p + 1])`` of
the query and the key, with ``M = freqs_cis[b, l, 0, p]`` and both promoted to
float32::

    out[..., 2p + i] = M[i, 0] * x0 + M[i, 1] * x1    (i = 0, 1)

Each product is rounded to float32, then the sum, then the result to the
input's dtype. The backward applies the transpose of ``M`` the same way;
``freqs_cis`` (built from token positions by ``EmbedND``) takes no gradient.

Dims: B images (dynamic: the recipe's microbatch rows), L tokens per image
(text then image latent patches; the recipes vary it with the image size, the
T5 length and context parallelism), H heads, K head dim, P = K / 2 channel
pairs. ``freqs_cis`` is ``[B, L, 1, P, 2, 2]``: float32 as ``EmbedND`` builds
it, bf16 when FSDP casts the block inputs to the parameter dtype (every Flux
recipe). ``MODEL_DIMS`` lists each recipe's fixed dims, rank-local.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels (``kernels/triton/flux_apply_rope``),
      one launch forward and one backward, each reading a token's
      ``freqs_cis`` once for its heads of both tensors. Default: a kernel
      override calls the op without ``backend=``. Takes contiguous bf16
      queries and keys of one shape with K = 128 (every Flux flavor) and a
      contiguous bf16 or fp32 ``freqs_cis`` that takes no gradient; other
      inputs raise ``ValueError``.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/flux_apply_rope``). Takes the inputs
      TRITON takes, with B, L and H at least 2.

Example:
    >>> xq_out, xk_out = flux_apply_rope(xq, xk, freqs_cis)
    >>> ref_q, ref_k = flux_apply_rope(xq, xk, freqs_cis, backend="native")
    >>> assert torch.equal(xq_out, ref_q)  # TRITON declares is_bitwise
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.flux_apply_rope import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.flux_apply_rope import (
    flux_apply_rope as _triton_flux_apply_rope,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#25,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per recipe, rank-local. L is text plus image tokens: a 256-pixel
# image is 256 latent patches, after 512 T5 tokens (flux-dev) or 256 (the
# others). B, dynamic, is 32 (flux-dev), 64 (flux-schnell) and 4 (the debug
# recipes) rows per microbatch.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Flux flux-dev": {"L": 768, "H": 24, "K": 128},
    "Flux flux-schnell": {"L": 512, "H": 24, "K": 128},
    "Flux flux-debug": {"L": 512, "H": 12, "K": 128},
    # flux_debugmodel_hsdp2x2_cp2_validation: CP shards L.
    "Flux flux-debug (CP2)": {"L": 256, "H": 12, "K": 128},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.INDUCTOR_TRITON.value: Numerics(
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
# keeps it equal to the op's record, verification/records/flux_apply_rope.json.
_SAFETY: dict[str, Safety] = {
    Backend.INDUCTOR_TRITON.value: Safety(
        memory_safe=True,
        race_free=True,
        terminates=True,
        initialized=True,
        schedule_deterministic=True,
    ),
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


def native_flux_apply_rope(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's ``apply_rope``.

    Shape suffixes: B, L, H, P as above; O = 2 output channels of a pair (1
    where broadcast), I = 2 input channels of a pair.
    """
    xq_BLHPOI = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_BLHPOI = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    xq_out_BLHPO = (
        freqs_cis[..., 0] * xq_BLHPOI[..., 0] + freqs_cis[..., 1] * xq_BLHPOI[..., 1]
    )
    xk_out_BLHPO = (
        freqs_cis[..., 0] * xk_BLHPOI[..., 0] + freqs_cis[..., 1] * xk_BLHPOI[..., 1]
    )
    return (
        xq_out_BLHPO.reshape(*xq.shape).type_as(xq),
        xk_out_BLHPO.reshape(*xk.shape).type_as(xk),
    )


def flux_apply_rope(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate each channel pair of the queries and keys by its 2x2 RoPE matrix.

    Args:
        xq: The queries, ``[B, L, H, K]``.
        xk: The keys, ``[B, L, H, K]``.
        freqs_cis: One rotation matrix per token and channel pair,
            ``[B, L, 1, K / 2, 2, 2]``, float32 or bf16; no gradient.
        backend: ``"triton"`` (default), ``"inductor_triton"`` or
            ``"native"``.

    Returns:
        The rotated queries and keys, contiguous, in the shapes and dtypes of
        ``xq`` and ``xk``, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_flux_apply_rope(xq, xk, freqs_cis)
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        return _triton_flux_apply_rope(xq, xk, freqs_cis)
    xq_out, xk_out = _INDUCTOR_TRITON_REGION(xq, xk, freqs_cis)
    return xq_out, xk_out

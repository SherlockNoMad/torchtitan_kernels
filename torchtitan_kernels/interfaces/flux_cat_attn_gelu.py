# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Flux single-stream concat: ``cat(attn_BLD, gelu_tanh(mlp_BLF))`` on the last dim.

Implements torchtitan's ``flux_cat_attn_gelu`` kernel override (Flux's
``_cat_attn_and_gelu`` in ``torchtitan/models/flux/layers.py``, which every
``SingleStreamBlock`` calls on the input of its ``linear2``)::

    --override flux_cat_attn_gelu:torchtitan_kernels.interfaces.flux_cat_attn_gelu.flux_cat_attn_gelu

``out[..., :D] = attn_BLD`` and ``out[..., D:] = gelu(mlp_BLF)`` with the tanh
approximation, computed in float32 and rounded once to the input dtype. The
backward passes ``grad_out[..., :D]`` to ``attn_BLD`` (a view of the output
gradient, as eager's) and the tanh-GELU derivative times ``grad_out[..., D:]``
to ``mlp_BLF``.

Dims: B images (dynamic: the recipe's microbatch rows), L tokens per image
(text then image latent patches; the recipes vary it with the image size, the
T5 length and context parallelism), D model dim (the attention output's H
heads times head dim), F MLP hidden dim. ``attn_BLD`` is the contiguous
attention output; ``mlp_BLF`` is the last F columns of ``linear1``'s
``[B, L, 3 * D + F]`` output (after q, k and v), a strided view.
``MODEL_DIMS`` lists each recipe's fixed dims, rank-local.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels (``kernels/triton/flux_cat_attn_gelu``),
      one launch forward and one backward, with 16-byte loads and stores.
      Default: a kernel override calls the op without ``backend=``. Takes
      bf16 inputs with unit stride along the last dim (any other strides);
      others raise ``ValueError``.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/flux_cat_attn_gelu``). Takes bf16
      inputs in the block's layouts: ``attn_BLD`` contiguous, ``mlp_BLF`` a
      view of wider rows (any row stride), B and L at least 2.

Example:
    >>> out_BLC = flux_cat_attn_gelu(attn_BLD, mlp_BLF)
    >>> ref_BLC = flux_cat_attn_gelu(attn_BLD, mlp_BLF, backend="native")
    >>> assert torch.equal(out_BLC, ref_BLC)  # TRITON declares is_bitwise
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.flux_cat_attn_gelu import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.flux_cat_attn_gelu import (
    flux_cat_attn_gelu as _triton_flux_cat_attn_gelu,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#26,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per recipe, rank-local. L is text plus image tokens: a 256-pixel
# image is 256 latent patches, after 512 T5 tokens (flux-dev) or 256 (the
# others). B, dynamic, is 32 (flux-dev), 64 (flux-schnell) and 4 (the debug
# recipes) rows per microbatch.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Flux flux-dev": {"L": 768, "D": 3072, "F": 12288},
    "Flux flux-schnell": {"L": 512, "D": 3072, "F": 12288},
    "Flux flux-debug": {"L": 512, "D": 1536, "F": 6144},
    # flux_debugmodel_hsdp2x2_cp2_validation: CP shards L.
    "Flux flux-debug (CP2)": {"L": 256, "D": 1536, "F": 6144},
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


def native_flux_cat_attn_gelu(
    attn_BLD: torch.Tensor, mlp_BLF: torch.Tensor
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's
    ``_cat_attn_and_gelu``."""
    return torch.cat(
        (attn_BLD, torch.nn.functional.gelu(mlp_BLF, approximate="tanh")), dim=2
    )


def flux_cat_attn_gelu(
    attn_BLD: torch.Tensor,
    mlp_BLF: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Concatenate the attention output with the tanh-GELU of the MLP input.

    Args:
        attn_BLD: The attention output, ``[B, L, D]``.
        mlp_BLF: The MLP input, ``[B, L, F]``.
        backend: ``"triton"`` (default), ``"inductor_triton"`` or
            ``"native"``.

    Returns:
        ``cat(attn_BLD, gelu_tanh(mlp_BLF))``, a contiguous ``[B, L, D + F]``
        tensor in the input dtype, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_flux_cat_attn_gelu(attn_BLD, mlp_BLF)
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        return _triton_flux_cat_attn_gelu(attn_BLD, mlp_BLF)
    (out_BLC,) = _INDUCTOR_TRITON_REGION(attn_BLD, mlp_BLF)
    return out_BLC

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MXFP8 cast of a linear's activation or gradient, in 1x32 blocks.

Copies torchtitan's ``mxfp8_linear_quantize_1x32`` kernel override point
(``torchtitan.quantization.mxfp8.linear._quantize_mxfp8_1x32``): every
activation and gradient cast of ``MXFP8Linear``. The input is cast rowwise for
FPROP and colwise for WGRAD (in forward when the linear saves its input in
MXFP8, else in backward); the output gradient is cast rowwise for DGRAD and
colwise for WGRAD. The op runs with autograd off and has no gradient.

``x`` (``[M, K]`` bf16) is zero-padded to ``M_pad = ceil(M / 32) * 32`` rows,
then cast per block of 32 elements, along a row (rowwise) or down a column
(colwise), in float32: the block's scale is the E8M0 byte ``e`` of the
smallest power of two ``2^(e - 127) >= amax * float32(1 / 448)`` (RCEIL),
0 for an all-zero block and 255 for a block holding NaN or Inf; each element
is ``x * 2^(127 - e)`` cast to float8_e4m3fn, rounding to nearest even and
saturating at +-448 (``0x7F`` throughout a block with ``e = 255``). The
scales are returned swizzled into the 128 x 4 tiles ``F.scaled_mm`` reads.

Dims: M rows (tokens, dynamic), K the features cast (a linear's input
features, or its output features for the gradient), a multiple of 32.
``MODEL_DIMS`` lists K, and the orientations, of each cast DeepSeek-V3 671B's
MXFP8 recipe runs on its dense linears (attention, shared experts, the dense
layers' FFN and the LM head). Kimi K3's and Flux's MXFP8 recipes cast
through the same function at their own K.

Backends:
    - NATIVE: TorchAO's CUDA cast and Triton scale swizzle, the reference.
      Reproduces torchtitan's function. Needs TorchAO and a GPU of compute
      capability 10.0 or later.
    - TRITON: one hand-written Triton kernel
      (``kernels/triton/mxfp8_linear_quantize_1x32``) that casts both
      orientations and writes the swizzled scales in one pass over ``x``,
      reading ``x`` in place (any strides, no padded copy). Bitwise with
      native on GB300 (sm_103) with torch 2.17.0.dev20261215+cu132, Triton
      3.9.0 and TorchAO 0.19.0.dev; nothing checks the target at run time.
      Doesn't need TorchAO. Inputs the kernel doesn't take raise
      ``ValueError``. Default: torchtitan's kernel override passes no
      ``backend``.
"""

import enum

import torch
import torch.nn.functional as F

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.mxfp8_linear_quantize_1x32 import (
    mxfp8_linear_quantize_1x32 as _triton_mxfp8_linear_quantize_1x32,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#20,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# DeepSeek-V3 671B's MXFP8 dense linears (no tensor parallelism; dim 7168,
# q_lora 1536, kv_lora 512 + rope 64, 128 heads, shared experts 2048 wide,
# dense FFN 18432 wide, vocab 129280), one entry per distinct cast. An input
# is cast rowwise in forward, then colwise in backward, unless the linear
# saves it in MXFP8 (wkv_b, shared w2, dense w2), when forward casts both. Every
# output gradient is cast both ways.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V3 671B wq_a, wkv_a, w13, lm_head input, fprop": {
        "K": 7168,
        "rowwise": True,
        "colwise": False,
    },
    "DeepSeek-V3 671B wq_a, wkv_a, w13, lm_head input, wgrad": {
        "K": 7168,
        "rowwise": False,
        "colwise": True,
    },
    "DeepSeek-V3 671B wq_b input, fprop": {
        "K": 1536,
        "rowwise": True,
        "colwise": False,
    },
    "DeepSeek-V3 671B wq_b input, wgrad": {
        "K": 1536,
        "rowwise": False,
        "colwise": True,
    },
    "DeepSeek-V3 671B wkv_b input": {"K": 512, "rowwise": True, "colwise": True},
    "DeepSeek-V3 671B wo input, fprop": {"K": 16384, "rowwise": True, "colwise": False},
    "DeepSeek-V3 671B wo input, wgrad": {"K": 16384, "rowwise": False, "colwise": True},
    "DeepSeek-V3 671B shared w2 input": {"K": 2048, "rowwise": True, "colwise": True},
    "DeepSeek-V3 671B dense w2 input": {"K": 18432, "rowwise": True, "colwise": True},
    "DeepSeek-V3 671B wq_a grad": {"K": 1536, "rowwise": True, "colwise": True},
    "DeepSeek-V3 671B wq_b grad": {"K": 24576, "rowwise": True, "colwise": True},
    "DeepSeek-V3 671B wkv_a grad": {"K": 576, "rowwise": True, "colwise": True},
    "DeepSeek-V3 671B wkv_b grad": {"K": 32768, "rowwise": True, "colwise": True},
    "DeepSeek-V3 671B wo, w2 grad": {"K": 7168, "rowwise": True, "colwise": True},
    "DeepSeek-V3 671B shared w13 grad": {"K": 4096, "rowwise": True, "colwise": True},
    "DeepSeek-V3 671B dense w13 grad": {"K": 36864, "rowwise": True, "colwise": True},
    "DeepSeek-V3 671B lm_head grad": {"K": 129280, "rowwise": True, "colwise": True},
}

# torchtitan's _MXFP8_BLOCK_SIZE and _MXFP8_SCALING_MODE.
_BLOCK_SIZE = 32
_SCALING_MODE = "rceil"


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

_NUMERICS: dict[str, Numerics] = {
    # Not batch invariant: a colwise block spans 32 rows (tokens), so a token's
    # colwise cast depends on its neighbors.
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    # Bitwise on the target above.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record,
# verification/records/mxfp8_linear_quantize_1x32.json.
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


def _pad_rows(x_MK: torch.Tensor) -> torch.Tensor:
    num_rows = x_MK.shape[0]
    num_padded_rows = ((num_rows + _BLOCK_SIZE - 1) // _BLOCK_SIZE) * _BLOCK_SIZE
    if num_padded_rows == num_rows:
        return x_MK
    return F.pad(x_MK, (0, 0, 0, num_padded_rows - num_rows))


def native_mxfp8_linear_quantize_1x32(
    x_MK: torch.Tensor, *, rowwise: bool, colwise: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference implementation: the same calls as torchtitan's function."""
    from torchao.prototype.mx_formats.kernels import (
        mxfp8_quantize_cuda,
        triton_mx_block_rearrange,
    )

    x_MK = _pad_rows(x_MK.contiguous())
    qdata_row_MK, qdata_col_MK, scale_row, scale_col = mxfp8_quantize_cuda(
        x_MK, rowwise=rowwise, colwise=colwise, scaling_mode=_SCALING_MODE
    )
    if rowwise:
        scale_row = triton_mx_block_rearrange(scale_row)
    if colwise:
        scale_col = triton_mx_block_rearrange(scale_col)
    return qdata_row_MK, qdata_col_MK, scale_row, scale_col


def mxfp8_linear_quantize_1x32(
    x_MK: torch.Tensor,
    *,
    rowwise: bool,
    colwise: bool,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cast ``x_MK`` to MXFP8 GEMM operands with 1x32 blocks.

    Args:
        x_MK: ``[M, K]`` bf16, any strides; ``K`` is a multiple of 32.
        rowwise: Produce the rowwise operand.
        colwise: Produce the colwise operand. At least one of the two is set.
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        ``(qdata_row_MK, qdata_col_MK, scale_row, scale_col)``, with the
        numerics ``get_numerics(backend)`` declares, for ``x`` zero-padded to
        ``M_pad = ceil(M / 32) * 32`` rows:

        - ``qdata_row_MK``: ``[M_pad, K]`` float8_e4m3fn, row-major;
        - ``qdata_col_MK``: ``[M_pad, K]`` float8_e4m3fn, column-major
          (strides ``(1, M_pad)``);
        - ``scale_row``: the ``[M_pad, K / 32]`` rowwise scales, swizzled;
        - ``scale_col``: the ``[K, M_pad / 32]`` colwise scales, swizzled.

        A swizzled ``[R, C]`` scale matrix is a contiguous ``[ceil(R / 128) *
        128, ceil(C / 4) * 4]`` float8_e8m0fnu tensor of 128 x 4 tiles
        (``SWIZZLE_32_4_4``), zero-padded. The outputs of an orientation not
        requested are empty.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_mxfp8_linear_quantize_1x32(x_MK, rowwise=rowwise, colwise=colwise)
    _NUMERICS[backend].check()
    return _triton_mxfp8_linear_quantize_1x32(x_MK, rowwise=rowwise, colwise=colwise)

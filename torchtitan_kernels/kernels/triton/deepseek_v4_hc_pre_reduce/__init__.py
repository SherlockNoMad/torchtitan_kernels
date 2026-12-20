# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.deepseek_v4_hc_pre_reduce``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.deepseek_v4_hc_pre_reduce import kernels
from torchtitan_kernels.kernels.triton.deepseek_v4_hc_pre_reduce.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor], out_dtype: torch.dtype) -> list[torch.Tensor]:
    return [kernels.forward(*primals, out_dtype)]


def _forward_fake(
    primals: list[torch.Tensor], out_dtype: torch.dtype
) -> list[torch.Tensor]:
    x_TMD = primals[0]
    return [x_TMD.new_empty(x_TMD.shape[0], x_TMD.shape[2], dtype=out_dtype)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    out_dtype: torch.dtype,
) -> list[torch.Tensor]:
    """The gradients of ``x`` and ``pre``."""
    return list(kernels.backward(tangents[0].contiguous(), *primals))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    out_dtype: torch.dtype,
) -> list[torch.Tensor]:
    return [torch.empty_like(p) for p in primals]


_OP = TritonOp(
    "deepseek_v4_hc_pre_reduce",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1),
    # The backward reads x and pre, not the output.
    saved_results=(),
)


def deepseek_v4_hc_pre_reduce(
    x_TMD: torch.Tensor, pre_TM: torch.Tensor, *, out_dtype: torch.dtype
) -> torch.Tensor:
    """``sum_m pre[:, m] * x[:, m]`` in ``out_dtype``, as native's; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(x_TMD, pre_TM, out_dtype=out_dtype):
        raise ValueError(
            "triton deepseek_v4_hc_pre_reduce doesn't cover these inputs: it "
            "takes contiguous CUDA fp32 x [T, 4, D] and pre [T, 4] with a bf16 "
            "out_dtype, T >= 1 and D a multiple of 4 from 128 to "
            f"{kernels.MAX_D}"
        )
    (y_TD,) = _OP(x_TMD, pre_TM, out_dtype=out_dtype)
    return y_TD

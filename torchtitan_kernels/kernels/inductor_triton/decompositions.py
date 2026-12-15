# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Decompositions that make Inductor round as eager ATen does.

A recipe adds the ones its reference needs to ``DECOMPOSITIONS``.
"""

import torch

aten = torch.ops.aten


def sigmoid_backward_as_eager(grad_out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``sigmoid_backward`` rounded as ATen's CUDA kernel rounds it.

    ATen computes ``grad_out * (1 - y) * y`` in the input dtype, rounding each
    step; Inductor's decomposition computes ``grad_out * (y * (1 - y))`` in fp32
    and rounds once, even with ``strict_pointwise``.
    """
    # TODO: upstream to Inductor's strict_pointwise mode.
    dtype = grad_out.dtype
    one_minus_y = (1 - y.float()).to(dtype)
    return ((grad_out.float() * one_minus_y.float()).to(dtype).float() * y.float()).to(
        dtype
    )


SIGMOID_BACKWARD = {aten.sigmoid_backward.default: sigmoid_backward_as_eager}

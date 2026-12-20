# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.moe_permute_and_pad``.

See README.md for the kernels (shared with ``moe_unpermute_and_unpad``),
their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.moe_permute_and_pad import kernels
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], ep_size: int, pad_multiple: int, num_rows: int
) -> list[torch.Tensor]:
    """The padded rows, the permuted indices (also the backward's) and the
    group sizes."""
    return list(kernels.permute(*primals, ep_size, pad_multiple))


def _forward_fake(
    primals: list[torch.Tensor], ep_size: int, pad_multiple: int, num_rows: int
) -> list[torch.Tensor]:
    routed_input_RD, counts_E = primals
    e = counts_E.shape[0] // ep_size
    p = kernels.padded_rows(routed_input_RD.shape[0], e, pad_multiple)
    return [
        routed_input_RD.new_empty(p, routed_input_RD.shape[1]),
        counts_E.new_empty(p, dtype=torch.int32),
        counts_E.new_empty(e, dtype=torch.int32),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    ep_size: int,
    pad_multiple: int,
    num_rows: int,
) -> list[torch.Tensor]:
    """The input's gradient, ``0.0 + grad_output[p]`` for each input row."""
    (perm_P,) = results
    return [kernels.scatter(tangents[0], perm_P, num_rows, add_zero=True)]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    ep_size: int,
    pad_multiple: int,
    num_rows: int,
) -> list[torch.Tensor]:
    grad_PD = tangents[0]
    return [grad_PD.new_empty(num_rows, grad_PD.shape[1])]


_OP = TritonOp(
    "moe_permute_and_pad",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=3,
    grads=(0, None),
    tangents=(0,),  # the indices and group sizes take no gradient
    # The permuted indices only: the backward takes the input's row count
    # as num_rows rather than keeping routed_input_RD alive for it.
    saved_primals=(),
    saved_results=(1,),
)


def moe_permute_and_pad(
    routed_input_RD: torch.Tensor,
    num_global_tokens_per_local_expert_E: torch.Tensor,
    *,
    ep_size: int,
    pad_multiple: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(padded_PD, permuted_indices_P, group_sizes_e)``; raises
    ``ValueError`` for inputs the kernels don't take (``covers_permute``)."""
    counts_E = num_global_tokens_per_local_expert_E
    if not kernels.covers_permute(routed_input_RD, counts_E, ep_size, pad_multiple):
        raise ValueError(
            "triton moe_permute_and_pad takes CUDA bf16, fp16 or fp32 rows "
            "[R, D] with contiguous rows, contiguous int32 or int64 counts "
            f"[EP * e] (at most {kernels.MAX_SEGMENTS}) on the same device, "
            f"ep_size >= 1 dividing them and pad_multiple >= 1; got rows "
            f"{routed_input_RD.dtype} {tuple(routed_input_RD.shape)} stride "
            f"{routed_input_RD.stride()} on {routed_input_RD.device}, counts "
            f"{counts_E.dtype} {tuple(counts_E.shape)} on {counts_E.device}, "
            f"ep_size={ep_size}, pad_multiple={pad_multiple}"
        )
    padded_PD, perm_P, sizes_e = _OP(
        routed_input_RD,
        counts_E,
        ep_size=ep_size,
        pad_multiple=pad_multiple,
        num_rows=routed_input_RD.shape[0],
    )
    return padded_PD, perm_P, sizes_e

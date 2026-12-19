# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.deepseek_v3_group_limited_topk``.

See README.md for the kernel, its numerics and the target it holds on.
"""

import torch

from torchtitan_kernels.kernels.triton.deepseek_v3_group_limited_topk import kernels
from torchtitan_kernels.kernels.triton.runtime import TritonOp


# primals: the scores, then the bias if there is one.
def _forward(
    primals: list[torch.Tensor],
    num_expert_groups: int,
    num_limited_groups: int,
    top_k: int,
) -> list[torch.Tensor]:
    return [
        kernels.group_limited_topk(
            primals[0],
            primals[1] if len(primals) > 1 else None,
            num_expert_groups,
            num_limited_groups,
            top_k,
        )
    ]


def _forward_fake(
    primals: list[torch.Tensor],
    num_expert_groups: int,
    num_limited_groups: int,
    top_k: int,
) -> list[torch.Tensor]:
    return [primals[0].new_empty(primals[0].shape[0], top_k, dtype=torch.int64)]


# No gradient: the ids carry none, and the caller detaches the inputs, so the
# backward never runs.
def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    num_expert_groups: int,
    num_limited_groups: int,
    top_k: int,
) -> list[torch.Tensor]:
    return []


_OP = TritonOp(
    "deepseek_v3_group_limited_topk",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward,
    num_outputs=1,
    grads=(None, None),
)


def deepseek_v3_group_limited_topk(
    scores_TE: torch.Tensor,
    expert_bias_E: torch.Tensor | None,
    *,
    num_expert_groups: int,
    num_limited_groups: int,
    top_k: int,
) -> torch.Tensor:
    """The expert ids ``[T, K]`` int64.

    Raises:
        ValueError: Inputs ``kernels.covers`` doesn't take.
    """
    if not kernels.covers(
        scores_TE, expert_bias_E, num_expert_groups, num_limited_groups, top_k
    ):
        raise ValueError(
            "triton deepseek_v3_group_limited_topk takes contiguous CUDA float32 "
            f"scores [T, E <= {kernels.MAX_EXPERTS}], a contiguous float32 bias "
            "[E] or None, groups of 2 to "
            f"{kernels.MAX_GROUP_SIZE} experts, 1 <= L <= min(G, "
            f"{kernels.MAX_LIMITED_GROUPS}) and "
            f"1 <= K <= min({kernels.MAX_TOP_K}, L * E / G); got scores "
            f"{scores_TE.dtype} {tuple(scores_TE.shape)} stride "
            f"{scores_TE.stride()}, bias "
            f"{None if expert_bias_E is None else (expert_bias_E.dtype, tuple(expert_bias_E.shape))}, "
            f"G={num_expert_groups}, L={num_limited_groups}, K={top_k}"
        )
    primals = [scores_TE.detach()]
    if expert_bias_E is not None:
        primals.append(expert_bias_E.detach())
    (ids_TK,) = _OP(
        *primals,
        num_expert_groups=num_expert_groups,
        num_limited_groups=num_limited_groups,
        top_k=top_k,
    )
    return ids_TK

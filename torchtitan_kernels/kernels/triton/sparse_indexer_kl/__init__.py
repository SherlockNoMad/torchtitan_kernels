# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.sparse_indexer_kl``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.runtime import TritonOp
from torchtitan_kernels.kernels.triton.sparse_indexer_kl import kernels
from torchtitan_kernels.kernels.triton.sparse_indexer_kl.kernels import covers


def _forward(primals: list[torch.Tensor], mass_weighted: bool) -> list[torch.Tensor]:
    """``loss``, then ``max_T`` and ``log_sum_T`` (fp32) for the backward."""
    return list(kernels.forward(*primals, mass_weighted=mass_weighted))


def _forward_fake(
    primals: list[torch.Tensor], mass_weighted: bool
) -> list[torch.Tensor]:
    logits_TK = primals[2]
    num_tokens = logits_TK.shape[0]
    return [
        logits_TK.new_empty(()),
        logits_TK.new_empty(num_tokens),
        logits_TK.new_empty(num_tokens),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    mass_weighted: bool,
) -> list[torch.Tensor]:
    """``logits_TK``'s gradient. ``primals``: the KL's weight (``p_TK`` if
    ``mass_weighted``, else ``t_TK``), ``logits_TK`` and ``slot_valid_TK``."""
    w_TK, logits_TK, slot_valid_TK = primals
    max_T, log_sum_T = results
    return [
        kernels.backward(tangents[0], w_TK, logits_TK, slot_valid_TK, max_T, log_sum_T)
    ]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    mass_weighted: bool,
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[1])]


# One op per mass_weighted: the backward reads the KL's weight, p_TK or t_TK,
# and not the other.
_OPS = {
    mass_weighted: TritonOp(
        "sparse_indexer_kl" + ("_mass_weighted" if mass_weighted else ""),
        forward=_forward,
        forward_fake=_forward_fake,
        backward=_backward,
        backward_fake=_backward_fake,
        num_outputs=1,
        grads=(None, None, 0, None),
        saved_primals=(0 if mass_weighted else 1, 2, 3),
        saved_results=(1, 2),  # not the loss
    )
    for mass_weighted in (False, True)
}


def sparse_indexer_kl(
    p_TK: torch.Tensor,
    t_TK: torch.Tensor,
    logits_TK: torch.Tensor,
    slot_valid_TK: torch.Tensor,
    *,
    mass_weighted: bool,
) -> torch.Tensor:
    """The summed KL; raises ``ValueError`` for inputs the kernels don't
    take (``covers``)."""
    if not covers(p_TK, t_TK, logits_TK, slot_valid_TK):
        raise ValueError(
            "triton sparse_indexer_kl takes contiguous fp32 [T, K] inputs with "
            f"T >= 1 and K in {kernels.NUM_SLOTS}, and no gradient for p and t"
        )
    (loss,) = _OPS[mass_weighted](
        p_TK, t_TK, logits_TK, slot_valid_TK, mass_weighted=mass_weighted
    )
    return loss

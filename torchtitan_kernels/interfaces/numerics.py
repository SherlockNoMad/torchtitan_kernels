# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The numerics each backend of an op declares. Every backend declares all three."""

from dataclasses import dataclass, fields

import torch

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode


@dataclass(frozen=True, kw_only=True)
class Numerics:
    """What a backend guarantees about an op's outputs and gradients.

    Each claim is checked by the op's tests, for the backend's supported inputs
    and target. The native backend's claims describe plain eager PyTorch;
    interfaces don't ``check`` it, since it is torchtitan's own eager code,
    which torchtitan runs in every mode.

    A backend with several kernels (an ``inductor_triton`` backend's
    specializations) declares what every kernel guarantees. A kernel can
    guarantee more (its recipe's ``SPECIALIZATION_NUMERICS``, read by
    ``FrozenRegion.numerics``), for every input it can run.
    """

    is_deterministic: bool
    """The same inputs give the same bits, run to run and rank to rank."""

    is_bitwise: bool
    """Outputs and gradients are bitwise identical to the op's native backend,
    its eager PyTorch reference (which reproduces the torchtitan function the
    op overrides)."""

    is_batch_invariant: bool
    """A sequence's outputs, and the gradients of its token inputs, don't depend
    on the other sequences packed in the batch, or on how many there are. For
    an op that doesn't mix tokens, every token is its own sequence. Gradients
    of parameters (weights, per-head scales) sum over every token, so the
    claim doesn't cover them. A backend's claim holds as a batch grows from
    one kernel into another (an int64-indexed copy); a kernel's, for the
    batches that kernel runs."""

    # TODO: a kernel's batch-invariance claim covers only batches it runs;
    # declare per kernel which others a batch can grow into bitwise, too.

    def includes(self, other: "Numerics") -> bool:
        """Whether this makes every claim ``other`` makes."""
        return all(
            getattr(self, f.name) or not getattr(other, f.name) for f in fields(self)
        )

    def check(self) -> None:
        """Raise if torchtitan runs in a mode this backend doesn't support."""
        if is_in_batch_invariant_mode() and not self.is_batch_invariant:
            raise ValueError(
                "Backend is not batch invariant; batch-invariant mode is on."
            )
        if torch.are_deterministic_algorithms_enabled() and not self.is_deterministic:
            raise ValueError("Backend is not deterministic; deterministic mode is on.")

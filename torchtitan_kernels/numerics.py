# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The numerics a kernel declares. Every kernel, on every backend, declares all three."""

from dataclasses import dataclass

import torch

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode


@dataclass(frozen=True, kw_only=True)
class Numerics:
    """What a kernel guarantees about its outputs and gradients.

    Each claim is checked by the kernel's tests at its specializations, on the
    target in its ``manifest.json``.
    """

    is_deterministic: bool
    """The same inputs give the same bits, run to run and rank to rank."""

    is_bitwise: bool
    """Outputs and gradients are bitwise identical to the eager reference: the
    overridden torchtitan function run without ``torch.compile``."""

    is_batch_invariant: bool
    """A token's outputs and gradients don't depend on the other tokens in the
    batch, or on how many there are."""

    def check(self) -> None:
        """Raise if torchtitan runs in a mode this kernel doesn't support."""
        if is_in_batch_invariant_mode() and not self.is_batch_invariant:
            raise ValueError(
                "Kernel is not batch invariant; batch-invariant mode is on."
            )
        if torch.are_deterministic_algorithms_enabled() and not self.is_deterministic:
            raise ValueError("Kernel is not deterministic; deterministic mode is on.")

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.5's attention output gate, for the ``qwen3_5_attn_output_gate`` kernel override.

Activate it with
``--override qwen3_5_attn_output_gate:torchtitan_kernels.gpu.inductor.qwen3_5_attn_output_gate.attn_output_gate``.
See README.md for the specializations, target, and numerics.
"""

import torch

from torchtitan_kernels.gpu.inductor.runtime import FrozenRegion
from torchtitan_kernels.numerics import Numerics

REGION = FrozenRegion("qwen3_5_attn_output_gate", __name__)
NUMERICS = Numerics(is_deterministic=True, is_bitwise=True, is_batch_invariant=True)


def attn_output_gate(out_THV: torch.Tensor, gate_THV: torch.Tensor) -> torch.Tensor:
    """Kernel for ``Qwen35Attention._apply_output_gate``.

    Args:
        out_THV: The inner attention output, ``[T, H, V]``.
        gate_THV: The output gate, ``[T, H, V]``.

    Returns:
        ``(out_THV * sigmoid(gate_THV))`` flattened to ``[T, H * V]``, for any
        token count, with the numerics ``NUMERICS`` declares.
    """
    NUMERICS.check()
    (out_TD,) = REGION(out_THV, gate_THV)
    return out_TD

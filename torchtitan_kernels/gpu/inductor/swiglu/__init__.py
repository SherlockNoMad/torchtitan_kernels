# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SwiGLU for torchtitan's ``fused_binary_activation`` kernel override.

Activate it with
``--override fused_binary_activation:torchtitan_kernels.gpu.inductor.swiglu.swiglu``.
See README.md for the specializations, target, and numerics contract.
"""

import torch

from torchtitan.models.common.activation import BinaryActivationFn, SwiGLU

from torchtitan_kernels.gpu.inductor.runtime import FrozenRegion
from torchtitan_kernels.numerics import Numerics

REGION = FrozenRegion("swiglu", __name__)
NUMERICS = Numerics(is_deterministic=True, is_bitwise=True, is_batch_invariant=True)


def swiglu(
    self: BinaryActivationFn,
    gate_up: torch.Tensor,
    *,
    offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Kernel for ``BinaryActivationFn.__call__``: ``silu(gate) * up``.

    Args:
        self: The activation; must be ``SwiGLU``.
        gate_up: ``[T, 2, F]``; ``[:, 0]`` is gate, ``[:, 1]`` is up.
        offsets: Ignored, like the compiled region: every row is computed.

    Returns:
        ``[T, F]``, with the numerics ``NUMERICS`` declares at the
        specializations in manifest.json.
    """
    del offsets
    NUMERICS.check()
    if type(self) is not SwiGLU:
        raise ValueError(
            f"torchtitan_kernels.gpu.inductor.swiglu implements SwiGLU, not {type(self).__name__}."
        )
    (out,) = REGION(gate_up)
    return out

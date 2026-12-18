# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Spark attention output: per-head RMSNorm, flatten heads, sigmoid gate.

Copies torchtitan's ``muse_spark_attention_output`` local_compile region
(``torchtitan.models.muse_spark.model.MuseSparkAttention._flatten_attention_output``)::

    out_TNH = rms_norm(output_TNH.contiguous(), eps)
    out_TO = out_TNH.reshape(T, N * H) * sigmoid(output_gate_TO)

The output norm is a weightless RMSNorm over each head (every Muse Spark
flavor's ``output_norm``). ``output_gate_TO`` may be ``None``: the flattened
output is returned ungated.

Dims: T tokens (dynamic), N heads, H head dim, O = N * H. ``MODEL_DIMS`` lists
the fixed dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/muse_spark_attention_output``).
    - TRITON: hand-written Triton kernels
      (``kernels/triton/muse_spark_attention_output``) that norm in the order
      of native's RMSNorm, torch's fused CuTe-DSL kernel (``torch._native``),
      and round the gate as native's elementwise kernels do. Bitwise with
      native on GB300 (sm_103) with torch 2.17.0.dev20261215+cu132,
      nvidia-cutlass-dsl 4.8.1 and Triton 3.9.0; other builds or GPUs can
      change native's order. Nothing checks the target at run time. Inputs
      the kernels don't take run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.muse_spark_attention_output import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.muse_spark_attention_output import (
    covers as _triton_covers,
    muse_spark_attention_output as _triton_muse_spark_attention_output,
)

# Fixed dims per model flavor, including observed tensor-parallel cases.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Muse Spark 816B-A42B": {"N": 128, "H": 64},
    "Muse Spark 816B-A42B (TP4)": {"N": 32, "H": 64},
    "Muse Spark 816B-A42B (TP8)": {"N": 16, "H": 64},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    # The norm's mean square adds in Inductor's order; each head alone.
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=False, is_batch_invariant=True
    ),
    # Bitwise on the target above; each head alone.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_muse_spark_attention_output(
    output_TNH: torch.Tensor,
    output_gate_TO: torch.Tensor | None,
    *,
    norm_eps: float,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    output_TNH = output_TNH.contiguous()
    output_TNH = torch.nn.functional.rms_norm(
        output_TNH, (output_TNH.shape[-1],), None, norm_eps
    )
    output_TO = output_TNH.reshape(output_TNH.shape[0], -1)
    if output_gate_TO is not None:
        output_TO = output_TO * torch.sigmoid(output_gate_TO)
    return output_TO


def muse_spark_attention_output(
    output_TNH: torch.Tensor,
    output_gate_TO: torch.Tensor | None,
    *,
    norm_eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Norm each head of the attention output, flatten the heads, and gate.

    Args:
        output_TNH: The inner attention output, ``[T, N, H]``.
        output_gate_TO: The output gate logits, ``[T, N * H]``, or ``None``
            for no gate.
        norm_eps: The output RMSNorm's epsilon.
        backend: ``"native"``, ``"inductor_triton"`` (``norm_eps=1e-5``
            only) or ``"triton"``.

    Returns:
        ``rms_norm(output_TNH).reshape(T, N * H) * sigmoid(output_gate_TO)``,
        ``[T, N * H]``, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_muse_spark_attention_output(
            output_TNH, output_gate_TO, norm_eps=norm_eps
        )
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        if not _triton_covers(output_TNH, output_gate_TO):
            # Inputs the kernels don't take: native, which is bitwise with
            # itself.
            return native_muse_spark_attention_output(
                output_TNH, output_gate_TO, norm_eps=norm_eps
            )
        return _triton_muse_spark_attention_output(
            output_TNH, output_gate_TO, norm_eps=norm_eps
        )
    (output_TO,) = _INDUCTOR_TRITON_REGION(
        output_TNH, output_gate_TO, norm_eps=norm_eps
    )
    return output_TO

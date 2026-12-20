# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""gpt-oss's per-expert bias, expanded to the routed rows.

Row ``r`` of the ``[R, O]`` result is ``bias_EO[e]`` for the expert ``e``
that owns it, ``offsets_E[e - 1] <= r < offsets_E[e]``; the tail rows
``r >= offsets_E[E - 1]`` are zero. The backward gives ``bias_EO`` only:
row ``e`` of its gradient is the sum of the gradient's rows that expert ``e``
owns.

Implements torchtitan's ``gpt_oss_expand_grouped_bias`` kernel override
(``GptOssGroupedLinear._expand_grouped_bias``, SherlockNoMad/torchtitan#23),
which the routed experts' ``w13`` and ``w2`` call in every MoE layer::

    --override gpt_oss_expand_grouped_bias:torchtitan_kernels.interfaces.gpt_oss_expand_grouped_bias.gpt_oss_expand_grouped_bias

Dims: R routed rows (dynamic; T tokens times K experts per token on average,
per rank under EP), E local experts, O bias features (``w13`` stacks the gate
and up projections). ``MODEL_DIMS`` lists the fixed dims of each model that
runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Its backward is ``repeat_interleave``'s, an ``index_add`` in
      ``bias_EO``'s dtype. Under deterministic algorithms that adds each
      expert's rows one at a time in row order, rounding after each add;
      otherwise it adds with atomics in no fixed order, so native is not
      deterministic.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/gpt_oss_expand_grouped_bias``). The backward adds
      each expert's rows in row order, rounding after each add, as native
      does under deterministic algorithms: deterministic in every mode, and
      bitwise with native under deterministic algorithms (without them,
      native's atomics have no fixed order, and row order is one of the
      orders they can take). Checked on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0. Inputs the kernels don't
      take (see ``kernels.covers``) raise ``ValueError``. Default.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.gpt_oss_expand_grouped_bias import (
    gpt_oss_expand_grouped_bias as _triton_gpt_oss_expand_grouped_bias,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#23,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor and projection: E local experts, O bias
# features, K experts per token. TP doesn't shard the experts; EP shards E
# (the 20b RL recipe runs EP2; 120b is listed at EP8, one node).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "gpt-oss 20b w13": {"E": 32, "O": 5760, "K": 4},
    "gpt-oss 20b w2": {"E": 32, "O": 2880, "K": 4},
    "gpt-oss 20b w13 (EP2)": {"E": 16, "O": 5760, "K": 4},
    "gpt-oss 20b w2 (EP2)": {"E": 16, "O": 2880, "K": 4},
    "gpt-oss 120b w13": {"E": 128, "O": 5760, "K": 4},
    "gpt-oss 120b w2": {"E": 128, "O": 2880, "K": 4},
    "gpt-oss 120b w13 (EP8)": {"E": 16, "O": 5760, "K": 4},
    "gpt-oss 120b w2 (EP8)": {"E": 16, "O": 2880, "K": 4},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

_NUMERICS: dict[str, Numerics] = {
    # The backward's atomics add in no fixed order, except under deterministic
    # algorithms. Rows are the tokens: each output row is a copy.
    Backend.NATIVE.value: Numerics(
        is_deterministic=False, is_bitwise=True, is_batch_invariant=True
    ),
    # Bitwise with native under deterministic algorithms, on the target above.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record,
# verification/records/gpt_oss_expand_grouped_bias.json.
_SAFETY: dict[str, Safety] = {
    Backend.TRITON.value: Safety(
        memory_safe=True,
        race_free=True,
        terminates=True,
        initialized=True,
        schedule_deterministic=True,
    ),
}


def get_safety(backend: str) -> Safety | None:
    """What ``backend``'s kernels guarantee about how they execute, as ptxv
    checked them; None for native, which is PyTorch's own code."""
    return _SAFETY.get(backend)


def native_gpt_oss_expand_grouped_bias(
    bias_EO: torch.Tensor,
    offsets_E: torch.Tensor,
    output_rows: int,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's function."""
    counts_E = torch.diff(torch.cat((offsets_E.new_zeros(1), offsets_E)))
    tail_count = (output_rows - offsets_E[-1]).unsqueeze(0).to(counts_E.dtype)
    padded_bias = torch.cat((bias_EO, bias_EO.new_zeros(1, bias_EO.shape[-1])))
    return padded_bias.repeat_interleave(
        torch.cat((counts_E, tail_count)).long(),
        dim=0,
        output_size=output_rows,
    )


def gpt_oss_expand_grouped_bias(
    bias_EO: torch.Tensor,
    offsets_E: torch.Tensor,
    output_rows: int,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Expand each expert's bias over the rows it owns; tail rows are zero.

    Args:
        bias_EO: The local experts' biases, ``[E, O]``: bf16 under FSDP mixed
            precision, else fp32.
        offsets_E: Each expert's exclusive cumulative row end, ``[E]`` int32,
            non-decreasing (an expert may own no rows).
        output_rows: R, the number of routed rows, ``>= offsets_E[E - 1]``.
        backend: ``"triton"`` or ``"native"``.

    Returns:
        ``[R, O]`` in ``bias_EO``'s dtype, forward and backward (the gradient
        of ``bias_EO``), with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_gpt_oss_expand_grouped_bias(bias_EO, offsets_E, output_rows)
    _NUMERICS[backend].check()
    return _triton_gpt_oss_expand_grouped_bias(bias_EO, offsets_E, output_rows)

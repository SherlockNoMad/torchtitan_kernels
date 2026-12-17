# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.muse_spark_attention_output import (
    Backend,
    get_numerics,
    MODEL_DIMS,
)


def _gate_per_head(
    output_TNH: torch.Tensor,
    output_gate_TO: torch.Tensor | None,
    *,
    norm_eps: float,
) -> torch.Tensor:
    """``native_muse_spark_attention_output`` with the gate applied per head,
    before the heads are flattened: the same elementwise ops, so eager gives
    the same bits. Compiled with T and N symbolic, gating the flattened
    ``[T, N * H]`` view indexes each element through a modulo by the element
    count and loads the input twice; gating ``[T, N, H]`` keeps every op in
    the norm's index space."""
    output_TNH = output_TNH.contiguous()
    output_TNH = torch.nn.functional.rms_norm(
        output_TNH, (output_TNH.shape[-1],), None, norm_eps
    )
    if output_gate_TO is not None:
        output_TNH = output_TNH * torch.sigmoid(
            output_gate_TO.reshape(output_TNH.shape)
        )
    return output_TNH.reshape(output_TNH.shape[0], -1)


REFERENCE = _gate_per_head
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; the
# norm's mean square over the head dim adds in Inductor's order. No 2D tiling:
# a 2D-tiled pointwise kernel doesn't fuse into a reduction, and the backward's
# gate gradient (a [T, N * H] pointwise) would read the inputs a second time
# instead of joining the norm's backward.
INDUCTOR_CONFIG = {"strict_pointwise": True}

# MuseSparkAttention's output norm eps, in every flavor.
SCALARS = {"norm_eps": 1e-5}

# Every flavor's head dim, compiled static: each head's norm stays in
# registers and its index math is constant.
STATIC_DIMS = [(0, 2)]

# Input layouts MuseSparkAttention passes (see make_primals).
LAYOUTS = ("token_major", "head_major")


def _case(num_tokens: int, num_heads: int, layout: str, gated: bool = True) -> dict:
    return dict(
        num_tokens=num_tokens,
        num_heads=num_heads,
        head_dim=64,
        layout=layout,
        gated=gated,
        scalars=SCALARS,
    )


# One specialization per layout, the token count and head count symbolic, and
# an int64-indexed copy of each, compiled where every tensor ([T, N * 64])
# reaches 2^31 elements. The ungated call is the reference's other branch
# (no flavor runs it); its specialization keeps the tests' ungated case.
# Sizes are the hints Inductor picks launch configs for.
SPECIALIZATIONS = {
    **{f"bf16_{layout}": _case(4096, 32, layout) for layout in LAYOUTS},
    **{
        f"bf16_{layout}_int64_indexing": _case(2**18, 128, layout)
        for layout in LAYOUTS
    },
    "bf16_token_major_ungated": _case(4096, 32, "token_major", gated=False),
}

# Every model's head count, in each layout, at 4k to 256k tokens, up to 2^31
# elements.
TUNE_CASES = [
    _case(t, n, layout)
    for n in sorted({dims["N"] for dims in MODEL_DIMS.values()})
    for layout in LAYOUTS
    for t in (2**i for i in range(12, 19))
    if t * n * 64 <= 2**31
]

VERIFY_CASES = [
    _case(t, n, layout, gated)
    for t, n in [(2, 2), (7, 3), (129, 16), (1000, 32), (4096, 128)]
    for layout in LAYOUTS
    for gated in (True, False)
    if gated or layout == "token_major"
]


def make_primals(
    *, num_tokens: int, num_heads: int, head_dim: int, layout: str, gated: bool
) -> list[torch.Tensor | None]:
    """``output_TNH`` in one of ``LAYOUTS``, and ``output_gate_TO`` (or None).

    - ``token_major``: ``output_TNH`` contiguous ``[T, N, H]``.
    - ``head_major``: ``output_TNH`` a ``[N, T, H]`` attention output
      transposed.

    ``output_gate_TO`` is a contiguous ``[T, N * H]`` if ``gated``.
    """
    kw = dict(device="cuda", dtype=torch.bfloat16)
    if layout == "token_major":
        output_TNH = torch.randn(num_tokens, num_heads, head_dim, **kw)
    else:
        output_TNH = torch.randn(num_heads, num_tokens, head_dim, **kw)
        output_TNH = output_TNH.transpose(0, 1)
    output_gate_TO = None
    if gated:
        output_gate_TO = torch.randn(num_tokens, num_heads * head_dim, **kw)
        output_gate_TO.requires_grad_(True)
    # detach: the transposed view becomes a leaf.
    return [output_TNH.detach().requires_grad_(True), output_gate_TO]

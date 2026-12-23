# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.complex_rope``.

See README.md for the kernel, its numerics and the target it holds on.
"""

import torch

from torchtitan_kernels.kernels.triton.complex_rope import kernels
from torchtitan_kernels.kernels.triton.runtime import TritonOp

# Up to this many pairs over the query and key, a call's backward is latency
# bound: there, the forward saves each token's cache row and the backward
# reads it, rather than gathering it by position (a dependent load). From
# about twice as many, gathering from the cache (in L2) is faster than
# reading the rows. On GB300, DeepSeek-V4's compressor (one head of 32
# pairs) at 4k tokens: backward median 6.7 us with the rows, 7.0 to 7.9 us
# gathering; at 32k tokens: 10.4 us with the rows, 8.7 us gathering.
_SAVE_ROWS_PAIRS = 2**18


def _rotate(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions_T: torch.Tensor,
    cache_PF: torch.Tensor,
    inverse: bool,
    save_rows: bool,
) -> list[torch.Tensor]:
    # The rotated query (and key), then the rows (empty if not saved).
    results = kernels.rotate(
        query_TNR,
        key_TKR,
        positions_T,
        cache_PF,
        conjugate=inverse,
        save_rows=save_rows,
    )
    if not save_rows:
        results.append(cache_PF.new_empty(0, cache_PF.shape[1]))
    return results


def _rotate_fake(
    tensors: list[torch.Tensor], cache_PF: torch.Tensor, save_rows: bool
) -> list[torch.Tensor]:
    num_rows = tensors[0].shape[0] if save_rows else 0
    return [
        torch.empty_like(x, memory_format=torch.contiguous_format) for x in tensors
    ] + [cache_PF.new_empty(num_rows, cache_PF.shape[1])]


def _forward(
    primals: list[torch.Tensor], inverse: bool, save_rows: bool
) -> list[torch.Tensor]:
    query_TNR, key_TKR, positions_T, cache_PF = primals
    return _rotate(query_TNR, key_TKR, positions_T, cache_PF, inverse, save_rows)


def _forward_fake(
    primals: list[torch.Tensor], inverse: bool, save_rows: bool
) -> list[torch.Tensor]:
    return _rotate_fake(primals[:2], primals[3], save_rows)


def _query_forward(
    primals: list[torch.Tensor], inverse: bool, save_rows: bool
) -> list[torch.Tensor]:
    query_TNR, positions_T, cache_PF = primals
    return _rotate(query_TNR, None, positions_T, cache_PF, inverse, save_rows)


def _query_forward_fake(
    primals: list[torch.Tensor], inverse: bool, save_rows: bool
) -> list[torch.Tensor]:
    return _rotate_fake(primals[:1], primals[2], save_rows)


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    inverse: bool,
    save_rows: bool,
) -> list[torch.Tensor]:
    """The query's (and key's) gradients: the output gradients rotated by
    the conjugate of the forward's rotation. ``primals`` is ``[positions_T,
    cache_PF]`` and ``results`` the saved rows (the op saves only them)."""
    positions_T, cache_PF = primals
    (rows_TF,) = results
    if save_rows:
        positions_T, cache_PF = None, rows_TF
    grad_query, grad_key = (*tangents, None)[:2]
    return kernels.rotate(
        grad_query, grad_key, positions_T, cache_PF, conjugate=not inverse
    )


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    inverse: bool,
    save_rows: bool,
) -> list[torch.Tensor]:
    return [
        torch.empty_like(g, memory_format=torch.contiguous_format) for g in tangents
    ]


# The backward reads the positions and the cache, or the tokens' cache rows
# the forward saved (native's complex multiply backward reads those).
_OP = TritonOp(
    "complex_rope",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    grads=(0, 1, None, None),  # positions and the cache take no gradient
    saved_primals=(2, 3),
    saved_results=(2,),
)
# The query alone (no key): the same kernel, one tensor.
_QUERY_OP = TritonOp(
    "complex_rope_query",
    forward=_query_forward,
    forward_fake=_query_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, None, None),
    saved_primals=(1, 2),
    saved_results=(1,),
)


def _describe(x: torch.Tensor | None) -> str:
    if x is None:
        return "None"
    return (
        f"{x.dtype} {tuple(x.shape)} stride {x.stride()} on {x.device} "
        f"(requires grad: {x.requires_grad})"
    )


def complex_rope(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor,
    *,
    inverse: bool = False,
) -> tuple[torch.Tensor, ...]:
    """The query (and key) rotated by each token's cache row, as a tuple;
    raises ``ValueError`` for inputs the kernel doesn't take
    (``kernels.covers``)."""
    if not kernels.covers(query_TNR, key_TKR, positions_T, cache_PF):
        raise ValueError(
            "complex_rope (triton) takes CUDA tensors on one device: a bf16 "
            "query [T, N, R] and key [T, K, R] (or None) with R even, "
            "contiguous int64 positions_T [T], and a contiguous complex64 "
            "cache_PF [P, R / 2] that takes no gradient; got query "
            f"{_describe(query_TNR)}, key {_describe(key_TKR)}, positions_T "
            f"{_describe(positions_T)}, cache_PF {_describe(cache_PF)}."
        )
    tensors = [query_TNR] if key_TKR is None else [query_TNR, key_TKR]
    # A small call's backward reads the rows the forward saves: gathering
    # them by position would add a dependent load to a latency-bound kernel.
    # (The query's programs write them.)
    save_rows = (
        torch.is_grad_enabled()
        and any(t.requires_grad for t in tensors)
        and 0 < query_TNR.numel()
        and sum(t.numel() for t in tensors) // 2 <= _SAVE_ROWS_PAIRS
    )
    if key_TKR is None:
        return _QUERY_OP(
            query_TNR, positions_T, cache_PF, inverse=inverse, save_rows=save_rows
        )
    return _OP(
        query_TNR, key_TKR, positions_T, cache_PF, inverse=inverse, save_rows=save_rows
    )

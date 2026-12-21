# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.mla_kv import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    model_layout,
    native_mla_kv_by_nope_dim,
)

REFERENCE = native_mla_kv_by_nope_dim
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# avoid_32bit_indexing_guards indexes with int64 wherever a size can't be
# proven to fit in int32, so each specialization runs every size (AGENTS.md,
# index width).
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "avoid_32bit_indexing_guards": True,
}

# The values each thread of ATen's CUDA sum adds serially for the expand
# backward's sum over heads (Reduce.cuh, thread_reduce_impl's vt0).
_ATEN_ACCUMULATORS = 4


def _sum_heads_in_aten_order(
    x: torch.Tensor, dim: list[int], keepdim: bool = False, *, dtype=None
):
    """``aten.sum`` over the heads of a bf16 ``[T, H, R]`` tensor (the
    backward of k_shared_TR's expand over the heads) as explicit fp32 adds in
    the order ATen's CUDA reduction adds them, then one cast to bf16, so the
    gradient is bitwise with eager's. Inductor's own reduction adds in another
    order: about 1 in 3e7 to 1e8 elements of k_shared_TR's gradient differed.

    ATen (Reduce.cuh: setReduceConfig, thread_reduce_impl, block_y_reduce)
    reduces this non-fastest dim with block.x over outputs, 4 outputs per
    thread. With T >= 2 and R = 64, block.y is 4 threads, and it splits the
    heads across them when H >= 64 (16 values per thread or more): thread y
    takes heads y, y + 4, ..., else one thread takes all of them. Each thread
    adds its heads into 4 accumulators in turn (each starting at 0), combines
    them ((a0 + a1) + a2) + a3, and block.y's threads are folded by halving
    offsets ((v0 + v2) + (v1 + v3)). H must be static.
    """
    if x.dtype != torch.bfloat16 or x.dim() != 3 or list(dim) != [1] or dtype:
        return NotImplemented
    num_heads = x.shape[1]
    if not isinstance(num_heads, int):
        raise ValueError("the sum over heads needs a static head count")
    num_threads = 4 if num_heads >= 64 else 1
    zero_TR = torch.zeros_like(x[:, 0], dtype=torch.float32)
    sums_TR = []
    for thread in range(num_threads):
        acc_TR = [zero_TR] * _ATEN_ACCUMULATORS
        for k, head in enumerate(range(thread, num_heads, num_threads)):
            i = k % _ATEN_ACCUMULATORS
            acc_TR[i] = acc_TR[i] + x[:, head].float()
        total_TR = acc_TR[0]
        for i in range(1, _ATEN_ACCUMULATORS):
            total_TR = total_TR + acc_TR[i]
        sums_TR.append(total_TR)
    offset = num_threads // 2
    while offset:
        for thread in range(offset):
            sums_TR[thread] = sums_TR[thread] + sums_TR[thread + offset]
        offset //= 2
    out_TR = sums_TR[0].to(torch.bfloat16)
    return out_TR.unsqueeze(1) if keepdim else out_TR


DECOMPOSITIONS = {torch.ops.aten.sum.dim_IntList: _sum_heads_in_aten_order}

_KV_LORA_RANK = 512
# N, R, V: the same in every model.
_N, _R, _V = 128, 64, 128


def _case(num_tokens: int, num_heads: int, layout: str) -> dict:
    return dict(num_tokens=num_tokens, num_heads=num_heads, layout=layout)


# Each model's input layout and head count (interface's model_layout):
# k_shared_TR as mla_qk's rotated key (contiguous, DeepSeek-V3 and Kimi K2.7)
# or as the last R columns of wkv_a's [T, 512 + R] output (Kimi K3), or, under
# Ulysses CP (Kimi K3), kv_THP as the column slice of the packed q/kv
# all-to-all output with k_shared_TR contiguous.
_MODEL_LAYOUT_HEADS = sorted(
    {(model_layout(name), d["H"]) for name, d in MODEL_DIMS.items()}
)

# nope_head_dim compiles as a constant (128 in every model). H and R (64) are
# pinned, since the sum over heads unrolls in ATen's order (see
# _sum_heads_in_aten_order); T is symbolic. One specialization per model
# layout and head count; indexing is int64, so each covers 1M tokens and
# beyond.
SPECIALIZATIONS = {
    f"bf16_{layout}_h{h}": _case(4096, h, layout) for layout, h in _MODEL_LAYOUT_HEADS
}
SPECIALIZATION_STATIC_DIMS = {name: [(0, 1), (1, 1)] for name in SPECIALIZATIONS}

# Every model's heads in its layout at 4k to 256k tokens (to 1M under Ulysses
# CP, whose recipes run 16k to 1M-token sequences), up to 2^31 elements per
# tensor (kv_THP, 256 channels per head, is the largest).
TUNE_CASES = [
    _case(2**i, h, layout)
    for layout, h in _MODEL_LAYOUT_HEADS
    for i in range(12, 21 if layout == "ulysses_slice" else 19)
    if 2**i * h * (_N + _V) <= 2**31
]

# Token counts other than the hints, down to 2, for every model layout and
# head count.
VERIFY_CASES = [
    _case(t, h, layout) for layout, h in _MODEL_LAYOUT_HEADS for t in (2, 129, 1000)
]


def make_primals(*, num_tokens: int, num_heads: int, layout: str) -> list:
    """``kv_THP`` and ``k_shared_TR`` in ``layout``, and ``nope_head_dim``;
    both tensors take a gradient."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    if layout == "ulysses_slice":
        # The value part of the packed [T, H, K + P] q/kv tensor.
        kv_THP = torch.randn(num_tokens, num_heads, _N + _R + _N + _V, **kw)[
            ..., _N + _R :
        ]
    else:
        kv_THP = torch.randn(num_tokens, num_heads, _N + _V, **kw)
    if layout == "kv_lora_slice":
        k_shared_TR = torch.randn(num_tokens, _KV_LORA_RANK + _R, **kw)[
            :, _KV_LORA_RANK:
        ]
    else:
        k_shared_TR = torch.randn(num_tokens, _R, **kw)
    return [
        kv_THP.detach().requires_grad_(True),
        k_shared_TR.detach().requires_grad_(True),
        _N,
    ]

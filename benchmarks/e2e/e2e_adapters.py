# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Adapters for ops whose interface takes tensors where torchtitan's declared
function takes modules. Each calls the op on the backend it is given."""

import torch
from torchtitan_kernels.interfaces import deepseek_v4_compressor_pool as _pool


def _local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


def deepseek_v4_compressor_pool(
    kv,
    score,
    ape,
    positions,
    start_G,
    first_G,
    *,
    norm,
    rope,
    overlap,
    head_dim,
    rope_head_dim,
    dtype,
    backend,
):
    """torchtitan's ``_compress_pool(..., norm=RMSNorm, rope=ComplexRoPE, ...)``:
    the op takes the norm's weight and eps and the RoPE's complex table."""
    eps = norm.eps if norm.eps is not None else torch.finfo(kv.dtype).eps
    return _pool.deepseek_v4_compressor_pool(
        kv,
        score,
        ape,
        positions,
        start_G,
        first_G,
        _local(norm.weight),
        rope.cache,
        norm_eps=eps,
        overlap=overlap,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        dtype=dtype,
        backend=backend,
    )

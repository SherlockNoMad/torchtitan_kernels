# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RoPE caches and position ids as torchtitan builds them, for the RoPE ops' tests."""

import torch
from torch._subclasses.fake_tensor import is_fake

# The cache length: the run's max context length (seq_len).
MAX_CONTEXT_LENGTH = 4096
_THETA = 10000.0


def _angles(rotary_dim: int) -> torch.Tensor:
    """``ComplexRoPE`` / ``CosSinRoPE`` angles without frequency scaling, fp32."""
    inv_freq_F = 1.0 / (
        _THETA
        ** (torch.arange(0, rotary_dim, 2)[: rotary_dim // 2].float() / rotary_dim)
    )
    positions_P = torch.arange(MAX_CONTEXT_LENGTH, dtype=inv_freq_F.dtype)
    return torch.outer(positions_P, inv_freq_F).float()


def complex_cache(rotary_dim: int) -> torch.Tensor:
    """``ComplexRoPE``'s cache: complex64 ``[P, R / 2]``."""
    angles_PF = _angles(rotary_dim)
    return torch.polar(torch.ones_like(angles_PF), angles_PF).cuda()


def cos_sin_cache(rotary_dim: int) -> torch.Tensor:
    """``CosSinRoPE``'s (and ``MRoPE``'s) cache: fp32 ``[P, 2 * R]``, cos then sin."""
    angles_PF = _angles(rotary_dim)
    angles_PR = torch.cat([angles_PF, angles_PF], dim=-1)
    return torch.cat([angles_PR.cos(), angles_PR.sin()], dim=-1).cuda()


def packed_positions(num_tokens: int) -> torch.Tensor:
    """Position ids of a packed row, ``[T]`` int64: document chunks of random
    length, each starting at a random position of its document.

    Under FakeTensorMode (the contract's inputs for dispatch, which reads only
    sizes and strides) the ids are uninitialized: drawing the chunks reads
    data, which fake tensors don't have."""
    if is_fake(torch.empty(())):
        return torch.empty(num_tokens, dtype=torch.int64, device="cuda")
    parts, total = [], 0
    while total < num_tokens:
        length = min(int(torch.randint(1, 200, ())), num_tokens - total)
        start = int(torch.randint(0, MAX_CONTEXT_LENGTH - length + 1, ()))
        parts.append(torch.arange(start, start + length))
        total += length
    return torch.cat(parts).cuda()


def mrope_positions(num_tokens: int) -> torch.Tensor:
    """Qwen3.5 MRoPE positions of a multimodal row, ``[T, 3]`` int64.

    Text tokens repeat their position on all three axes; an image's tokens
    share one temporal position and walk its height and width grid. Text
    after the image continues past the grid's largest position.
    """
    num_text = num_tokens // 3
    width = 8
    num_image = min(num_tokens - num_text, width * 4)
    num_tail = num_tokens - num_text - num_image
    text_T = torch.arange(num_text)
    index_I = torch.arange(num_image)
    image_I3 = torch.stack(
        [
            torch.full((num_image,), num_text),
            num_text + index_I // width,
            num_text + index_I % width,
        ],
        dim=-1,
    )
    tail_start = int(image_I3.max()) + 1 if num_image else num_text
    tail_T = torch.arange(tail_start, tail_start + num_tail)
    return torch.cat(
        [text_T[:, None].expand(-1, 3), image_I3, tail_T[:, None].expand(-1, 3)]
    ).cuda()

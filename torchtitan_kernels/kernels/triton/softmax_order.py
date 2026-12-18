# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The summation orders of ATen's CUDA softmax and log_softmax over the last
dim (``SoftMax.cu``, ``PersistentSoftmax.cuh``), as Triton pieces, for
kernels that must be bitwise with an op whose native runs one: a loss's
log-probs, or log_softmax's backward, for example.

ATen picks the kernel from the row length, never from the values:

- Rows of up to 2048 values forward, 1024 backward: one warp per row
  (``softmax_warp_forward`` / ``softmax_warp_backward``). Lane ``l`` holds
  values ``l, l + 32, l + 64, ...`` (``lane_offsets``) and adds them in order
  from +0, then the 32 lanes combine by a butterfly (offsets 16, 8, .., 1),
  a halving tree (``lane_sum``).
- Longer rows: a block per row (``cunn_SoftMaxForward`` /
  ``cunn_SoftMaxBackward``) that reads 16-byte vectors; thread ``t`` adds
  the elements of each of its vectors in order into one accumulator
  (``add_vectors``). The kernels reduce the threads' accumulators with
  their own warp and block trees, as the per-op kernels state.

Measured on GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton
3.9.0; other torch builds or GPUs can change it.
"""

import triton
import triton.language as tl


@triton.jit
def lane_offsets(one, NUM_ITERS: tl.constexpr):
    """[NUM_ITERS, 32] offsets 32 i + l. The runtime stride ``one`` (= 1)
    keeps Triton from vectorizing the lane axis, so lane l holds its slots
    in registers, in order."""
    return tl.arange(0, NUM_ITERS)[:, None] * 32 + tl.arange(0, 32)[None, :] * one


@triton.jit
def lane_sum(v, NUM_ITERS: tl.constexpr):
    """``[NUM_ITERS, 32]`` (lane l's slots down column l) -> the row's sum:
    each lane's slots in order (a sequential in-thread cumsum; the +0 of the
    where is native's starting +0), then a butterfly over the 32 lanes."""
    cumsum = tl.cumsum(v, axis=0)
    last = tl.arange(0, NUM_ITERS)[:, None] == NUM_ITERS - 1
    return tl.sum(tl.sum(tl.where(last, cumsum, 0.0), axis=0), axis=0)


@triton.jit
def add_vectors(acc, v, LANES: tl.constexpr):
    """``acc[t] + v[4 t] + v[4 t + 1] + v[4 t + 2] + v[4 t + 3]``, in order:
    thread t's accumulator after its next 4-vector."""
    e = tl.reshape(v, [LANES, 2, 2])
    e0, e1 = tl.split(e)
    a0, a2 = tl.split(e0)
    a1, a3 = tl.split(e1)
    return (((acc + a0) + a1) + a2) + a3

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The summation order of ATen's CUDA sum of a whole contiguous fp32 tensor
to one value (``Reduce.cuh``, ``.sum()``), as host helpers and Triton
pieces, for kernels that must be bitwise with an op whose native sums every
value: a loss summed over all its elements, for example.

ATen's configuration (``setReduceConfig``) depends on the number of values
n and the GPU, never on the values (``config``), for n from 4 to
``MAX_VALUES`` (past 2^31 bytes ATen splits the sum for 32-bit indexing):

- The values are read as 16-byte vectors of 4. A CTA is ``threads``
  threads in one row: the largest power of 2 up to n / 4, at most 512.
- If a thread would add 256 values or more, ``ctas`` CTAs split them:
  ``max(min(target, values / 16), values / 256)``, rounded up, where
  ``target`` is the CTAs the GPU holds at once (SMs times threads per SM
  over ``threads``).

Thread x of CTA z adds element e of the vectors ``z * threads + x + k *
threads * ctas`` (k = 0, 1, ..) into its accumulator e (from +0), in order.
Then:

- it adds its accumulators as ``((a0 + a1) + a2) + a3``, and the CTA's
  threads combine by a halving tree, ``s[x] + s[x + threads / 2]`` down to
  1 (``cta_sum``);
- with several CTAs, each stores its sum, and the last to finish adds them:
  thread x adds CTAs x, x + threads, x + 2 threads, .. in order (from +0),
  then the same halving tree (``combine``).

Measured on GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0; the CTA count follows n and the SM count, and other torch
builds or GPUs can change the order.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, tree

# The most values ATen sums in one pass: 2^31 bytes of fp32 (32-bit indexing).
MAX_VALUES = 2**29
_MAX_THREADS = 512  # ATen's reduction block, at most
# A thread's values past which the CTAs split the values, and the fewest a
# thread keeps then (setReduceConfig's max and min values per thread).
_MAX_VALUES_PER_THREAD = 256
_MIN_VALUES_PER_THREAD = 16


class FullSumConfig(NamedTuple):
    threads: int  # per CTA, one row of them
    ctas: int


def config(n: int, device: torch.device) -> FullSumConfig:
    """ATen's launch for summing ``n`` (4 to ``MAX_VALUES``) contiguous fp32
    values on ``device``."""
    threads = min(_MAX_THREADS, 1 << ((n // 4).bit_length() - 1))
    values_per_thread = -(-n // threads)
    if values_per_thread < _MAX_VALUES_PER_THREAD:
        return FullSumConfig(threads, 1)
    props = torch.cuda.get_device_properties(device)
    target = props.multi_processor_count * (
        props.max_threads_per_multi_processor // threads
    )
    ctas = max(
        min(target, -(-values_per_thread // _MIN_VALUES_PER_THREAD)),
        -(-values_per_thread // _MAX_VALUES_PER_THREAD),
    )
    return FullSumConfig(threads, ctas)


@triton.jit
def cta_sum(acc, THREADS: tl.constexpr):
    """A CTA's ``[4 * THREADS]`` accumulators (thread x's at 4 x .. 4 x + 3)
    -> its sum, ``[1]``."""
    lanes = lane_chain(tl.reshape(acc, [1, 4 * THREADS]), 1, THREADS, 4)
    return tree(lanes, 1, THREADS)


@triton.jit
def combine(PART, ctas, THREADS: tl.constexpr, CACHE: tl.constexpr):
    """The last CTA's sum of the ``ctas`` CTA sums at ``PART`` -> ``[1]``:
    thread x adds CTAs x, x + THREADS, .. in order, then the halving tree.
    Its first add, +0 + CTA x, is CTA x's sum (a CTA's sum starts from +0
    accumulators, so it is never -0). ``CACHE`` is the loads' cache
    modifier: ``".cg"`` when the sums were stored by other CTAs of the same
    launch."""
    x = tl.arange(0, THREADS)
    s = tl.load(PART + x, mask=x < ctas, other=0.0, cache_modifier=CACHE)
    for c in range(THREADS, ctas, THREADS):
        s += tl.load(PART + c + x, mask=c + x < ctas, other=0.0, cache_modifier=CACHE)
    return tree(tl.reshape(s, [1, THREADS]), 1, THREADS)

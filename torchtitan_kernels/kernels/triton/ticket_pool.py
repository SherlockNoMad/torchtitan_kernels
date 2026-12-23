# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zeroed int32 counters for last-arrival tickets, with no memset per call.

A kernel whose last program to finish (an atomic ticket) runs a final step,
such as adding the other programs' partial sums, needs its counters at zero
when it launches. If that last program also resets them, a counter is zero
again after every launch and can be reused without a memset. ``TicketPool``
hands out such counters:

- Eager calls: one counter buffer per (device, stream), reused by every call
  on that stream. Launches on one stream don't overlap.
- Calls captured in a CUDA graph: a slot of their own, from a pool zeroed
  once per device outside any capture. Graphs replayed on other streams then
  never share a counter, and no replay runs a memset. torchtitan captures its
  graphs on a stream the op never ran on eagerly, so a buffer created by
  ``torch.zeros`` during capture would put a memset in every replay (about
  1 to 4 us per call on GB300).

An eager call that would leave less than half of the pool free makes a new
one, so a capture of up to ``slots // 2`` calls after an eager call always
finds zeroed slots. If none is left when a call is captured, the capture
zeroes its own buffer, which costs a memset per replay but stays correct.

A pool is zeroed on the stream of the eager call that makes it. An eager
call on another stream that takes a slot first waits for that memset (an
event). ``torch.cuda.graph`` synchronizes the device before it captures, so
captured calls find their slots zeroed.

The kernels must reset every counter they use before they finish; the pool
never zeroes a slot after handing it out. Pools are never freed (a CUDA
graph holds only raw pointers to its calls' slots), so a process that
captures many calls keeps ``slots * size`` int32 per ``slots // 2`` of them.
"""

from collections.abc import Callable

import torch


class TicketPool:
    """``pool(device)``: a zero int32 counter buffer ``[size]`` for one
    launch on the current stream (see the module docstring). ``size`` is an
    int or a function of the device (for buffers sized by the SM count)."""

    def __init__(
        self, size: int | Callable[[torch.device], int], slots: int = 512
    ) -> None:
        self._size = size
        self._slots = slots
        self._pools: dict[torch.device, list] = {}  # device: [pool, slots used]
        # Every pool ever made: graphs keep raw pointers to their slots, and
        # nothing else holds a captured call's slot.
        self._kept: list[torch.Tensor] = []
        self._streams: dict[tuple[torch.device, int], torch.Tensor] = {}

    def _buffer_size(self, device: torch.device) -> int:
        return self._size(device) if callable(self._size) else self._size

    def __call__(self, device: torch.device) -> torch.Tensor:
        if device.index == torch.cuda.current_device():
            capturing = torch.cuda.is_current_stream_capturing()
        else:
            with torch.cuda.device(device):
                capturing = torch.cuda.is_current_stream_capturing()
        pool = self._pools.get(device)
        if not capturing:
            stream = torch.cuda.current_stream(device)
            if pool is None or 2 * (pool[1] + 1) > self._slots:
                # A new pool, zeroed here, for the captures to come: after
                # this call, ``slots // 2`` captured calls get a slot.
                pool = [
                    torch.zeros(
                        self._slots,
                        self._buffer_size(device),
                        device=device,
                        dtype=torch.int32,
                    ),
                    0,
                    torch.cuda.Event(),
                ]
                # The memset runs on this stream: another stream waits for
                # it before it first uses a slot (below).
                pool[2].record(stream)
                self._pools[device] = pool
                self._kept.append(pool[0])
            key = (device, stream.cuda_stream)
            counters = self._streams.get(key)
            if counters is not None:
                return counters
        elif pool is None or pool[1] == self._slots:
            # No zeroed slot left outside the graph: the graph zeroes its own
            # buffer at each replay.
            return torch.zeros(
                self._buffer_size(device), device=device, dtype=torch.int32
            )
        counters = pool[0][pool[1]]
        pool[1] += 1
        if not capturing:
            stream.wait_event(pool[2])
            self._streams[key] = counters
        return counters

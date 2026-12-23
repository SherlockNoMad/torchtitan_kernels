# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.kernels.triton.ticket_pool``."""

import unittest
import warnings

import torch

from torchtitan_kernels.kernels.triton.ticket_pool import TicketPool


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestTicketPool(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda", torch.cuda.current_device())

    def test_eager_calls_share_their_stream_buffer(self):
        pool = TicketPool(lambda device: 5)
        first = pool(self.device)
        self.assertEqual(first.shape, (5,))
        self.assertEqual(first.dtype, torch.int32)
        self.assertEqual(torch.count_nonzero(first).item(), 0)
        self.assertEqual(pool(self.device).data_ptr(), first.data_ptr())
        with torch.cuda.stream(torch.cuda.Stream()):
            other = pool(self.device)
        self.assertNotEqual(other.data_ptr(), first.data_ptr())

    def test_other_streams_wait_for_the_pool_memset(self):
        # A pool is zeroed on the stream that makes it; another stream's
        # first eager call must not read its slot before that memset runs.
        pool = TicketPool(4096, slots=8)
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(s1):
            # Nonzero bytes where s1's next allocation of this size lands.
            junk = torch.full((8, 4096), 5, device=self.device, dtype=torch.int32)
            del junk
        torch.cuda.synchronize()
        with torch.cuda.stream(s1):
            torch.cuda._sleep(50_000_000)  # the memset waits behind this
            pool(self.device)
        with torch.cuda.stream(s2):
            seen = pool(self.device).clone()
        torch.cuda.synchronize()
        self.assertEqual(torch.count_nonzero(seen).item(), 0)

    def test_captured_calls_take_slots_of_their_own(self):
        pool = TicketPool(3)
        eager = pool(self.device)  # makes the pool
        slots = pool._pools[self.device][0]
        graph = torch.cuda.CUDAGraph()
        # The capture zeroes nothing, so the graph is empty (a warning).
        with (
            warnings.catch_warnings(),
            torch.cuda.graph(graph, stream=torch.cuda.Stream()),
        ):
            warnings.simplefilter("ignore")
            captured = [pool(self.device) for _ in range(3)]
        ptrs = {c.data_ptr() for c in captured + [eager]}
        self.assertEqual(len(ptrs), 4)
        for c in captured:
            self.assertEqual(
                c.untyped_storage().data_ptr(), slots.untyped_storage().data_ptr()
            )

    def test_capture_before_any_pool_zeroes_its_own(self):
        pool = TicketPool(2)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
            own = pool(self.device)
        self.assertEqual(pool._pools, {})
        own.fill_(7)
        graph.replay()  # the memset captured with it
        torch.cuda.synchronize()
        self.assertEqual(torch.count_nonzero(own).item(), 0)

    def test_full_pool(self):
        pool = TicketPool(1, slots=2)
        eager = pool(self.device)  # one slot for this stream
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
            in_pool = pool(self.device)
            own = pool(self.device)  # no slot left: its own buffer
        slots = pool._pools[self.device][0]
        self.assertEqual(
            in_pool.untyped_storage().data_ptr(), slots.untyped_storage().data_ptr()
        )
        self.assertNotEqual(
            own.untyped_storage().data_ptr(), slots.untyped_storage().data_ptr()
        )
        # The next eager call, with more than half of the pool taken, makes
        # a new pool (and keeps its stream's slot).
        self.assertEqual(pool(self.device).data_ptr(), eager.data_ptr())
        new = pool._pools[self.device][0]
        self.assertIsNot(new, slots)
        # The old pool stays alive for the graph that holds its slot.
        self.assertTrue(any(kept is slots for kept in pool._kept))
        with (
            warnings.catch_warnings(),
            torch.cuda.graph(torch.cuda.CUDAGraph(), stream=torch.cuda.Stream()),
        ):
            warnings.simplefilter("ignore")  # an empty graph
            captured = pool(self.device)
        self.assertEqual(
            captured.untyped_storage().data_ptr(), new.untyped_storage().data_ptr()
        )


if __name__ == "__main__":
    unittest.main()

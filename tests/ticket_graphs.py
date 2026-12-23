# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A check for ops whose triton kernels take their ticket counters from a
``kernels/triton/ticket_pool.TicketPool``: in CUDA graphs and on several
streams, each launch in flight has counters of its own, every counter is zero
again after its launches, and the outputs stay bitwise with native."""

from unittest import mock

import torch


def check_tickets_in_cuda_graphs(test, kernels, name, run, sets, wants, rounds=6):
    """``kernels.<name>``: the op's ``TicketPool``, taken once per call.
    ``run(inputs)``: the op's triton outputs (a list of tensors) for a list
    of input tensors; ``sets``: 3 or more such lists, the same shapes;
    ``wants``: native's outputs for each.

    Covers a graph captured before the pool exists (it zeroes its own
    counters), two graphs captured on new streams with two calls each,
    replayed ``rounds`` times on new inputs, and eager calls on two streams
    at once. After each round: every output matches native, and every
    counter, the pool's and the first graph's own, is zero. At the end: the
    4 captured calls and the 2 streams' eager calls used 6 distinct slots of
    the pool."""
    pool = getattr(kernels, name)
    counters = []

    def tracked(device):
        c = pool(device)
        counters.append(c)
        return c

    with torch.no_grad(), mock.patch.object(kernels, name, tracked):
        a, b = ([x.clone() for x in sets[0]] for _ in range(2))
        graphs = []
        with mock.patch.dict(pool._pools, clear=True):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
                got_a = run(a)
            graphs.append((graph, got_a, None))
        own = list(counters)
        test.assertEqual(len(own), 1)
        run(a)  # an eager call makes the pool if there is none
        slots = pool._pools[a[0].device][0]
        first = len(counters)
        for _ in range(2):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
                got_a = run(a)
                got_b = run(b)
            graphs.append((graph, got_a, got_b))
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        for i in range(rounds):
            j, k = i % len(sets), (i + 1) % len(sets)
            for graph, got_a, got_b in graphs:
                for x, y in zip(a + b, sets[j] + sets[k]):
                    x.copy_(y)
                graph.replay()
                test.assert_bitwise(got_a, wants[j])
                if got_b is not None:
                    test.assert_bitwise(got_b, wants[k])
            torch.cuda.synchronize()
            outs = []
            for stream, inputs in zip(streams, (sets[j], sets[k])):
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    outs.append(run(inputs))
            torch.cuda.synchronize()
            test.assert_bitwise(outs[0], wants[j])
            test.assert_bitwise(outs[1], wants[k])
            test.assertEqual(torch.count_nonzero(slots).item(), 0)
            test.assertEqual(torch.count_nonzero(own[0]).item(), 0)
        test.assertEqual(len({c.data_ptr() for c in counters[first:]}), 6)
        for c in counters[first:]:
            test.assertEqual(
                c.untyped_storage().data_ptr(), slots.untyped_storage().data_ptr()
            )

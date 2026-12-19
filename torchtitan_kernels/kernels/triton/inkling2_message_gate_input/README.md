# kernels/triton/inkling2_message_gate_input

The `triton` backend of
[`interfaces.inkling2_message_gate_input`](../../../interfaces/inkling2_message_gate_input.py):
hand-written Triton kernels (`kernels.py`) for Inkling 2 Mini's message gate
input, `cat(rms(x_TD), rms(message_TD)).to(dtype)` with
`rms(x) = x * rsqrt(mean(x * x, -1) + eps)` in fp32, run as custom ops by a
`TritonOp` (`__init__.py`).

Native runs one ATen kernel per op in fp32, for each input: `x * x`, the
mean over D (ATen's row sum of that contiguous `[T, D]` times its mean
factor), `+ eps`, `rsqrt`, `x * rstd`; then the concatenation and one cast.
Its backward runs each op's backward formula: the row sum over D of
`g * x` (the mul's `sum_to_size` onto rstd), rsqrt's and the mean's
formulas, and the mul's and pow's input gradients added. These kernels:

- Forward: one program per block of rows of one input (`x_TD` or
  `message_TD`). It adds each row's squares in the order of ATen's row sum,
  keeps the row's rstd for the backward, then writes its half of the output
  from a second read of the rows, which stay in L2 (the first read keeps
  them, the second evicts them, and the output streams past).
- Backward: the same layout. It adds each row's `fl(g * x)` in the same
  order, then writes the input gradient from a second read.

The row sums follow `kernels/triton/row_sum_order.py`: L lanes per row, lane
l adds the 16-byte vectors l, l + L, ... into 4 accumulators from +0, then
`((a0 + a1) + a2) + a3` and a halving tree over the L lanes. L is 32 from 16
rows at D = 2304; with fewer rows ATen widens a row to 64 to 512 lanes in one
halving tree (`kernels.row_lanes`, `row_sum_order.tree`). Every op rounds as
native's does: no fma contraction, libdevice's `rsqrt` compiled without
flushing denormals, the mean as a multiply by ATen's fp32 mean factor
(`fp32(T) / fp32(T * D)`) and the mean's backward by `fl(1 / D)` (ATen
divides by a scalar with its reciprocal). The launch shapes never change the
bits.

## Inputs

fp32 `x_TD` and `message_TD` `[T, D]` with unit stride over D and rows at
any stride (the call sites pass slices of `[T, Q, D]` block mixes), any
T >= 1, and D a multiple of 4 from 128 up to where ATen splits a row across
warps (8160 from 16 rows, 7680 at one row); `dtype` bf16 or fp32; any `eps`.
`kernels.covers` checks these, and other inputs raise `ValueError`.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding op by op, and ATen's row-sum order |
| Batch invariant | no | as native: below 16 rows ATen's row sums use more lanes per row, in another order |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The sums' order belongs to ATen's reduction; other torch builds
or GPUs can change it. Nothing checks the target at run time.

Verified bitwise (byte for byte) against native on that target, the output
and both gradients, through the interface, `eps = 1e-6`, with a zero row
from T = 4:
- D = 2304 (Inkling 2 2-mini) at T in {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17,
  31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000, 1023, 1024,
  1025, 4096, 8191, 16384, 32771}, `x_TD` contiguous or a slice of
  `[T, 3, D]`, `message_TD` a slice of `[T, 4, D]`, `dtype` bf16 and fp32,
  2 seeds;
- D in {128, 132, 256, 512, 1000, 1024, 2048, 2052, 4096, 4608, 7680, 8160}
  at T in {1, 2, 9, 16, 129, 4096} where covered, values scaled by 1, 1e-20
  and 1e15;
- D = 2304 at T = 262144 (bf16) and 500000 (bf16 and fp32), where the
  output's offsets pass 2^31 and ATen splits its row sums for 32-bit
  indexing.

`tests/test_inkling2_message_gate_input.py` checks each claim at the test
cases (T = 1, 2, 129, 256, both layouts and dtypes) and at 4096 tokens.

## Performance

`python benchmarks/bench.py inkling2_message_gate_input` on GB300,
microseconds (Inkling 2 2-mini, D = 2304, the MLP and sliding-window call
sites' layout: contiguous `x_TD`, a `message_TD` slice, bf16 output):

| tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|
| 4096 | 142.7 / 274.8 | 41.5 / 40.9 | 25.0 / 39.7 |
| 16384 | 559.9 / 1046.1 | 123.7 / 121.3 | 70.4 / 120.3 |
| 65536 | 2124.5 / 3997.7 | 442.5 / 438.8 | 259.0 / 438.8 |
| 262144 | 8389.2 / 16695.0 | 1721.7 / 1705.2 | 1006.5 / 1712.3 |

- Forward: 5.7x to 8.3x native's speed (geomean 7.46x), 0.585x
  `torch.compile`'s time (geomean; 0.57x to 0.60x). From 16384 tokens it
  reaches 81% to 91% of the DRAM roofline; `torch.compile` runs two
  reductions and a pointwise kernel.
- Backward: 6.9x to 9.8x native's speed (geomean 8.55x), 0.99x
  `torch.compile`'s time (geomean; 0.97x to 1.004x, the last at 262144
  tokens, where both read every row twice at 89% of the DRAM roofline, the
  practical ceiling: an elementwise kernel reaches 88%).

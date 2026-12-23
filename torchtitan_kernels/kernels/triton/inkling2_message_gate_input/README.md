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
formulas, and the mul's and pow's input gradients: two terms, which autograd
adds in that order to what the input's other uses passed before (the message
gate's combine reads both inputs, and a sliding-window layer's q, k and v
gates share one `x_TD`). These kernels:

- Forward: one program per block of rows of one input (`x_TD` or
  `message_TD`). It adds each row's squares in the order of ATen's row sum,
  keeps the row's rstd for the backward, then writes its half of the output
  from a second read of the rows, which stay in L2 (the first read keeps
  them, the second evicts them, and the output streams past).
- Backward: the same layout. It adds each row's `fl(g * x)` in the same
  order, then writes the input gradient's two terms from a second read, as
  two tensors. The op takes each input twice, the second time as a view
  (`__init__.py`), so autograd adds them as it adds native's; one summed
  gradient would round as native only for an input with no other use.
  Autograd's adds run right after the kernel and read the terms from the
  first row up (`x_TD`'s square term last), so up to 16384 rows the kernel
  writes its row blocks from the last to the first and leaves the first
  4096 rows' terms in L2 for them, all but `x_TD`'s square term; the rest
  streams past.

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
| Bitwise with native | on the target below | native's rounding op by op, ATen's row-sum order, and each input's gradient handed to autograd as native's two terms |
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
  indexing;
- through torchtitan's `Inkling2MessageGate` (its combine reads both
  inputs; one `x_TD` shared by a sliding-window layer's q, k and v gates),
  on inputs captured from an Inkling 2 Mini training step (T = 8192): both
  input gradients.

`tests/test_inkling2_message_gate_input.py` checks each claim at the test
cases (T = 1, 2, 129, 256, both layouts and dtypes) and at 4096 tokens, and
the gradients where another use of both inputs adds to them.

## Performance

`python benchmarks/bench.py inkling2_message_gate_input` on GB300,
microseconds (Inkling 2 2-mini, D = 2304, the MLP and sliding-window call
sites' layout: contiguous `x_TD`, a `message_TD` slice, bf16 output):

| tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|
| 4096 | 144.0 / 274.2 | 41.7 / 41.6 | 25.0 / 80.4 |
| 16384 | 559.4 / 1045.4 | 123.6 / 121.5 | 71.5 / 287.7 |
| 65536 | 2123.9 / 3997.1 | 441.9 / 439.0 | 259.5 / 1118.1 |
| 262144 | 8384.3 / 16672.6 | 1721.3 / 1709.4 | 1007.0 / 4429.2 |

- Forward: 5.8x to 8.3x native's speed (geomean 7.44x), 0.587x
  `torch.compile`'s time (geomean; 0.58x to 0.60x). From 16384 tokens it
  reaches 80% to 91% of the DRAM roofline; `torch.compile` runs two
  reductions and a pointwise kernel.
- Backward: 3.4x to 3.8x native's speed (geomean 3.59x), 2.34x
  `torch.compile`'s time (geomean; 1.93x to 2.59x). It writes each input's
  gradient as two terms, and autograd adds them (an elementwise add of two
  fp32 `[T, D]` tensors per input, outside the kernel), so a call moves at
  least 52 T D bytes: the kernel reads `g` (bf16) and both inputs and writes
  four fp32 terms (28 T D), and the adds read the terms and write both
  gradients (24 T D). `torch.compile` writes one fused gradient per input,
  20 T D bytes, which rounds as native only for an input with no other use.
  At 65536 tokens the backward moves the 52 T D bytes at 89% of the DRAM
  roofline; the kernel alone takes 81.7 us at 8192 tokens and 610.6 us at
  65536 (87%). Up to 16384 tokens, leaving the first rows' terms in L2 for
  the adds takes 3% off at 4096 tokens and 2% at 16384.
  Native, in the model, materializes and adds the same two terms. In the
  message gate's pattern (another use of both inputs, created after the op),
  the whole backward takes 264.5 us against native's 648.6 us at 8192 tokens
  (2.5x), 1965.2 against 4837.3 at 65536.

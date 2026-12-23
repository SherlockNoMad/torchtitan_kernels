# kernels/triton/qsa_block_kl

The `triton` backend of
[`interfaces.qsa_block_kl`](../../../interfaces/qsa_block_kl.py):
hand-written Triton kernels (`kernels.py`) for the summed KL of the QSA
indexer from the teacher over selected blocks, run as custom ops by a
`TritonOp` (`__init__.py`).

Native runs a chain of `[Q, B]` kernels around log_softmax (the -inf mask and
fill, the teacher's mask, row sum, clamp and division, xlogy, the product and
difference) and a sum; its backward runs their gradients and log_softmax's
backward. These kernels do each direction in one kernel:

- Forward (from 16 rows up): the sum over slots is ATen's sum of a
  contiguous fp32 vector, whose CTA z adds the 2048-value blocks z, z + ctas,
  .. (4 rows each at B = 512). Program (z, r), one warp, takes row r of each
  of CTA z's blocks: it sums `exp(x - max)` in the order of native's
  log_softmax and the masked teacher in the order of native's generic
  reduction, and adds each slot's `xlogy(t, t) - t * log_q` to its slot's
  accumulator, then stores the row's max, `log(sum)`, clamped teacher sum and
  reciprocal. The last of a CTA's programs to finish sums its accumulators in
  ATen's order, and the last CTA adds the CTAs' sums, as ATen's semaphores do.
  The kernel resets its counters, which come from a `TicketPool`
  ([`ticket_pool.py`](../ticket_pool.py)), so no call and no CUDA graph
  replay needs a memset.
  No `[Q, B]` buffer is written, so the loss sums in native's order at every
  Q. Below 16 rows (another teacher-sum order) or past 2^29 slots, one warp
  per row writes each slot's value and ATen sums them, as native does.
- Backward: one warp per row. It sums log_softmax's output gradient `-g * t`
  over the row in the order of native's log_softmax backward, then writes
  `fma(-exp(log_q), S, -g * t)` on used slots, 0 elsewhere. Threads read
  adjacent slot pairs (8-byte accesses), each lane's chain passing from the
  thread with its first half of slots to the one with its second.

The orders, which `kernels.py`'s docstring spells out:
- log_softmax's sum and its backward's: lane l of a warp chains slots l,
  l + 32, l + 64, ...; the 32 lanes combine by a butterfly (a halving tree).
- The teacher's row sum: `bw` lanes as native's reduction picks them from Q
  and B, 4 accumulators per lane over the 4-vectors at stride `bw` vectors,
  chained per lane, then a halving tree over the lanes (32 lanes from 16
  rows up).
- The loss: ATen's sum over all Q B slots, in
  [`full_sum_order.py`](../full_sum_order.py)'s order (CTAs from the slot
  count and the SM count; per CTA, 4 accumulators per thread, chained, then a
  halving tree over 512 threads; the CTAs' sums by another).

Two exact shortcuts give native's bits with fewer instructions. A zero
dividend sends `div_rn` (native's correctly rounded division) down its slow
path, so the kernels divide 1 there and select the signed zero. Rows whose
nonzero teacher values and sum lie in [2^-60, 2^60] (nearly every row; the
others take `div_rn`) divide by the correctly rounded reciprocal of the sum
with two corrections (correctly rounded by Markstein's theorem), and take
their logs with libdevice's `logf` polynomial without its special-case
handling. The division matches `div_rn` on 5e10 pairs in that range, the log
matches `logf` on every positive normal float.

The row max needs no particular NaN handling: a NaN score makes the row's
sum, and so every log-prob, NaN, whatever the max.

## Inputs

Contiguous fp32 `scores_QB` and `teacher_QB`, both `[Q, B]`, any Q >= 1, B in
{256, 512, 1024} (every model's B is 512; native's kernels add in other
orders at other B; `kernels.covers`). The teacher takes no gradient, as in
native. The interface runs native on other inputs, such as the smaller B of a
microbatch of fewer than `token_budget` tokens: native is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes; atomics only pick which program adds the sums, in a fixed order |
| Bitwise with native | on the target below | native's softmax and reduction orders, its backward's fma, and ATen's sum's order over the slots |
| Batch invariant | no | the loss sums over tokens, as native's does |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Native's order belongs to torch's softmax and reduction kernels and the
compiler they are built with. Other torch builds or GPUs can change it.
Nothing checks the target at run time.

Verified bitwise against native on that target (loss and gradient, byte for
byte):
- B in {256, 512, 1024} at Q in {1, 2, 3, 5, 7, 8, 15, 16, 17, 31, 33, 255,
  513, 608, 609, 4096, 4097, 16384, 65536} and, at B = 512, 262144, with
  random scores and teachers, non-finite rows, and teachers that take each
  fallback (values below 2^-60 or subnormal, sums past 2^60, -0, negative,
  inf and NaN values, rows without mass), plus the tests' inputs at each Q;
- rows with +inf or NaN scores, all-NaN and all-+inf rows, and rows of all
  -inf, NaN payloads included;
- the sum over 1023, 1024, 1025 and 2048 CTAs at each B, and Q = 262160 and
  300000 at B = 512 and Q = 131088 and 524288 (N = 2^29, 4096 CTAs) at
  B = 1024, plus two calls in a row on different inputs at 1025 CTAs.

`tests/test_qsa_block_kl.py` checks each claim at the test cases and every
model at 4096 tokens, and the non-finite rows.

## Performance

`python benchmarks/bench.py qsa_block_kl` on GB300, microseconds:

| Tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|
| 4096 | 61.6 / 27.8 | 15.5 / 11.4 | 15.5 / 11.4 |
| 16384 | 148.5 / 64.6 | 27.8 / 22.0 | 25.8 / 22.0 |
| 65536 | 613.3 / 275.5 | 70.8 / 64.8 | 67.2 / 65.5 |
| 262144 | 2469.7 / 1230.9 | 255.1 / 232.6 | 232.0 / 234.4 |

(B = 512, both models.)
- forward: 4.0x to 10.6x native's speed (geomean 6.9x), and 0.95x
  `torch.compile`'s time (geomean; 0.91x to 1.00x);
- backward: 2.4x to 5.3x native's speed (geomean 3.5x), and 1.00x
  `torch.compile`'s time (geomean; 1.00x to 1.01x).

The backward reaches 87% of the DRAM roofline at 262144 tokens, where
bench.py's elementwise kernel reaches 88%, and a kernel that only adds the
scores and teacher and stores the sum takes as long as either backward: it
and `torch.compile`'s run at the bandwidth limit. The forward is bound by its
math (an accurate exp, log and division per slot), which the shortcuts above
trim.

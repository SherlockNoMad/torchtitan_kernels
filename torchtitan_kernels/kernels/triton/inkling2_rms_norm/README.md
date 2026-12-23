# kernels/triton/inkling2_rms_norm

The `triton` backend of
[`interfaces.inkling2_rms_norm`](../../../interfaces/inkling2_rms_norm.py):
hand-written Triton kernels (`kernels.py`) for Inkling 2's RMSNorm,
`(weight_D * x * rsqrt(mean(x^2, -1) + eps)).to(x.dtype)` computed in fp32,
run as custom ops by a `TritonOp` (`__init__.py`).

Native runs one ATen kernel per op in fp32: the cast (none for an fp32 x),
`x * x`, the mean over D (ATen's row sum times its mean factor), `+ eps`,
`rsqrt`, the two muls and the cast back. Its backward runs each op's
backward formula: the sum over D of `fl(dy * w) * x` for rstd (the mul's
`sum_to_size`), rsqrt's and the mean's formulas, the mul's and the square's
gradients of x, and the sum over the rows of `dy * x_hat` for the weight.
These kernels (the structure of
[`offset_rmsnorm`](../offset_rmsnorm/README.md)'s, without its `1 +`, and
for fp32 or bf16 x):

- Forward: one program per row, which reads the whole row into registers
  with all of its loads in flight, adds its squares in the order of ATen's
  row sum (each lane's accumulators chunk by chunk: the chunks sit along an
  axis within the thread, added by an in-thread cumsum), keeps the row's
  rstd for the backward and writes the output from the registers. Where a
  row takes more than 72 values per thread, and at D = 4608 for 1280 to
  2432 fp32 rows or 2432 to 4864 bf16 rows (where the one-row kernel, at 8
  or 10 programs per SM for want of registers, was up to 1.06x slower), the
  two-pass kernel runs instead: one program per block of rows adds the
  squares chunk by chunk in a loop, then writes the output from a second
  read of the rows (from L2).
- Backward: one pass, with one program per accumulator of ATen's column sum
  of the weight's products (CTA, warp, accumulator). It visits that
  accumulator's rows in order, with the next row's loads in flight, adds
  each row's `fl(dy * w) * x` in the order of ATen's row sum (the row held in
  that sum's layout: in-thread cumulative sums plus the lane trees), writes
  the input gradient and keeps the row's weight products in registers. A
  small kernel then adds each CTA's four accumulators per warp and its warps
  as ATen does, and the column-sum module's last step adds the CTAs.

x's gradient reaches autograd as two terms in native: the product's
`fl(fl(dy * w) * rstd)` and then the square's `fl(c * fl(2 * x))`. For a
bf16 x, the cast's node adds them in fp32 and rounds once, so the kernel
writes that sum in bf16. An fp32 x is native's `x.float()` itself, so
autograd adds each term, in that order, to what x's other uses passed
before (`fl(fl(B0 + A) + B)`); one summed gradient (`fl(B0 + fl(A + B))`)
would differ. For an fp32 x the backward writes both terms, and the op takes
x a second time as a view (`x_TD.view_as(x_TD)`): the first term reaches x
from the op's node, the second through the view's node, which runs next, as
native's do.

The weight's gradient leaves the backward in fp32, as native's mul hands
its sum over T to autograd, which casts it to the weight's gradient dtype:
the weight's dtype, or its `grad_dtype` where one is set. FSDP2's mixed
precision sets fp32 on its bf16 unsharded parameters, so there the sum
reaches FSDP unrounded; rounding it to bf16 in the kernel would differ.

Every op rounds as native's does: no fma contraction, libdevice's `rsqrt`
compiled without flushing denormals, the mean as a multiply by ATen's fp32
mean factor and the mean's backward by `fl(1 / D)` (ATen divides by a
scalar with its reciprocal). The row sums follow ATen's order from the
shared `kernels/triton/row_sum_order.py` (32 lanes per row from 16 rows at
the models' D, 4 accumulators per lane, halving trees; with fewer rows ATen
widens a row to 64 to 512 lanes in one halving tree, `kernels.row_layout`),
the weight's sum from `kernels/triton/column_sum_order.py`, which depends on
the row count and the SM count. The launch shapes never change the bits.

## Inputs

An fp32 or bf16 `x_TD` `[T, D]` with unit stride over D and rows at any
stride (the call sites pass contiguous block mixes, slices of a
full-attention layer's `[T, 3, D]` mix, and the bf16 embeddings), any
T >= 1, and D a multiple of 4 from 128 to 16384 (below 16 rows, up to where
ATen splits a row across warps); a contiguous fp32 or bf16 `weight_D` `[D]`;
any `eps`. `kernels.covers` checks these, and other inputs raise
`ValueError`.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding op by op, ATen's row-sum and column-sum orders, and an fp32 x's gradient as native's two terms |
| Batch invariant | no | as native: below 16 rows ATen's row sums use more lanes per row, in another order, and the weight's gradient sums over rows in an order that changes with the row count |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The sums' orders belong to ATen's reduction (the column sum's
also to the SM count). Other torch builds or GPUs can change them. Nothing
checks the target at run time.

Verified bitwise (byte for byte) against native on that target, the output,
x's gradient and the weight's, through the interface, with a zero row and a
-0 output-gradient row:
- D = 2304 and 4608 at T in {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32,
  33, 63, 64, 65, 100, 127, 128, 129, 255, 256, 257, 1000, 1023, 1024, 1025,
  1279, 1280, 2000, 2432, 2433, 3001, 4096, 4864, 4865, 8191, 8192, 16384,
  32771}, x contiguous, a slice of `[T, 3, D]` and a column slice of a padded
  `[T, D + 64]`, (x, weight) fp32 / bf16, bf16 / bf16 and fp32 / fp32, with
  and without another use of x created after the op, 2 seeds;
- D in {128, 132, 256, 512, 1000, 1024, 2048, 2052, 2304, 3072, 4096, 4608,
  5120, 7680, 8160, 8192, 12288, 16384} at T in {1, 2, 9, 16, 17, 129, 1000,
  1300, 2500, 4096, 20001} where covered;
- D = 2304 and 4608 at T in {65536, 116509, 131075, 262144}, where ATen
  splits the fp32 weight sum into row pieces for 32-bit indexing;
- the forward's output and rstd (which the backward reads) at every T from 1
  to 64, every 37th from 65 to 8982, and at 1280, 2432 and the powers of 2
  from 128 to 8192, each plus and minus 1 (D = 2304 and 4608, the three
  layouts, fp32 and bf16 x and weight, a zero and a tiny row), and with each
  of the one-row kernel's launch variants forced.

`tests/test_inkling2_rms_norm.py` checks each claim at the test cases (both
models' D, the three layouts, T = 1, 2, 129, 256, bf16 and fp32 weights; and
2048 for 2-small's fp32 block mix, the two-pass forward) and at 4096 tokens, that each input's gradient adds to its other uses'
gradients as native's does, and the weight's gradient under an fp32
`grad_dtype`.

## Performance

`python benchmarks/bench.py inkling2_rms_norm --tokens 4096 16384 65536` (and
`--tokens 262144`) on GB300 (every `MODEL_DIMS` entry), microseconds at 16k
tokens:

| Use | dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Inkling 2 2-small block mix | D = 4608 | 597.0 / 1292.5 | 94.7 / 221.3 | 92.8 / 340.5 |
| Inkling 2 2-small full-attention q/k/v | D = 4608 | 692.7 / 1374.1 | 94.8 / 219.2 | 94.5 / 339.9 |
| Inkling 2 2-small embeddings | D = 4608 | 726.0 / 1423.1 | 49.7 / 131.6 | 51.7 / 133.6 |
| Inkling 2 2-mini block mix | D = 2304 | 311.8 / 677.6 | 50.1 / 117.3 | 49.7 / 187.3 |
| Inkling 2 2-mini full-attention q/k/v | D = 2304 | 359.9 / 722.1 | 50.6 / 116.8 | 51.0 / 188.3 |
| Inkling 2 2-mini embeddings | D = 2304 | 377.7 / 746.4 | 35.3 / 76.9 | 29.2 / 67.2 |

Speedup over native = native time / triton time; time relative to
`torch.compile` = triton time / torch.compile time. Geomean over the 6 uses
(range):

| tokens | fwd vs native | bwd vs native | fwd vs compile | bwd vs compile |
|---|---|---|---|---|
| 4096 | 6.28x (4.51x to 10.42x) | 4.47x (3.38x to 7.83x) | 0.92x (0.87x to 1.00x) | 1.22x (0.90x to 1.45x) |
| 16384 | 8.51x (6.28x to 14.04x) | 5.41x (3.62x to 11.10x) | 0.97x (0.83x to 1.04x) | 1.33x (0.87x to 1.61x) |
| 65536 | 9.24x (6.62x to 15.86x) | 6.13x (3.84x to 14.72x) | 0.98x (0.87x to 1.01x) | 1.38x (0.84x to 1.73x) |
| 262144 | 9.52x (6.74x to 16.43x) | 6.35x (4.07x to 16.98x) | 0.98x (0.87x to 1.00x) | 0.51x (0.09x to 2.01x) |

The forward alone under inference mode at an RL generator's token counts
(`--regime rl`), its kernel's device time (CUPTI), triton / torch.compile in
microseconds:

| tokens | 2-small block mix | 2-small full-attention q/k/v | 2-small embeddings | 2-mini block mix | 2-mini full-attention q/k/v | 2-mini embeddings |
|---|---|---|---|---|---|---|
| 16 | 2.8 / 21.3 | 2.9 / 4.0 | 2.9 / 3.0 | 2.5 / 2.9 | 2.4 / 12.9 | 2.4 / 11.6 |
| 64 | 3.0 / 4.1 | 3.1 / 4.3 | 2.9 / 3.0 | 2.6 / 3.0 | 2.6 / 10.9 | 2.4 / 2.4 |
| 256 | 4.0 / 4.9 | 4.1 / 5.0 | 3.3 / 3.3 | 3.0 / 3.4 | 3.1 / 3.5 | 2.6 / 3.0 |
| 1024 | 8.1 / 8.1 | 8.1 / 9.7 | 5.8 / 6.9 | 5.1 / 11.1 | 5.0 / 6.1 | 3.8 / 10.0 |
| 2048 | 14.1 / 14.4 | 14.3 / 15.1 | 9.4 / 9.0 | 7.7 / 8.6 | 7.7 / 12.9 | 5.4 / 6.5 |
| 8192 | 46.7 / 47.8 | 47.0 / 46.8 | 25.5 / 25.3 | 24.5 / 24.5 | 24.7 / 28.7 | 15.0 / 17.5 |

`torch.compile` isn't bitwise with native. The forward is at its time
(0.83x to 1.04x from 4k tokens; kernel time 0.13x to 1.05x at the RL token
counts). For a bf16 x (the embeddings) the backward is at or under its time
(at most 1.04x, at D = 4608 from 4k to 64k tokens). For an fp32 x it is
1.29x to 2.01x its time (but for the block mixes at 262144 tokens):
torch.compile returns x's gradient as one sum, while these kernels write
native's two terms and autograd adds them, one more `[T, D]` fp32 write and a
read-read-write pass: 28 bytes per element (x and dy read, two fp32 terms
written, then autograd's add) against torch.compile's 12. From 16k tokens the
backward runs at 80% to 96% of that floor at the bench's elementwise
bandwidth (the chain kernel at 80% to 93% of its 16 bytes, autograd's add at
its 12); at 100% of it the backward would still take 1.29x to 1.86x
torch.compile's time (but for the block mixes at 262144 tokens). The same
kernels returning one summed gradient (not bitwise once x has another use)
take 0.53x to 0.76x the time of the two terms. (At 262144 tokens
torch.compile's backward drops to 5% to 12% of the DRAM roofline in three of
the uses.)

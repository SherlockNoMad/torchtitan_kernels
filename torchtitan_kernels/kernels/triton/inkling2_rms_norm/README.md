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

- Forward: one program per block of rows. It adds each row's squares in the
  order of ATen's row sum, keeps the row's rstd for the backward, then writes
  the output from a second read of the rows (from L2).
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
  4096, 8191, 8192, 16384, 32771}, x contiguous, a slice of `[T, 3, D]` and a
  column slice of a padded `[T, D + 64]`, (x, weight) fp32 / bf16, bf16 /
  bf16 and fp32 / fp32, with and without another use of x created after the
  op, 2 seeds;
- D in {128, 132, 256, 512, 1000, 1024, 2048, 2052, 2304, 3072, 4096, 4608,
  5120, 7680, 8160, 8192, 12288, 16384} at T in {1, 2, 9, 16, 17, 129, 1000,
  4096, 20001} where covered;
- D = 2304 and 4608 at T in {65536, 116509, 131075, 262144}, where ATen
  splits the fp32 weight sum into row pieces for 32-bit indexing.

`tests/test_inkling2_rms_norm.py` checks each claim at the test cases (both
models' D, the three layouts, T = 1, 2, 129, 256, bf16 and fp32 weights) and
at 4096 tokens, that each input's gradient adds to its other uses'
gradients as native's does, and the weight's gradient under an fp32
`grad_dtype`.

## Performance

`python benchmarks/bench.py inkling2_rms_norm` on GB300 (every `MODEL_DIMS`
entry), microseconds at 16k tokens (another user's job shared the GPU for part of
the run, so these are indicative):

| Use | dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Inkling 2 2-small block mix | D = 4608 | 596.9 / 1293.0 | 95.0 / 223.4 | 94.8 / 339.7 |
| Inkling 2 2-small full-attention q/k/v | D = 4608 | 692.7 / 1372.5 | 94.5 / 217.6 | 96.8 / 340.6 |
| Inkling 2 2-small embeddings | D = 4608 | 725.0 / 1424.4 | 49.6 / 131.6 | 53.3 / 131.9 |
| Inkling 2 2-mini block mix | D = 2304 | 312.2 / 679.4 | 49.9 / 116.4 | 51.7 / 188.2 |
| Inkling 2 2-mini full-attention q/k/v | D = 2304 | 359.0 / 722.7 | 51.2 / 117.2 | 52.5 / 188.6 |
| Inkling 2 2-mini embeddings | D = 2304 | 376.6 / 745.7 | 34.9 / 75.4 | 31.3 / 68.1 |

Speedup over native = native time / triton time; time relative to
`torch.compile` = triton time / torch.compile time. Geomean over the 6 uses
(range):

| tokens | fwd vs native | bwd vs native | fwd vs compile | bwd vs compile |
|---|---|---|---|---|
| 4096 | 5.80x (3.93x to 10.33x) | 4.41x (3.26x to 7.58x) | 1.02x (0.96x to 1.11x) | 1.24x (0.93x to 1.46x) |
| 16384 | 8.20x (6.04x to 13.60x) | 5.41x (3.61x to 10.96x) | 1.01x (0.90x to 1.07x) | 1.33x (0.90x to 1.62x) |
| 65536 | 9.09x (6.54x to 15.50x) | 6.12x (3.84x to 14.66x) | 0.99x (0.89x to 1.04x) | 1.38x (0.84x to 1.73x) |
| 262144 | 9.41x (6.64x to 16.26x) | 6.35x (4.06x to 16.98x) | 0.99x (0.88x to 1.03x) | 0.51x (0.09x to 2.02x) |

`torch.compile` isn't bitwise with native. The forward is at its time
(0.88x to 1.11x). For a bf16 x (the embeddings) the backward is at or under
its time (at most 1.09x, at D = 4608 and 4k tokens). For an fp32 x it is
1.28x to 2.02x its time: torch.compile returns x's gradient as one sum, while
these kernels write native's two terms and autograd adds them, one more
`[T, D]` fp32 write and a read-read-write pass. The same kernels returning one
summed gradient (not bitwise once x has another use) take 0.53x to 0.76x the
time of the two terms. (At 262144 tokens torch.compile's backward drops to 5%
to 12% of the DRAM roofline in three of the uses.)

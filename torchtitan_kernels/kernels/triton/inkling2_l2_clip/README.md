# kernels/triton/inkling2_l2_clip

The `triton` backend of
[`interfaces.inkling2_l2_clip`](../../../interfaces/inkling2_l2_clip.py):
hand-written Triton kernels (`kernels.py`) for Inkling 2 attention's per-head
scale and L2 clip, `y = x.float() * scale.float()` (or `x.float()`),
`out = y * min(1, threshold / (norm(y) + 1e-6))` rounded once to x's dtype,
run as custom ops by a `TritonOp` (`__init__.py`, one op with a scale and one
without). It implements torchtitan's `inkling2_l2_clip` kernel override.

Native runs one ATen kernel per op in fp32: the casts, the scale's multiply,
`vector_norm` (ATen's row reduction), `+ eps`, `reciprocal`, `* threshold`,
`clamp`, the multiply and the cast, and keeps fp32 `[T, H, W]` copies for its
backward. Its backward runs each op's formula: the row sum of `g * y` (the
multiply's `sum_to_size` onto the clip factor), clamp's mask, reciprocal's and
`vector_norm`'s formulas (`y / norm`), their sum, the scale's multiply and its
sum over tokens. These kernels:

- Forward: one program per block of rows. It reads each row once, adds its
  squares in ATen's order, and writes the output and, when autograd records
  the call, the row's fp32 norm, which the backward reads (as
  `torch.compile`'s training kernel does). On few rows (up to 6144 at W =
  128, 49152 at W <= 32: an RL generator's decode and small prefill batches)
  a program takes half as many rows, so twice as many programs share a
  launch that doesn't fill the GPU.
- Backward without a scale (the keys): the same layout; it adds each row's
  `g * y` in ATen's order and writes x's gradient.
- Backward with a scale: one pass in the order of ATen's sum over dim 0 of
  the fp32 `[T, H * W]` products (`kernels/triton/column_sum_order.py`). Each
  program is one of ATen's CTAs and owns whole rows of a block of heads: per
  step it takes the tokens of its four accumulators, computes their rows'
  gradients, writes x's, and adds `g_y * xf` into the accumulators, so x and
  dy are read once. A small kernel adds the CTAs' sums (`combine`), per row
  piece when ATen splits the rows for 32-bit offsets.

`kernels.py`'s docstring spells out each rounding. The row sums follow
ATen's row reduction: at W = 128, 32 lanes of 4 adjacent values chained from
+0 and a halving tree over the lanes (`row_sum_order`'s `lane_chain` and
`lane_tree`); at W <= 32 one value per lane and a halving tree, at every row
count (checked on GB300 from 1 to 1.5M rows). Three details were found by
measurement: ATen's accumulators start at +0 (a sum of -0 products is +0),
clamp's backward masks on `r < 1` (a factor of exactly 1 passes no gradient
to it), and `threshold / t` is `reciprocal(t) * threshold`. `y / norm` is
`div.rn` bit for bit: its fast path with one reciprocal step per row and
packed (f32x2) quotient steps, and `div.rn` itself for any four elements
where an operand leaves the range in which the fast path is exact (zeros,
values below 2^-75, norms outside [2^-25, 2^25]); the unscaled backward
sets rows of norm 0 to native's +0 without the branch. The forward and the
unscaled backward read each row as two halves, which puts a row's halves in
one thread: ATen's halving tree adds those first, so the thread adds them
without a shuffle and spreads each row's own work over twice the values. No
op contracts into an fma, and denormals are kept. The launch shapes never
change the bits.

## Inputs

A contiguous bf16 or fp32 `x` `[T, H, W]` (T >= 1) with W = 128 or a power
of 2 up to 32, 16-byte aligned if fp32 without a scale (native then reduces
x itself), and `scale` None or a contiguous bf16 or fp32 `[H, W]`, on one CUDA
device: every Inkling 2 flavor's call sites (queries `[T, H, 128]` with
`q_scale`, relative states `[T, H, 16]` with `rel_scale`, keys `[T, 8, 128]`
without), debug flavors included, with FSDP's bf16 scales, autocast's fp32
ones, or fp32 compute. `kernels.covers` checks them; the interface raises
`ValueError` for other inputs.

A bf16 scale reaches autograd through an fp32 cast before the op
(`__init__.py`), as native's `scale.float()` does. The op takes the gradient
of that cast and reads the bf16 scale itself, detached, for its loads. The
backward stores the scale's gradient in fp32, and the cast's backward rounds
it to the same bf16 the kernels stored before. Autograd then reaches the
parameter through the same cast node as native. Bitwise per call holds either
way, but in the model the graph decides how the gradients of a scale used by
several calls add up. In Inkling 2 Mini's recurrent layers, under FSDP, the
kernels' gradients summed in another order and precision when the op took the
parameter directly. A call autograd won't record (inference: an RL
generator's forward) has no gradient to route, so it skips the cast and hands
the bf16 scale straight to the forward, which reads the same bf16 values
either way: one launch instead of two, the same bits.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding op by op, ATen's row-sum order, and its column-sum order for the scale's gradient |
| Batch invariant | yes | ATen gives each row the same lanes at every row count; only the scale's gradient sums over tokens, as native's does |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The sums' orders belong to ATen's reductions (the scale
gradient's also to the SM count); other torch builds or GPUs can change
them. Nothing checks the target at run time.

Checked bit for bit (NaNs in the same places) against native, forward and
backward (out, x's and scale's gradients), on the target:

- 18 token counts from 1 to 16384 (block edges and odd counts) on 10 shapes:
  each call site's (H = 48, 24, 8 at W = 128; H = 48, 24 at W = 16) and
  W = 4, 8, 16, 32 with 2 to 5 heads; bf16 x with a bf16, fp32 or no scale,
  fp32 x with an fp32 or no scale; rows on both sides of the threshold,
  -0 tangents.
- At 1, 2, 17 and 4096 tokens of each call site's shape: rows whose squares
  overflow, rows whose squares are denormal or 0, exact ties, mixed rows
  (tiny, partly -0, all 0), and random bf16 bit patterns (NaN, inf,
  denormals) in x and the scale.
- 65536 tokens of each call site's shape, 87400 and 200000 tokens of the
  2-small queries (2 and 4 row pieces), and 262144 tokens of the 2-mini
  queries, 2-small relative states and keys.
- The quotient's fast path against `div.rn` on 4.8e9 (y, norm) pairs with
  |y| <= norm across its range.
- torchtitan's Inkling 2 `debug-small` and `debug-mini`, in bf16 and fp32
  (SherlockNoMad/torchtitan#11): logits and every parameter's gradient are
  the same bits with and without the `inkling2_l2_clip` kernel override.

## Performance

`python benchmarks/bench.py inkling2_l2_clip` on GB300, microseconds, at
16k tokens:

| Call site | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|
| 2-small queries, H=48 W=128 | 832.2 / 2181.6 | 64.6 / 246.3 | 64.1 / 130.2 |
| 2-small relative states, H=48 W=16 | 156.7 / 371.5 | 14.8 / 36.5 | 14.8 / 32.3 |
| keys (both flavors), H=8 W=128 | 103.4 / 293.9 | 16.9 / 21.6 | 16.9 / 22.8 |
| 2-mini queries, H=24 W=128 | 426.7 / 1128.6 | 35.8 / 125.4 | 35.9 / 81.4 |
| 2-mini relative states, H=24 W=16 | 86.5 / 200.8 | 10.7 / 25.1 | 10.7 / 23.0 |

At 4k, 16k, 64k and 256k tokens (20 cases per direction):
- forward: 4.3x to 20.7x native's speed (geomean 10.5x), and 0.96x to
  1.10x `torch.compile`'s time (geomean 1.01x; the cases above 1.00x are
  within 1.2 us). Both read x and write the output once, at 79% to 90% of
  DRAM bandwidth at 256k tokens (a plain elementwise kernel reaches 88%).
  The bench times a forward without autograd, where neither writes the
  norms.
- backward: 5.1x to 21.8x native's speed (geomean 13.4x), and 0.44x to
  1.13x `torch.compile`'s time (geomean 0.73x; the 1.13x is the 2-mini
  relative states at 4k, 16.7 vs 14.8 us, one of the bench timer's ~2 us
  steps). With a scale, `torch.compile` writes fp32 `g_y` and reads it back
  with x for the scale's gradient; these kernels read x and dy once. The
  keys' backward (no scale) is 1.02x to 1.06x from 16k tokens: both read
  and write the same bytes, and the exact `y / norm` costs more
  instructions than Inductor's approximate division.

An RL generator's forward (`--regime rl`: inference mode, few tokens), as
CUPTI kernel time per call, triton / `torch.compile`, microseconds:

| Call site | 16 | 64 | 256 | 1k | 2k | 8k |
|---|---|---|---|---|---|---|
| 2-small queries | 2.1 / 2.1 | 2.3 / 3.2 | 3.1 / 7.9 | 6.1 / 7.6 | 9.8 / 9.8 | 31.3 / 31.4 |
| 2-small relative states | 1.9 / 2.1 | 2.0 / 2.1 | 2.2 / 7.8 | 2.6 / 2.6 | 3.2 / 3.1 | 6.3 / 6.2 |
| keys (both flavors) | 1.9 / 2.4 | 2.0 / 2.0 | 2.2 / 2.6 | 2.8 / 5.7 | 3.4 / 9.8 | 7.3 / 7.6 |
| 2-mini queries | 2.0 / 2.0 | 2.2 / 2.8 | 2.6 / 4.7 | 4.2 / 4.6 | 6.1 / 7.6 | 17.0 / 20.1 |
| 2-mini relative states | 1.9 / 2.0 | 1.9 / 2.3 | 2.0 / 4.7 | 2.4 / 2.3 | 2.6 / 2.6 | 4.1 / 4.0 |

Without autograd the scaled calls launch one kernel, as `torch.compile`
does (the fp32 cast of a bf16 scale only runs when autograd records the
call), and on few rows the forward's programs take half as many rows. The
cells above `torch.compile`'s time are within 0.11 us. Over 100
back-to-back calls in one CUDA graph (L2 warm after the first call) the
forward takes 0.24x to 1.02x `torch.compile`'s time per call, except the
2-small relative states at 8k tokens, 1.10x (4.7 vs 4.3 us).

# kernels/triton/layer_norm

The `triton` backend of
[`interfaces.layer_norm`](../../../interfaces/layer_norm.py): hand-written
Triton kernels (`kernels.py`) for `F.layer_norm` over the last dim, with a
weight and bias or without, run as custom ops by a `TritonOp`
(`__init__.py`).

Native runs ATen's vectorized LayerNorm: the forward and the input gradient
per row, and the weight and bias gradients in `GammaBetaBackward`'s order,
fp32 sums over every row: each thread of one CTA adds its rows of a column
in order and the threads add by a halving tree, or, from 65537 rows with few
columns, each of many CTAs adds its rows into fp32 partials that ATen's sum
over dim 0 adds. The kernels:

- Forward: a few rows per program. ATen's Welford mean and variance in its
  order (`kernels/triton/layernorm_order.py`), on tiles that put ATen's
  threads on registers and lanes so its combine tree needs few shuffles
  (short rows keep only the threads that hold values), then the output in a
  plain coalesced layout. Writes each row's mean and rstd, which the custom
  op saves with `x` and the weight.
- Forward of few rows (RL token counts: up to 2048 rows of 512 < D <= 2048
  with a weight, 1024 for D 1028 to 1280; up to 256 rows of 2048 < D <=
  4096 without, Flux's last layer): a kernel of its own with the same
  order, one row per program of 2 warps (4 without a weight; 2 rows per
  one-warp program from 1025 rows at D <= 1024). It loads `x`, the weight
  and the bias together on the statistics' tiles and computes the output
  from those registers, so the launch waits on one round of loads (the
  general kernel reads the weight and bias, and `x` again, after the
  statistics), and a partial last chunk is a whole chunk's tile, masked,
  so its states never move between lanes or warps. CUPTI kernel time
  after an L2 flush on GB300 (the general kernel, this one, torch.compile):
  D = 768 at 16 rows 3.9, 2.3, 2.3 us; D = 1152 at 16 rows 3.6, 2.4, 2.5
  us; D = 1536 at 16 rows 6.7, 2.4, 2.5 us and at 2048 rows 7.3, 5.4,
  6.7 us. From 2049 rows (1025 at D 1028 to 1280) the general kernel
  takes less time in 100 calls in one CUDA graph, so it runs there.
- Forward at D = 128 (Kimi K3.1's indexer key norm, Qwen3.8's debug
  vision): a kernel of its own, one warp per program, each lane's part one
  asm block from its 16-byte loads to its stores. A row takes 4 lanes (8
  rows per program), or 8 lanes (4 rows) up to 8192 rows, where the launch
  waits on a lane's chain more than on instructions per row. Lane j holds
  ATen's threads `8 i + 2 j + e` (or `16 i + 2 j + e`): each pair of threads
  (e = 0, 1) runs Welford's update as packed f32x2 ops, the combine tree's
  levels by i add in registers, by j by butterfly shuffles (both lanes of a
  pair combine in the same order), and level 1 in registers; the output
  comes from the loaded values (`x - mean` as `sub.f32.bf16`), and the
  weight and bias load with `x`, so a launch after an L2 flush waits on one
  round of loads. About 60% of the general kernel's instructions per row
  (362 against 605 per warp of 8 rows), which bound it from 64k rows and
  after GEMMs, when clocks drop. It takes 16-byte aligned rows, weight and
  bias (else the general kernel runs), and launches as the compiled kernel
  after the first call, without `JITFunction.run`'s per-call specialization
  (about 20 us less host time).
- Input gradient: a few rows per program, ATen's two row sums
  (`layernorm_order`), then `dx`; rows over 512 values go one at a time,
  keeping the row's `dy * weight` and `x - mean` in registers from the sums
  to `dx`. With the partials, program b is ATen's CTA b: it takes that
  CTA's rows one at a time, in order, and adds its partials as it goes, so
  `g` and `x` are read once. These CTAs are few (910 at D = 1152, 2 warps
  each), so the rows' loads are pipelined a few rows ahead, and a partial
  last chunk (D = 1152: 32 of the 128 threads hold values) is a piece of
  its own on only the thread repeats that hold them.
- Weight and bias gradients with one CTA: the first programs of the input
  gradient's launch, one per block of columns and per ATen thread, adding
  the thread's rows in order (pipelined), so these long chains overlap the
  input gradient and read `g` and `x` mostly from L2; then the halving tree
  in a small kernel. For D 32 or 64 from 16385 rows, where each thread's
  chain of over 512 rows would take longest, the input gradient's programs
  (only the threads that hold values; the others' +0 sums added as ATen's
  tree does) also write each 8 rows' `g * (x - mean)`, a column's 8 values
  together, and their rstd (16 MB at 64k rows, D = 64), and a launch of
  their own adds them: a program per ATen thread, block of columns and
  gradient, so a chain step is one vector load and 8 fmas. The tree's
  launch is a programmatic dependent launch of it: it starts at once and
  waits for the chains to end (`gdc_wait`). With the partials, their sum
  over dim 0 in ATen's order (`kernels/triton/column_sum_order.py`).

Every op rounds as native's does (no fma contraction besides ATen's own,
libdevice's rsqrt without flushing denormals). The launch shapes never change
the bits.

## Inputs

bf16 `x` `[..., D]`, 2-D or 3-D with unit stride along D (Kimi K2.7's
projector passes `[T / 4, 4, D]`, Flux's last layer a slice of its joint
stream), `normalized_shape == (D,)`, D a multiple of 4 up to 8192, `x`
8-byte aligned in its storage if contiguous (else ATen's LayerNorm takes
another path), and bf16 contiguous aligned `weight` and `bias` `[D]`, or
both None. The output gradient is read as autograd passes it, made
contiguous. `kernels.covers` checks the inputs, and the backend raises
`ValueError` on others.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | ATen's LayerNorm order (forward and input gradient), its weight and bias gradients' order, and native's rounding op by op |
| Batch invariant | yes, as native | each row's norm runs in an order fixed by D |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The orders belong to ATen's kernels (read from their source
and SASS), the weight gradients' to the SM count too. Other torch builds or
GPUs can change them. Nothing checks the target at run time.

Verified bitwise against native on that target (the output and all three
gradients): D in {4, 8, 12, 60, 64, 128, 132, 200, 252, 256, 260, 384, 508,
512, 516, 768, 1024, 1028, 1152, 1536, 2052, 2400, 3072, 4100, 5000, 8188,
8192} at 1, 3, 63, 64, 100, 128, 200, 256 and 1000 rows, and D in {64, 128,
256, 768, 1024, 1152, 1536, 2400, 2432, 3072} at 65536, 65537, 100000 and
262144 rows (the partials from 65537 rows below D = 2432), with and without
a weight, contiguous and sliced `x`, normal inputs and inputs offset by 50
and scaled by 1e4; and D in {32, 64, 128, 192, 256, 384, 512, 640, 768,
1024, 1152, 1280, 1536, 2048, 2304} at 65537, 70001, 131072, 262147 and
416952 rows (with a weight; also Kimi's `[T / 4, 4, D]` projector view and
subnormal output gradients), in default and deterministic mode. The D = 128
forward also on every bf16 value of `x` (Inf and NaN too, bit for bit), of
the weight and of the bias, on rows of subnormal, constant, signed zero and
1e37-scale values, at 1 to 65537 rows, with and without a weight, and on
strided, sliced and 8-byte aligned `x`. The few-rows forward (its output,
mean and rstd) also on each of its launch shapes at D in {768, 1024, 1152,
1536, 3072} at 1 to 9000 rows (every count to 64, then every 97th and each
side of the launch switches) and D in {516, 640, 1028, 1280, 1792, 2048,
2052, 4096} at up to 8193 rows, with and without a weight, normal and
offset and scaled inputs, contiguous 2-D and 3-D, sliced and row-strided
`x`. `tests/test_layer_norm.py` checks each claim at every
call site's dims, every call site at 4096 tokens, and each of the weight
gradients' row-count regimes.

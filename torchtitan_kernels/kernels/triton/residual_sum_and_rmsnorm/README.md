# kernels/triton/residual_sum_and_rmsnorm

The `triton` backend of
[`interfaces.residual_sum_and_rmsnorm`](../../../interfaces/residual_sum_and_rmsnorm.py):
hand-written Triton kernels (`kernels.py`) for the residual sum and RMSNorm
that Llama 3, Qwen3, DeepSeek-V3, Kimi K2.7 and gpt-oss run before every
feed-forward, `h = residual + delta` and `rms_norm(h, weight)`, run as custom
ops by a `TritonOp` (`__init__.py`).

Native runs the sum as ATen's bf16 add, then `F.rms_norm` with the bf16
weight: on sm_90 and newer, torch's native CuTe-DSL fused RMSNorm
(`torch._native`). Its backward runs that kernel's input and weight
gradients (a persistent grid that leaves one fp32 partial per program, then
a kernel that sums the partials), and autograd adds the input gradient to
`h`'s gradient. These kernels do it in one pass per direction:

- Forward: one program per row writes `h`, the output and the row's `rstd`,
  which the custom op saves with `h` and the weight. Up to 8192 rows, and at
  D = 16384 at any row count, it rereads `h` and the weight from cache for
  the output instead of holding them: fewer registers, more rows in flight.
  At D = 16384 holding them spills registers, and the kernel then loses 10%
  when the SM clock drops, as it does right after a training step's GEMMs.
- Backward: the fused kernel's persistent grid, one program per weight
  partial. Program `b` visits rows `b`, `b + programs`, ... in order, writes
  each row's input gradient plus `h`'s gradient (the gradient of both
  `residual` and `delta`), and keeps its weight partial in registers. The
  partials' sum is `rmsnorm_order.reduce_rows_kernel`, which casts it to
  bf16. Each row's sum over its warps is one exchange through shared memory
  (every thread adds the warps' sums in the halving tree's order) instead of
  one per halving step. Past D = 5120 each row starts the L2 prefetch of the
  program's next row (one bulk prefetch per tensor, no registers) and loads
  `h`'s gradient only after its fma chain.

Native's add and norm read and write 10 bytes per element forward and 12
backward; these kernels move 8 each way.

The order is the fused kernel's, from `kernels/triton/rmsnorm_order.py`
(16-byte vectors, its lanes per row, a per-lane fma chain, halving trees,
`rsqrt.approx.ftz(div.rn(sum, D) + eps)`). Two rules are this op's:

- The input gradient `(dy * w - xh * mean) * rstd` contracts one multiply
  into the subtraction, and which one depends on the compiled kernel. With up
  to 3 vectors per lane (D <= 3072) the fused kernel keeps `dy * w` in
  registers across the row sum and folds `xh * mean`. From 4 vectors per lane
  (a 64-byte fragment per thread, a partial vector counted whole: D > 3072)
  it folds `dy * w` instead (exact for bf16), so `xh * mean` rounds on its
  own. From D = 4096 its launch config reloads `dy` from shared memory after
  the row sum; between 3072 and 4096 that config counts the row's bytes per
  thread rounded down (48 at D = 3080) and does not reload `dy`, yet the
  compiled kernel folds `dy * w` all the same. Without the weight's gradient
  (a frozen weight) the fused kernel holds no partial and folds `dy * w`
  only where its config reloads `dy`: between 3072 and 4096 it folds
  `xh * mean`, as below 3072. The op tells the backward whether the weight
  requires grad, which sets native's output mask in a training step.
- The weight partials depend on the SM count: `min(T, 16, 8, 4 or 2 x SMs)`
  programs at D <= 256, <= 1024, <= 2048 and wider (`weight_grad_programs`),
  each adding `fma(dy, xh, acc)` over its rows from +0. Rows up to 512 wide
  share the fused kernel's 128-thread tiles (128 / lanes rows: 16 at
  D <= 64 down to 2 at D <= 512): program `b` walks tiles `b`,
  `b + programs`, ..., each row slot of a tile keeps its own sum, and the
  slots add in order into the program's partial.

`kernels.py`'s docstring spells out each rounding. The launch shapes (warps,
pipelining stages) never change the bits.

## Inputs

Contiguous bf16 `residual_TD` and `delta_TD` `[T, D]` with T >= 1, and a
contiguous bf16 `weight_D` `[D]`, with D a multiple of 8 up to 16384: every
model's D (1024 to 16384) at any token count. `eps` is a runtime argument.
`kernels.covers` checks these, and the op raises `ValueError` on any other
input.

On an output gradient that isn't 16-byte aligned (autograd allocates it
aligned) the backward runs native's ops (`aten._fused_rms_norm_backward`,
then the add) instead of the kernels: native's RMSNorm backward runs ATen's
own kernel there, in another order, below 2^24 elements.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | ATen's add, the fused RMSNorm's order forward and backward, and its weight-gradient partials |
| Batch invariant | yes | each row is computed alone; only the weight gradient sums over rows, as native's does |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132,
nvidia-cutlass-dsl 4.8.1 and Triton 3.9.0. The order belongs to torch's fused
RMSNorm, the compiler it is built with and, for the weight gradient, the SM
count. Other builds or GPUs can change it. Nothing checks the target at run
time.

Native runs the fused CuTe-DSL kernels (forward, backward, partial sum) at
every model's D, at 2 and 4096 tokens and past 2^31 elements (checked with
the profiler).

Verified bitwise against native on that target (`h`, the output, the
residual's and delta's gradients, and the weight's):
- every model's D (1024, 2048, 2560, 2880, 3072, 4096, 5120, 7168, 8192,
  16384) at T in {1, 2, 3, 7, 17, 31, 32, 33, 64, 129, 255, 256, 303, 304,
  305, 607, 608, 609, 1000, 1215, 1216, 1217, 2048, 4096, 9999, 16384,
  65536}: weight-partial counts below, at and past the grid's size (304,
  608 and 1216 programs), both layouts of their sum, and both forward
  modes. Two seeds up
  to 4096 rows, normal values and rows spread over 80 octaves with weights
  over 12, at `eps` 1e-5 and 1e-6: 2040 runs;
- every model's D at T in {129, 4096} with `eps` 0, 1e-12 and 0.1;
- past 2^31 elements: D = 16384, 8192, 7168, 4096, 2880 and 1024 at
  131073, 262145, 299594, 524289, 745655 and 2097153 rows;
- D = 8, 16, 24, 40, 64, 72, 104, 120, 128, 136, 200, 256, 264, 320, 384,
  448, 504, 512 and 520 at T in {1, 7, 129, 1000, 4096, 9999}, and D = 8,
  64, 128, 136, 256, 264 and 512 at T in {40000, 131071} (several tiles per
  program); every multiple of 8 in (3072, 4096) at T in {4096, 9999}; normal
  values and spread rows;
- a frozen weight at every multiple of 8 up to 16384, at T = 4096, normal
  values and spread rows.

`tests/test_residual_sum_and_rmsnorm.py` checks each claim at the test cases
(2, 129 and 256 tokens: one row per program) and every model at 4096 tokens
(several rows per program), rows whose sum of squares overflows, underflows
or is 0, a weight that takes no gradient (native compiles its backward
without the partials) at D = 2048, 3072, 3080, 3584, 4088, 4096 and 8192,
D = 3080, 3584 and 4088 (4 vectors per lane below 4096), D = 64, 128, 200
and 512 (tiles of several rows), and an output gradient at 2-, 4-, 8- and
16-byte offsets, also with a frozen weight at D = 3584 and 4096 below and
from 2^24 elements.

## Performance

`python benchmarks/bench.py residual_sum_and_rmsnorm` on GB300,
microseconds at 16k tokens:

| Models | D | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3 0.6B | 1024 | 31.2 / 46.3 | 27.1 / 42.6 | 27.1 / 33.3 |
| Llama 3 1B (+5) | 2048 | 58.3 / 82.4 | 45.6 / 66.2 | 45.9 / 52.8 |
| Qwen3 4B | 2560 | 72.8 / 110.0 | 55.8 / 87.3 | 55.8 / 61.0 |
| gpt-oss 20b (+1) | 2880 | 80.4 / 117.5 | 61.6 / 92.6 | 62.1 / 67.2 |
| Llama 3 3B | 3072 | 84.0 / 120.3 | 65.0 / 92.7 | 66.1 / 71.0 |
| Llama 3 8B (+2) | 4096 | 105.0 / 159.0 | 84.5 / 110.3 | 83.7 / 90.4 |
| Qwen3 14B (+2) | 5120 | 129.6 / 180.7 | 102.9 / 154.1 | 103.0 / 111.7 |
| DeepSeek-V3 671B (+1) | 7168 | 176.6 / 223.5 | 140.0 / 185.8 | 139.8 / 145.4 |
| Llama 3 70B | 8192 | 195.6 / 246.9 | 159.4 / 195.1 | 158.2 / 164.4 |
| Llama 3 405B | 16384 | 387.5 / 500.1 | 311.2 / 597.4 | 314.8 / 319.3 |

Over every model, forward at 4k to 256k tokens and backward at 4k to 64k:
- forward: 1.15x to 1.39x native's speed (geomean 1.25x), and 0.99x
  `torch.compile`'s time (geomean; 0.85x to 1.07x, the slowest D = 3072 at
  4k tokens, 23.0 against 21.5 us). Both run at about 90% of the DRAM
  roofline from 64k tokens. Native's add and norm move 10 bytes per element
  and these kernels 8: at equal bandwidth, 1.25x native's speed;
- backward: 1.22x to 1.93x native's speed (geomean 1.57x), and 0.78x
  `torch.compile`'s time (geomean; 0.53x to 0.92x).

bench.py times an idle GPU at full clock. In a training step the forward
runs right after GEMMs, with the SM clock lowered under the GPU's power
cap; after ~30 ms of bf16 GEMMs, Llama 3 405B's forward (D = 16384) took
1.10x its idle time from 12k tokens when it held `h` and the weight in
registers (255 registers with spills, two programs per SM), and rereading
them (128 registers, four programs per SM) keeps its idle time: 315 against
351 us at 16k tokens, 0.90x to 0.93x from 12k to 64k tokens. On an idle GPU
rereading takes 1.00x to 1.02x the time of holding them. In the Llama 3 405B
training step (`benchmarks/e2e`, `llama3_405b`) the forward went from 453 to
432 us per call and its recompute from 415 to 406 us. At D up to 15360
holding them doesn't spill. Rereading there gains at most 1% after GEMMs (6%
at D = 2880, which loses up to 3% next to a copy) and loses up to 3% on an
idle GPU, so past 8192 rows those widths keep holding them.

The backward's grid is native's weight-gradient grid (2 to 8 programs per
SM). Up to D = 5120 each program keeps rows in flight with Triton's
software pipelining (3 or 4 stages by D); up to D = 3072 the weight stays in
registers across rows, and narrow rows run their lanes on 1 or 2 warps.
Past D = 5120 the pipelined rows' shared memory leaves one program of four
warps per SM (D = 7168: 209 KB for 4 stages), so the backward runs one stage
and each row instead starts the L2 prefetch of the program's next row
(`cp.async.bulk.prefetch`, one per tensor, issued by one thread): two
programs per SM, each row's loads L2 hits. At D = 16384 a program's 255
registers (its fp32 weight partial takes 64) leave one program of 8 warps
per SM in two waves of the grid, and the prefetch is what keeps DRAM busy
while a program reduces a row. Up to 32k rows the pipelined loads read with
`evict_first` (up to 5% faster at 4k and 16k rows, 1-3% slower at 64k).

Right after ~30 ms of bf16 GEMMs (the SM clock lowered under the power cap,
as in a training step), against the backward before these changes, on one
GB300 (A/B/A): 0.73x to 0.74x its time at D = 7168, 0.83x at 8192 and
0.80x to 0.86x at 16384 from 4k to 64k tokens, and 0.89x to 1.00x from
D = 1024 to 5120; on an idle GPU (bench.py) 0.83x to 0.92x, 0.85x to 0.90x
and 0.84x to 0.85x, and 0.91x to 1.00x. In the DeepSeek-V3 training step (`benchmarks/e2e`,
`deepseek_v3_671b_dist_moe_mxfp8_pp_first`: D = 7168, 4096 tokens per call,
60 calls, the same GPU for both runs) the backward kernel went from 45.1 to
35.6 us per call and the partials' sum from 5.8 to 4.7 us (native's fused
backward: 33.8 and 3.9 us, plus its separate add), with the step's
gradients still bitwise with native's.

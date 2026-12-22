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
  bf16.

Native's add and norm read and write 10 bytes per element forward and 12
backward; these kernels move 8 each way.

The order is the fused kernel's, from `kernels/triton/rmsnorm_order.py`
(16-byte vectors, its lanes per row, a per-lane fma chain, halving trees,
`rsqrt.approx.ftz(div.rn(sum, D) + eps)`). Two rules are this op's:

- The input gradient `(dy * w - xh * mean) * rstd` contracts one multiply
  into the subtraction, and which one depends on the compiled kernel. Up to
  D = 3072 the fused kernel keeps `dy * w` in registers across the row sum
  and folds `xh * mean`. From D = 4096 (64 bytes of the row per thread) it
  reloads `dy` from shared memory and folds `dy * w` instead (exact for bf16),
  so `xh * mean` rounds on its own.
- The weight partials depend on the SM count: `min(T, 8, 4 or 2 x SMs)`
  programs at D <= 1024, <= 2048 and wider (`weight_grad_programs`), each
  adding `fma(dy, xh, acc)` over its rows from +0.

`kernels.py`'s docstring spells out each rounding. The launch shapes (warps,
pipelining stages) never change the bits.

## Inputs

Contiguous bf16 `residual_TD` and `delta_TD` `[T, D]` with T >= 1, and a
contiguous bf16 `weight_D` `[D]`, with D a multiple of 8 up to 16384: every
model's D (1024 to 16384) at any token count. `eps` is a runtime argument.
`kernels.covers` checks these, and the op raises `ValueError` on any other
input. It never runs native.

The backward matches native for an output gradient that is 16-byte aligned,
as autograd allocates it. Native's RMSNorm backward takes another path for an
unaligned gradient under 2^24 elements.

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
  131073, 262145, 299594, 524289, 745655 and 2097153 rows.

`tests/test_residual_sum_and_rmsnorm.py` checks each claim at the test cases
(2, 129 and 256 tokens: one row per program) and every model at 4096 tokens
(several rows per program), rows whose sum of squares overflows, underflows
or is 0, and a weight that takes no gradient (native compiles its backward
without the partials).

## Performance

`python benchmarks/bench.py residual_sum_and_rmsnorm` on GB300,
microseconds at 16k tokens:

| Models | D | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3 0.6B | 1024 | 31.2 / 47.5 | 27.1 / 43.8 | 27.1 / 33.4 |
| Llama 3 1B (+5) | 2048 | 58.6 / 83.6 | 45.6 / 66.8 | 47.4 / 53.7 |
| Qwen3 4B | 2560 | 73.2 / 109.8 | 55.8 / 86.7 | 55.8 / 63.8 |
| gpt-oss 20b (+1) | 2880 | 80.4 / 118.1 | 62.0 / 92.9 | 62.2 / 69.1 |
| Llama 3 3B | 3072 | 84.4 / 121.0 | 65.3 / 93.5 | 66.0 / 73.6 |
| Llama 3 8B (+2) | 4096 | 105.3 / 159.6 | 85.0 / 110.4 | 84.4 / 92.6 |
| Qwen3 14B (+2) | 5120 | 129.5 / 181.8 | 102.9 / 155.0 | 102.9 / 113.1 |
| DeepSeek-V3 671B (+1) | 7168 | 176.6 / 224.1 | 139.9 / 186.7 | 139.8 / 163.2 |
| Llama 3 70B | 8192 | 196.9 / 248.1 | 160.2 / 195.3 | 158.9 / 185.7 |
| Llama 3 405B | 16384 | 387.0 / 497.5 | 311.8 / 593.3 | 316.4 / 379.5 |

Over every model at 4k to 256k tokens:
- forward: 1.15x to 1.39x native's speed (geomean 1.25x), and 0.99x
  `torch.compile`'s time (geomean; 0.85x to 1.07x, the slowest D = 3072 at
  4k tokens, 23.0 against 21.5 us). Both run at about 90% of the DRAM
  roofline from 64k tokens. Native's add and norm move 10 bytes per element
  and these kernels 8: at equal bandwidth, 1.25x native's speed;
- backward: 1.14x to 1.97x native's speed (geomean 1.55x), and 0.65x
  `torch.compile`'s time (geomean; 0.82x without the seven cases where
  `torch.compile` takes 24 to 134 ms, D >= 5120 at 256k tokens; at most
  0.97x).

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
SM), so each program keeps rows in flight with Triton's software pipelining
(1 to 4 stages by D); up to D = 3072 the weight stays in registers across
rows, and narrow rows run their lanes on 1 or 2 warps.

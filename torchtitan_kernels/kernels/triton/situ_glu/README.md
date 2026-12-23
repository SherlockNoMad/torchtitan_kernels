# kernels/triton/situ_glu

The `triton` backend of
[`interfaces.situ_glu`](../../../interfaces/situ_glu.py): hand-written Triton
kernels (`kernels.py`) for Kimi's SiTU-GLU, `beta * tanh(g / beta) *
sigmoid(g) * linear_beta * tanh(u / linear_beta)` in fp32 on `w13`'s output
`gate_up_T2F` `[T, 2, F]`, forward and backward, bitwise with native, for
`beta = 4.0` with `linear_beta = 25.0` (every flavor) or None.

Native runs two divisions by a Python scalar, ATen's fp32 `tanh` twice
(CUDA's `tanhf`), its sigmoid and four multiplies; its backward, ATen's tanh
and sigmoid backward and the other ops' gradients. The `inductor_triton` kernels fuse each way into one kernel but
compute one element per instruction, with libdevice's scalar `tanhf`, `expf`
and an IEEE reciprocal whose range check and slow-path branch run per
element: they are bound by instruction issue, not memory (42% of the DRAM
roofline forward, 56% backward, at 64k tokens).

These kernels compute the same operations two elements per instruction:

- **Pairs:** each thread loads 16-byte vectors of bf16 pairs as int32 words;
  one block of inline PTX computes all its words with packed fp32 arithmetic
  (`fma/mul/add.rn.f32x2`, sm_100+, bitwise two scalar operations); only the
  `ex2.approx` and `rcp.approx` steps (three each per element) and the
  per-element selects are scalar.
- **`tanhf`:** libdevice's `__nv_tanhf` steps on pairs: `1 - 2 /
  (2^(2 log2(e) |x|) + 1)` with `ex2.approx`/`rcp.approx` and the sign of
  `x`, and the degree-9 polynomial below `|x| = 0.6`, one selected per
  element. libdevice's select of 1 from `|x| >= 9.0109` is left out: the
  exponential branch already gives 1 there (checked on all 2^32 fp32 `x`).
- **Sigmoid:** libdevice's `expf` steps and `div.rn`'s fast path
  (`exact_div`), negated (`-s`), and every product that takes `s` or `b =
  4 t1` takes `-s` or `-b` instead: exact negations, so the same bits. If any
  gate of a thread's block is `|g| >= 87` or NaN, the whole block takes the
  full path (`expf` with `.sat`, `rcp.rn`), behind one branch per thread, as
  in `swiglu`.
- **Tiles:** a program takes `rows x cols` words of the `[T, F / 2]` word
  grid (`cols` the largest power of two up to 256 that divides `F / 2`) on a
  2D grid (row blocks, column blocks; past 65535 column blocks the rest go to
  z), so no index is divided; int64 offsets (any size, past 2^31 elements).
  Launch shapes by words per call: 1 word per thread in 4-warp programs up to
  2^17 words, 2 up to 2^19, 4 words in 2-warp programs up to 2^23, 8 up to
  2^24, then 16 words in 1-warp programs; the backward the same up to 2^22,
  then 8 words in 1-warp programs. Tuned on GB300; they don't change the
  bits.
- **Saved tensors and launch:** a `TritonOp` (`__init__.py`) runs the kernels
  as custom ops; the backward recomputes everything from `gate_up_T2F`, the
  only tensor it keeps. A call launches the compiled kernel directly,
  without `JITFunction.run`'s per-call argument specialization (host time
  below).

The forward's fast path is 36 SASS instructions per element (25.5 without
`linear_beta`), the backward's 48.5 (35.5).

## Inputs

A contiguous bf16 CUDA `gate_up_T2F` `[T, 2, F]`, any T (0 and 1 included)
and any F, with `beta = 4.0` and `linear_beta` 25.0 or None (Python floats).
An odd F (no model's) runs as F + 1, zero-padded and sliced back; a tensor
that starts off a 16-byte boundary is copied first. Output gradients of any
strides (made contiguous). `kernels.covers` checks the call; the interface's
`triton` backend runs native for any other call (other dtypes, layouts,
scalars, ints), which is bitwise with itself. `offsets` is never read, as in
native and torchtitan's region: every row is computed, padding included.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | elementwise, no atomics |
| Bitwise with native | yes, output and gradient | libdevice's `tanhf` and `expf` steps, the sigmoid's division rounded as `div.rn`, ATen's division by a Python scalar as a multiply by its fp32 reciprocal, ATen's tanh backward `a * fma(-y, y, 1)` (nvcc's contraction) and sigmoid backward `(a * (1 - y)) * y`, in eager autograd's order |
| Batch invariant | yes | elementwise: each token is computed alone |

Native's operations, as these kernels copy them (fp32, `g`, `u` and the output
gradient `d` upcast from bf16): `t1 = tanhf(g * 0.25)`, `b = t1 * 4`, `s =
div.rn(1, 1 + expf(-g))`, `c = b * s`, `t2 = tanhf(u * fp32(1 / 25))`, `e =
t2 * 25`, `out = bf16(c * e)`; backward `gc = d * e`, `grad_u = bf16(((d *
c) * 25) * fma(-t2, t2, 1) * fp32(1 / 25))`, `grad_g = bf16(((gc * b) * (1 -
s)) * s + (((gc * s) * 4) * fma(-t1, t1, 1)) * 0.25)`. Without
`linear_beta`, `e = u` and `grad_u = bf16(d * c)`.

`fma(-t, t, 1)` takes `-t` from a packed multiply: `fma(t, t, -1)` is its
negation except at `|t| = 1`, where both are `+0`, and that zero's sign
reaches the gradients (with `fma(t, t, -1)`, 24% of the gate gradients over every bf16 gate came
out as zeros of the other sign).

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Nothing checks the target at run time.

Verified on that target against native, every bit compared:

- `tanhf`: the kernels' `tanhf` of every `g / 4` and `u * fp32(1 / 25)` (bf16
  `g`, `u`) against `torch.tanh`, and, without the select of 1, on all 2^32
  fp32 inputs (NaN payloads aside);
- forward: every (gate, up) pair (2^32), with `linear_beta` 25 and None;
  the sigmoid's fast path alone on every gate with `|g| < 87` (34140) against
  every up;
- backward: every (output gradient, gate) pair (2^32) at 7 ups (1, -2.5,
  15.0625, 300, 2^-7, -0, 7) and every (output gradient, up) pair (2^32) at
  8 gates (1, -3.5, 0.5, 2.40625, -0, 100, -88, NaN: fast and full path),
  with `linear_beta` 25 (and at 2 ups and the 8 gates with None); 2^32
  random-bit (gradient, gate, up) triples with each;
- every model F at T = 1, 2, 3, 7, 16, 64, 127, 255, 1000, 1009, 4097, 4099,
  8192, 65521 and 65536, rows past `offsets[-1]` filled with random bits
  (NaNs, infinities), all 22^3 triples of special values (zeros,
  subnormals, infinities, NaN, the largest finite, the branch thresholds),
  and one call of 2.2e9 output elements (past 2^31; 4.4e9 input elements).

`tests/test_situ_glu.py` checks each property at the test cases and every
model at 4096 tokens, every bf16 gate and every bf16 up in order and
shuffled at token counts that run each launch shape (against random-bit,
normal, tiny and huge other halves and gradients), the fast path on every
gate it takes, both sides of each launch shape's limit, partial tiles, odd
and other hidden dims (past 65535 column blocks), misaligned inputs and
strided output gradients, offsets, the native fallback, what the backward
saves, and the custom ops (`opcheck`).

## Performance

GB300, microseconds, A/B/A on one GPU: `inductor_triton` (A), these kernels
(B), `inductor_triton` again (A'); the ratio is B over the mean of A and A'.

**Training, after an L2 flush** (bench's `gpu_us`: CUDA-graph replays, L2
flushed before each, trimmed mean of 30; `torch.compile` from a run of
`benchmarks/bench.py` on main, best of three compiles):

| F | T | pass | inductor_triton (A) | triton (B) | inductor_triton (A') | B / mean(A, A') | torch.compile |
|---|---|---|---|---|---|---|---|
| 33792 (Kimi dense) | 4096 | fwd | 255.1 | 181.4 | 255.5 | 0.71 | 240.3 |
| 33792 (Kimi dense) | 4096 | bwd | 323.8 | 252.0 | 323.3 | 0.78 | 318.4 |
| 33792 (Kimi dense) | 16384 | fwd | 998.1 | 704.2 | 997.8 | 0.71 | 937.0 |
| 33792 (Kimi dense) | 16384 | bwd | 1268.7 | 990.8 | 1268.4 | 0.78 | 1250.7 |
| 33792 (Kimi dense) | 65536 | fwd | 3966.1 | 2757.7 | 3964.4 | 0.70 | 3926.6 |
| 33792 (Kimi dense) | 65536 | bwd | 5044.4 | 3843.3 | 5044.5 | 0.76 | 5025.9 |
| 33792 (Kimi dense) | 262144 | fwd | 15834.3 | 11000.0 | 15830.2 | 0.69 | 15681.9 |
| 33792 (Kimi dense) | 262144 | bwd | 20152.7 | 15402.8 | 20150.9 | 0.76 | 20076.4 |
| 3072 (Kimi routed experts) | 4096 | fwd | 31.3 | 25.1 | 31.0 | 0.80 | 31.6 |
| 3072 (Kimi routed experts) | 4096 | bwd | 37.4 | 31.2 | 37.3 | 0.84 | 37.5 |
| 3072 (Kimi routed experts) | 16384 | fwd | 96.8 | 72.2 | 96.7 | 0.75 | 92.8 |
| 3072 (Kimi routed experts) | 16384 | bwd | 123.4 | 96.7 | 122.7 | 0.79 | 121.4 |
| 3072 (Kimi routed experts) | 65536 | fwd | 367.1 | 258.9 | 367.1 | 0.71 | 346.4 |
| 3072 (Kimi routed experts) | 65536 | bwd | 465.5 | 356.8 | 466.1 | 0.77 | 460.6 |
| 3072 (Kimi routed experts) | 262144 | fwd | 1446.2 | 1008.4 | 1445.8 | 0.70 | 1359.6 |
| 3072 (Kimi routed experts) | 262144 | bwd | 1840.3 | 1401.9 | 1840.5 | 0.76 | 1816.5 |
| 6144 (Kimi shared experts) | 4096 | fwd | 52.3 | 41.4 | 52.7 | 0.79 | 50.1 |
| 6144 (Kimi shared experts) | 4096 | bwd | 66.0 | 53.1 | 66.0 | 0.80 | 64.8 |
| 6144 (Kimi shared experts) | 16384 | fwd | 186.8 | 133.8 | 186.8 | 0.72 | 176.8 |
| 6144 (Kimi shared experts) | 16384 | bwd | 236.9 | 182.7 | 236.0 | 0.77 | 234.2 |
| 6144 (Kimi shared experts) | 65536 | fwd | 727.2 | 508.6 | 727.1 | 0.70 | 683.3 |
| 6144 (Kimi shared experts) | 65536 | bwd | 923.4 | 705.7 | 923.7 | 0.76 | 911.4 |
| 6144 (Kimi shared experts) | 262144 | fwd | 2884.7 | 2006.7 | 2884.7 | 0.70 | 2856.1 |
| 6144 (Kimi shared experts) | 262144 | bwd | 3668.9 | 2796.3 | 3669.2 | 0.76 | 3644.6 |
| 2304 (Inkling 2 experts) | 4096 | fwd | 25.1 | 21.0 | 25.1 | 0.84 | 23.2 |
| 2304 (Inkling 2 experts) | 4096 | bwd | 29.1 | 25.0 | 29.1 | 0.86 | 29.4 |
| 2304 (Inkling 2 experts) | 16384 | fwd | 75.6 | 57.8 | 75.4 | 0.77 | 72.0 |
| 2304 (Inkling 2 experts) | 16384 | bwd | 94.7 | 75.4 | 94.7 | 0.80 | 92.8 |
| 2304 (Inkling 2 experts) | 65536 | fwd | 276.9 | 199.1 | 276.9 | 0.72 | 260.8 |
| 2304 (Inkling 2 experts) | 65536 | bwd | 351.6 | 274.1 | 350.8 | 0.78 | 347.2 |
| 2304 (Inkling 2 experts) | 262144 | fwd | 1087.1 | 768.1 | 1087.4 | 0.71 | 1021.8 |
| 2304 (Inkling 2 experts) | 262144 | bwd | 1382.5 | 1067.9 | 1382.7 | 0.77 | 1364.2 |

Forward 0.69x to 0.84x `inductor_triton`'s time (geomean 0.73x), backward
0.76x to 0.86x (0.78x). The DRAM roofline at 256k tokens and F = 33792 goes
from 42% to 61% forward and from 56% to 73% backward; the forward still
issues more instructions than the memory takes (two `tanhf` and an `expf`
per element).

**Training, right after GEMMs:** each call timed right after ~30 ms of
8192^3 bf16 GEMMs on the same stream (the GPU at its power cap, lower SM
clock, as in a training step), the variants interleaved per repetition,
median of 31:

| F | T | pass | inductor_triton (A) | triton (B) | inductor_triton (A') | B / mean(A, A') |
|---|---|---|---|---|---|---|
| 33792 (Kimi dense) | 16384 | fwd | 1623.1 | 1137.2 | 1629.6 | 0.70 |
| 33792 (Kimi dense) | 16384 | bwd | 2035.2 | 1567.8 | 2043.4 | 0.77 |
| 33792 (Kimi dense) | 65536 | fwd | 6319.2 | 4405.7 | 6407.2 | 0.69 |
| 33792 (Kimi dense) | 65536 | bwd | 8030.7 | 6053.4 | 8030.7 | 0.75 |
| 3072 (Kimi routed experts) | 16384 | fwd | 158.2 | 113.2 | 158.2 | 0.72 |
| 3072 (Kimi routed experts) | 16384 | bwd | 197.1 | 154.1 | 197.1 | 0.78 |
| 3072 (Kimi routed experts) | 65536 | fwd | 606.3 | 424.4 | 606.3 | 0.70 |
| 3072 (Kimi routed experts) | 65536 | bwd | 758.2 | 586.2 | 758.3 | 0.77 |
| 6144 (Kimi shared experts) | 16384 | fwd | 307.3 | 217.6 | 307.7 | 0.71 |
| 6144 (Kimi shared experts) | 16384 | bwd | 383.5 | 297.1 | 383.5 | 0.77 |
| 6144 (Kimi shared experts) | 65536 | fwd | 1194.5 | 838.1 | 1204.7 | 0.70 |
| 6144 (Kimi shared experts) | 65536 | bwd | 1504.8 | 1153.6 | 1496.6 | 0.77 |
| 2304 (Inkling 2 experts) | 16384 | fwd | 121.0 | 90.6 | 121.3 | 0.75 |
| 2304 (Inkling 2 experts) | 16384 | bwd | 150.0 | 118.9 | 150.0 | 0.79 |
| 2304 (Inkling 2 experts) | 65536 | fwd | 458.8 | 328.2 | 458.8 | 0.72 |
| 2304 (Inkling 2 experts) | 65536 | bwd | 571.9 | 447.0 | 569.9 | 0.78 |

Forward 0.69x to 0.75x (geomean 0.71x), backward 0.75x to 0.79x (0.77x).

**RL forward, kernel time:** the CUPTI device time of the call's kernels in
bench's flushed CUDA-graph replay (`fwd_kernel_us` in `benchmarks/bench.py
--regime rl` rows; repeatable to ~1%, where `fwd_us` moves in ~2 us steps),
A and A' from bench runs on main:

| F | T | inductor_triton (A, main) | triton (B) | inductor_triton (A', main) | B / mean(A, A') | torch.compile (A / A' / B runs) |
|---|---|---|---|---|---|---|
| 33792 (Kimi dense) | 16 | 3.43 | 2.90 | 3.42 | 0.85 | 3.79 / 3.80 / 3.79 |
| 33792 (Kimi dense) | 64 | 6.95 | 5.80 | 6.97 | 0.83 | 7.06 / 7.04 / 7.01 |
| 33792 (Kimi dense) | 256 | 18.93 | 14.48 | 18.94 | 0.76 | 17.64 / 19.52 / 17.62 |
| 33792 (Kimi dense) | 1024 | 67.20 | 48.11 | 67.16 | 0.72 | 62.47 / 62.47 / 62.43 |
| 33792 (Kimi dense) | 2048 | 131.05 | 91.33 | 131.07 | 0.70 | 122.06 / 122.08 / 122.14 |
| 33792 (Kimi dense) | 8192 | 580.78 | 350.39 | 514.27 | 0.64 | 526.97 / 479.97 / 479.91 |
| 2304 (Inkling 2 experts) | 16 | 2.52 | 2.01 | 2.50 | 0.80 | 1.95 / 2.97 / 2.14 |
| 2304 (Inkling 2 experts) | 64 | 2.74 | 2.27 | 2.72 | 0.83 | 2.63 / 2.63 / 2.25 |
| 2304 (Inkling 2 experts) | 256 | 3.50 | 3.00 | 3.49 | 0.86 | 3.87 / 3.85 / 3.88 |
| 2304 (Inkling 2 experts) | 1024 | 7.28 | 6.23 | 7.29 | 0.86 | 7.90 / 8.01 / 7.98 |
| 2304 (Inkling 2 experts) | 2048 | 11.64 | 9.13 | 11.66 | 0.78 | 10.88 / 10.89 / 10.88 |
| 2304 (Inkling 2 experts) | 8192 | 38.08 | 28.32 | 38.04 | 0.74 | 35.38 / 35.37 / 35.37 |
| 3072 (Kimi routed experts) | 16 | 2.48 | 2.05 | 2.46 | 0.83 | 2.94 / 2.94 / 3.00 |
| 3072 (Kimi routed experts) | 64 | 2.80 | 2.33 | 2.79 | 0.83 | 3.16 / 3.16 / 3.16 |
| 3072 (Kimi routed experts) | 256 | 3.99 | 3.32 | 4.00 | 0.83 | 4.08 / 4.41 / 4.02 |
| 3072 (Kimi routed experts) | 1024 | 8.66 | 7.16 | 8.65 | 0.83 | 9.41 / 9.39 / 9.37 |
| 3072 (Kimi routed experts) | 2048 | 14.53 | 11.34 | 14.54 | 0.78 | 13.60 / 15.07 / 15.12 |
| 3072 (Kimi routed experts) | 8192 | 49.57 | 36.03 | 49.66 | 0.73 | 46.22 / 46.16 / 46.17 |
| 6144 (Kimi shared experts) | 16 | 2.62 | 2.14 | 2.61 | 0.82 | 3.06 / 3.06 / 3.04 |
| 6144 (Kimi shared experts) | 64 | 3.16 | 2.63 | 3.17 | 0.83 | 3.65 / 3.65 / 2.65 |
| 6144 (Kimi shared experts) | 256 | 5.57 | 4.94 | 5.59 | 0.89 | 5.98 / 6.15 / 5.98 |
| 6144 (Kimi shared experts) | 1024 | 14.53 | 11.32 | 14.54 | 0.78 | 13.61 / 13.63 / 13.60 |
| 6144 (Kimi shared experts) | 2048 | 26.30 | 19.79 | 26.33 | 0.75 | 24.44 / 24.46 / 26.95 |
| 6144 (Kimi shared experts) | 8192 | 96.13 | 67.71 | 96.49 | 0.70 | 89.58 / 89.51 / 89.48 |

0.64x to 0.89x `inductor_triton`'s kernel time (geomean 0.79x): 2.0 to 2.9
us at 16 tokens against 2.5 to 3.4 us. The 0.64x at F = 33792 and 8192
tokens is 0.68x against the slower of A and A' alone (A ran slow once).
`torch.compile` (best of three compiles) varies from compile to compile at
the smallest calls; it was faster than these kernels in one run of one cell
(F = 2304, 16 tokens: 1.95 against 2.01 us) and within 0.02 us in two
others.

**Host time** per forward call (bench's `host_fwd_us`, no autograd, the
same runs): 20 to 26 us, against 29 to 32 us for `inductor_triton` and 30 to
32 us for `torch.compile`: a call launches the compiled kernel directly.

# kernels/triton/swiglu

The `triton` backend of
[`interfaces.swiglu`](../../../interfaces/swiglu.py): hand-written Triton
kernels (`kernels.py`) for `silu(gate_TF) * up_TF` of `w13`'s output
`gate_up_T2F` `[T, 2, F]`, forward and backward, bitwise with native.

Native runs ATen's SiLU and a bf16 multiply forward; its backward, two bf16
multiplies and ATen's SiLU backward. The `inductor_triton` backend fuses
each way into one kernel, but its kernels execute about 4.9 instructions per
DRAM byte (thread instructions, ncu): each element divides its int64 index by
F for its row and column, and runs libdevice's `expf` and IEEE division (an
`FCHK` and a branch per element) on its own. They move 84-86% of the DRAM
roofline at 64k tokens on an idle GPU, but in a training step the GPU runs
at its power cap with a lower SM clock (~1.4 GHz), and there, timed right
after ~30 ms of bf16 GEMMs, they take 1.2x to 1.3x their time at the
priority configs' shapes.

These kernels execute about 2.5 instructions per byte, one launch each way,
and take 0.98x to 1.07x their idle time after GEMMs at those shapes:

- **Pairs:** each thread loads 16-byte vectors of bf16 pairs as int32 words
  and computes two elements per instruction: libdevice's `expf` steps and
  `div.rn`'s fast path (`exact_div`) with packed fp32 arithmetic
  (`fma/add/mul.rn.f32x2`, sm_100+), and the bf16 products with
  `mul.rn.bf16x2`.
- **One reciprocal:** `-silu(g)` and (backward) `-sigmoid(g)` share one
  `rcp.approx` and its Newton step. The negated steps keep the sign of a
  zero gate.
- **One branch per thread:** a thread's words go through one block of inline
  PTX. If any gate in it is `|g| >= 87` or NaN, the whole block takes the
  full path (libdevice's `expf` with `.sat`, `div.rn`, `rcp.rn`, per
  element). A branch per word ends ptxas's scheduling region, and ptxas then
  issued the next words' loads only after the first word's math (fewer bytes
  in flight: 77% of the roofline after GEMMs, against 86%).
- **Tiles:** a program takes `rows x cols` words of the `[T, F / 2]` word
  grid, `cols` the largest power of two up to 256 that divides `F / 2`: no
  per-element index division; a 1D grid, the row and column block from one
  scalar division per program; int64 offsets (any size, 2^31 elements and
  more). The forward takes 16 words per thread in 1-warp programs (the most
  bytes in flight per SM cycle), or 4 words per thread in 4-warp programs
  for calls of up to 2^22 words (latency bound: more, smaller threads); the
  backward, 8 words per thread in 2-warp programs. Tuned on GB300; they
  don't change the bits.
- **Saved tensors:** a `TritonOp` (`__init__.py`) runs the kernels as custom
  ops; the backward recomputes the activation from `gate_up_T2F`, the only
  tensor it keeps.

## Inputs

A contiguous bf16 CUDA `gate_up_T2F` `[T, 2, F]`, any T (0 and 1 included)
and any F. An odd F (no model's) runs as F + 1, zero-padded and sliced
back; a tensor that starts off a 4-byte boundary is copied first. Output
gradients of any strides (made contiguous). `kernels.covers` checks the
input; the interface raises `ValueError` for other dtypes, layouts or
devices. `offsets` is never read, as in native and torchtitan's region:
every row is computed.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | elementwise, no atomics |
| Bitwise with native | yes, output and gradient | the same libdevice `expf`, divisions rounded as `div.rn` and `rcp.rn`, each intermediate rounded to bf16 where eager rounds it, and the fma nvcc contracts in ATen's SiLU backward |
| Batch invariant | yes | elementwise: each token is computed alone |

Native's roundings, as these kernels copy them: `s = bf16(div.rn(g, 1 +
expf(-g)))`, `out = bf16(s * up)`; backward `grad_up = bf16(d * s)`,
`grad_s = bf16(d * up)`, `grad_gate = bf16((grad_s * sig) * fma(g, 1 - sig,
1))` with `sig = div.rn(1, 1 + expf(-g))`. nvcc contracts ATen's
`1 + x * (1 - s)` into that fma: the unfused sum differs from native at 4 of
the 2^32 (output gradient, gate) pairs, all with a subnormal `grad_s`
(`tests/test_swiglu.py` checks them). A bf16 product is exact in fp32, so
`mul.rn.bf16x2` rounds it as native's fp32 multiply and cast do.

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. Nothing checks the target at run time.

Verified on that target against native, every bit compared:

- forward: every bf16 gate (65536, NaN and infinity included) against up = 1,
  random up values and every bf16 up value (one gate each), with each launch
  shape; the fast path alone on every gate with `|g| < 87` (34140);
- backward: every (output gradient, gate) pair (2^32) with up = 1, and
  every (output gradient, up) pair (2^32) at 8 gates (fast and full path:
  1, -3.5, +-0, 0.5, 100, NaN, -88);
- `mul.rn.bf16x2` against ATen's bf16 multiply on every pair (2^32).

`tests/test_swiglu.py` checks each property at the test cases and every
model at 4096 tokens, every gate in order and shuffled (blocks mixing the
fast and full paths) with random-bit up values and output gradients, the
fma pairs above, partial tiles and other hidden dims (odd F included),
misaligned inputs and strided output gradients, what the backward saves, and
the custom ops (`opcheck`).

## Performance

`python benchmarks/bench.py swiglu --tokens 4096 16384 65536` on GB300
(cold: an idle GPU at 2.05 GHz, L2 flushed before each call), microseconds
at 16k tokens, all on one GPU: `inductor_triton` before and after `triton`
(their mean), then native and `torch.compile`. "After GEMMs" times the same
calls right after ~30 ms of back-to-back bf16 GEMMs (12 matmuls of 16384 x
16384 matrices): the GPU is then at its 1400 W power cap with the SM clock
at ~1.4 GHz, as in a GEMM-heavy training step (median of 10, also
`inductor_triton` before and after `triton`).

| Models | F | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd | after GEMMs: inductor_triton fwd / bwd | after GEMMs: triton fwd / bwd |
|---|---|---|---|---|---|---|---|
| Llama 3 1B (+1) | 8192 | 626.2 / 956.4 | 121.3 / 598.5 | 123.6 / 203.5 | 120.3 / 195.3 | 143.3 / 253.1 | 122.9 / 204.8 |
| Llama 3 8B | 14336 | 1083.9 / 1635.9 | 211.4 / 1112.6 | 212.6 / 358.5 | 203.8 / 334.8 | 264.9 / 460.0 | 207.4 / 350.2 |
| Llama 3 70B | 28672 | 2156.0 / 3257.9 | 410.1 / 2215.5 | 414.4 / 707.2 | 396.1 / 659.6 | 513.5 / 902.0 | 406.5 / 691.2 |
| Llama 3 70B (TP8) (+1) | 3584 | 281.0 / 421.0 | 60.7 / 291.3 | 62.1 / 97.0 | 58.5 / 90.8 | 71.7 / 121.9 | 57.3 / 94.2 |
| Llama 3 405B | 53248 | 3997.7 / 6033.3 | 729.6 / 3862.8 | 760.5 / 1303.7 | 726.9 / 1215.9 | 982.0 / 1734.1 | 767.2 / 1310.7 |
| Qwen3 0.6B (+1) | 3072 | 242.3 / 365.0 | 53.8 / 230.6 | 54.0 / 84.7 | 51.9 / 80.1 | 61.5 / 105.9 | 51.2 / 82.0 |
| Qwen3 1.7B (+1) | 6144 | 473.6 / 711.9 | 94.7 / 453.1 | 97.0 / 160.5 | 92.8 / 149.3 | 119.8 / 206.8 | 96.2 / 159.7 |
| Qwen3 4B | 9728 | 739.8 / 1114.7 | 141.9 / 719.4 | 150.1 / 246.5 | 141.3 / 230.5 | 189.4 / 327.1 | 147.4 / 247.8 |
| Qwen3 8B (+2) | 12288 | 931.2 / 1403.9 | 176.7 / 897.5 | 184.3 / 307.9 | 175.9 / 288.3 | 233.5 / 407.8 | 183.3 / 309.2 |
| Qwen3 14B (+3) | 17408 | 1315.3 / 1984.8 | 246.3 / 1268.2 | 255.2 / 432.9 | 244.5 / 403.7 | 330.1 / 577.6 | 256.1 / 434.1 |
| Qwen3 32B | 25600 | 1925.7 / 2907.0 | 356.9 / 1861.8 | 371.2 / 631.5 | 354.9 / 589.7 | 464.6 / 812.0 | 364.9 / 617.6 |
| Qwen3 30B-A3B experts | 768 | 66.4 / 98.5 | 19.3 / 68.1 | 19.2 / 27.4 | 19.1 / 27.4 | 20.5 / 32.8 | 18.4 / 28.7 |
| Qwen3 235B-A22B experts (+1) | 1536 | 127.5 / 189.0 | 31.2 / 123.4 | 31.4 / 47.4 | 30.0 / 44.8 | 35.0 / 57.3 | 28.7 / 45.1 |
| Qwen3.5 4B | 9216 | 702.1 / 1059.2 | 135.7 / 674.5 | 140.0 / 234.2 | 134.0 / 219.2 | 172.6 / 300.5 | 135.8 / 229.3 |
| Qwen3.5 35B-A3B experts (+3) | 512 | 48.0 / 70.1 | 15.1 / 45.6 | 15.1 / 21.2 | 15.1 / 20.6 | 16.4 / 24.6 | 16.4 / 20.4 |
| Qwen3.5 122B-A10B experts (+1) | 1024 | 86.5 / 129.2 | 23.0 / 82.4 | 23.3 / 33.5 | 22.9 / 32.2 | 24.6 / 39.5 | 22.5 / 32.8 |
| Qwen3.6 27B (TP4) (+1) | 4352 | 338.4 / 508.2 | 70.1 / 330.6 | 72.4 / 115.4 | 68.3 / 108.3 | 85.1 / 145.1 | 71.7 / 114.7 |
| Qwen3.6 35B-A3B (TP2) shared expert | 256 | 29.2 / 43.4 | 12.7 / 27.1 | 11.3 / 15.1 | 11.1 / 15.0 | 12.3 / 16.4 | 12.3 / 16.4 |
| Qwen3.8 2.4T-A95B experts (+2) | 2048 | 166.4 / 246.7 | 39.4 / 156.1 | 38.5 / 58.1 | 37.6 / 56.0 | 41.0 / 71.4 | 36.9 / 57.4 |
| Qwen3.8-Flash-Next 125B-A6B-text experts | 640 | 57.9 / 83.5 | 17.0 / 62.0 | 17.5 / 25.3 | 18.0 / 23.5 | 18.4 / 28.6 | 16.6 / 24.5 |
| DeepSeek-V3 16B dense | 10944 | 832.0 / 1254.2 | 164.3 / 873.0 | 166.6 / 276.4 | 159.2 / 257.5 | 203.7 / 349.5 | 177.1 / 282.6 |
| DeepSeek-V3 16B routed experts (+2) | 1408 | 117.3 / 173.9 | 29.2 / 119.3 | 29.4 / 43.7 | 27.5 / 41.2 | 32.8 / 53.2 | 28.7 / 43.0 |
| DeepSeek-V3 16B shared experts (+2) | 2816 | 223.7 / 334.4 | 49.8 / 219.7 | 50.8 / 78.5 | 47.3 / 72.8 | 57.3 / 96.2 | 49.2 / 77.8 |
| DeepSeek-V3 671B dense (+1) | 18432 | 1391.1 / 2101.0 | 260.1 / 1342.0 | 269.4 / 457.4 | 258.7 / 427.2 | 334.4 / 587.8 | 264.2 / 448.0 |
| Kimi K2.7 moonlight-16B-A3B dense (+1) | 11264 | 855.6 / 1290.8 | 162.3 / 823.8 | 168.7 / 283.3 | 162.0 / 265.5 | 209.2 / 365.0 | 163.8 / 277.5 |
| Muse Glimmer 30B | 19968 | 1504.7 / 2271.2 | 289.4 / 1556.7 | 295.7 / 494.9 | 279.4 / 462.2 | 367.4 / 638.5 | 286.2 / 483.2 |
| Muse Spark 816B-A42B experts | 4096 | 320.3 / 480.5 | 65.9 / 303.6 | 68.3 / 107.3 | 65.5 / 102.9 | 75.8 / 131.1 | 63.6 / 107.1 |

Over every model's dims at 4k to 64k tokens (81 cases each way), against
`inductor_triton`:

- cold: forward 0.87x to 1.03x its time (geomean 0.96x), backward 0.92x to
  1.01x (0.95x); the bytes-weighted roofline goes from 84.5% to 88.5%
  forward and from 83.3% to 89.1% backward (a plain elementwise kernel
  reaches 88%). The 1.03x is the forward at F = 640 and 16k tokens (18.0 vs
  17.5 us); alternated over three rounds the two take 17.20 and 17.28 us.
- after GEMMs: forward 0.78x to 1.00x (geomean 0.84x), backward 0.75x to
  1.00x (0.81x); roofline from 68% to 86% forward and from 65% to 85%
  backward. The 1.00x are calls under 17 us at 4k tokens, where both take
  the same time.
- against native, cold: 1.7x to 5.6x its speed forward (geomean 4.5x),
  2.3x to 5.0x backward (4.4x); against `torch.compile` (strict_pointwise):
  0.95x to 1.15x its speed forward (geomean 1.02x; below 1x at 13 calls: by
  0.5% or less at two, and by up to 5% at 11 calls under 25 us, where
  `inductor_triton` is slower than `torch.compile` too), 1.4x to 3.6x
  backward (2.9x).

The shapes the priority training configs run (bench lacks Llama 3 405B
TP8's F = 6656, and 8k, 20k, 128k and 160k tokens):

| Shape (config) | T | F | pass | cold: inductor_triton | cold: triton | ratio | after GEMMs: inductor_triton | after GEMMs: triton | ratio | roofline % after GEMMs | native (cold) | torch.compile (cold) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama 3 405B (TP8) | 131072 | 6656 | fwd | 869.1 | 726.3 | 0.84 | 1125.0 | 746.3 | 0.66 | 59 -> 88 | 4001.2 | 729.9 |
| Llama 3 405B (TP8) | 131072 | 6656 | bwd | 1360.6 | 1215.4 | 0.89 | 1789.7 | 1273.9 | 0.71 | 61 -> 86 | 6040.7 | 3912.3 |
| Llama 3 405B (TP8) CP4 | 32768 | 6656 | fwd | 224.0 | 189.7 | 0.85 | 284.1 | 192.5 | 0.68 | 58 -> 86 | 1008.4 | 191.2 |
| Llama 3 405B (TP8) CP4 | 32768 | 6656 | bwd | 347.8 | 311.8 | 0.90 | 454.2 | 323.6 | 0.71 | 61 -> 85 | 1522.1 | 983.8 |
| Kimi-VL A3B dense | 131072 | 11264 | fwd | 1276.6 | 1221.9 | 0.96 | 1597.0 | 1262.1 | 0.79 | 70 -> 89 | 6767.5 | 1311.5 |
| Kimi-VL A3B dense | 131072 | 11264 | bwd | 2196.0 | 2050.5 | 0.93 | 2823.6 | 2143.3 | 0.76 | 66 -> 87 | 10143.1 | 7055.1 |
| Kimi-VL A3B shared experts | 131072 | 2816 | fwd | 332.5 | 312.0 | 0.94 | 407.1 | 332.6 | 0.82 | 69 -> 84 | 1698.4 | 315.6 |
| Kimi-VL A3B shared experts | 131072 | 2816 | bwd | 555.7 | 518.5 | 0.93 | 704.7 | 548.9 | 0.78 | 66 -> 85 | 2565.6 | 1696.5 |
| Muse Glimmer 30B | 16384 | 19968 | fwd | 295.7 | 279.5 | 0.95 | 361.0 | 283.6 | 0.79 | 69 -> 87 | 1506.0 | 289.5 |
| Muse Glimmer 30B | 16384 | 19968 | bwd | 495.6 | 462.3 | 0.93 | 631.1 | 482.3 | 0.76 | 65 -> 86 | 2269.6 | 1555.2 |
| Qwen3 235B-A22B experts routed | 163840 | 1536 | fwd | 230.1 | 217.0 | 0.94 | 290.4 | 219.3 | 0.76 | 66 -> 87 | 1161.9 | 218.1 |
| Qwen3 235B-A22B experts routed | 163840 | 1536 | bwd | 382.0 | 357.5 | 0.94 | 490.4 | 373.9 | 0.76 | 65 -> 85 | 1755.6 | 1159.9 |
| Muse Glimmer 30B CP2 | 8192 | 19968 | fwd | 152.4 | 144.4 | 0.95 | 184.8 | 145.4 | 0.79 | 67 -> 85 | 760.6 | 150.3 |
| Muse Glimmer 30B CP2 | 8192 | 19968 | bwd | 252.7 | 236.0 | 0.93 | 321.5 | 246.8 | 0.77 | 64 -> 84 | 1144.5 | 783.1 |
| Qwen3 235B-A22B experts | 20480 | 1536 | fwd | 37.6 | 35.5 | 0.95 | 42.5 | 34.7 | 0.82 | 56 -> 69 | 156.4 | 35.5 |
| Qwen3 235B-A22B experts | 20480 | 1536 | bwd | 56.0 | 53.2 | 0.95 | 69.6 | 54.4 | 0.78 | 57 -> 73 | 232.1 | 152.3 |

The time lost after GEMMs follows the SM instructions per byte. At Llama 3
405B TP8's shape, ncu counts 4.9 thread instructions per DRAM byte for
`inductor_triton` (both ways) and 2.5 / 2.4 (forward / backward) for these
kernels; at the base clock (`ncu --clock-control base`, 1.25 GHz) against the
unlocked 2.06 GHz, `inductor_triton` takes 1.46x / 1.48x its time and these
kernels 1.15x / 1.14x.

Host time per forward call (bench's `host_fwd_us`, no autograd): 31 to 36
us, against 24 to 29 us for `inductor_triton`, whose runtime launches its
kernels without `JITFunction.run`'s per-call work.

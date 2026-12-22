# kernels/triton/gated_residual_read_streams

The `triton` backend of
[`interfaces.gated_residual_read_streams`](../../../interfaces/gated_residual_read_streams.py):
hand-written Triton kernels (`kernels.py`) for
`mean_S(sigmoid(read_logits_TSD) * x_norm_TSD)` with S = 4 streams, forward
and backward, bitwise with native, run as custom ops by a `TritonOp`
(`__init__.py`).

Native runs three bf16 ops (the sigmoid, the product, the mean over the
streams), each computing in fp32 and rounding to bf16, and its autograd four
more. These kernels make one pass each and keep every rounding and order of
native's:

- Forward: each program takes a slice of consecutive columns of one token's
  `[D]` output and loads the 8 matching slices of `read_logits_TC` and
  `x_norm_TC` (16-byte loads; 8-byte ones up to 2^22 output elements, where
  more, smaller programs finish sooner). Per stream, `sig = bf16(sigmoid(l))`
  is ATen's fp32 sigmoid, `div.rn(1, 1 + expf(-l))`, bit for bit through
  `exact_div.sigmoid_rn` (libdevice's `expf`, then `div.rn`'s fast path on
  packed fp32 pairs, the full path behind one branch only for `1 + expf(-l)`
  at or past 2^126); then `p = bf16(sig * x)`. The mean is ATen's reduction:
  each stream's accumulator starts at +0, they combine in stream order, and
  the sum is multiplied by 0.25 (`div.rn` by 4 rounds the same).
- Backward: each program takes a slice of one stream of one token, the
  output gradient `t` and the gradients as eager autograd computes them:
  `g = bf16(t * 0.25)` (the mean's), `grad_x = bf16(g * sig)` and
  `grad_sig = bf16(g * x)` (the product's), and ATen's sigmoid backward
  `grad_l = bf16((grad_sig * (1 - sig)) * sig)` in fp32.

D is a compile-time constant (one compile per model D); a program's token
offset is int64, so any token count runs, past 2^31 elements included. No fma
contraction (`enable_fp_fusion=False`), no flush to zero. Launches after the
first go straight to the compiled kernel (about 10 us less host time than a
`JITFunction` launch, as `mask_padded_routes` does).

Why the forward is faster than the `inductor_triton` kernel, which reads and
writes the same bytes: it computes 4 sigmoids per output element, and
Inductor's kernel wraps each `rcp.rn`, and the mean's `div.rn` by 4, in a
range check, a branch and a slow-path call, which serializes them. That
forward is bound by instruction issue: 70% of the DRAM roofline at 256k
tokens, and 65-71% with its arithmetic in these kernels' layout. With
`exact_div.sigmoid_rn` and the mean's multiply the forward is bound by
memory: 91% at 256k tokens, within 2.5% of the same kernel with no sigmoid at
all. The
backward moves 8.5 bytes per sigmoid and is bound by memory either way; it
computes the sigmoid as Inductor's kernel writes it and loads the output
gradient as it does (twice, the first time kept in L2), which measured the
fastest on GB300. (The `inductor_triton` recipe has since decomposed the
mean as a multiply by 0.25, which takes its forward to 0.93-0.96x the time
measured here.)

These keep two of native's roundings that Inductor's own code drops, and
that the `inductor_triton` recipe's decompositions restore: the mean's +0
start (Inductor's sum of four -0 products is -0, native's +0) and the
sigmoid backward's product order (Inductor's `grad_sig * (sig * (1 - sig))`
rounds differently from native's `(grad_sig * (1 - sig)) * sig` where the
logit gradient is subnormal).

## Inputs

Contiguous bf16 CUDA `read_logits_TC` and `x_norm_TC` `[T, 4 * D]` of one
shape, `num_streams` 4, T >= 1 and D a multiple of 512 (both models' D,
2048 and 2560). `kernels.covers` checks these; the interface runs native on
other inputs, which is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | elementwise, fixed launch shapes, no atomics |
| Bitwise with native | yes, output and both gradients | every intermediate rounded where eager rounds it, ATen's fp32 sigmoid bit for bit, the mean's and the sigmoid backward's order |
| Batch invariant | yes | each token is computed alone |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Nothing checks the target at run time.

Verified bitwise against native on that target, for the output and both
gradients (and the forward alone under inference mode):
- at D = 2048 and 2560 and T in {1, 2, 3, 7, 13, 16, 64, 127, 255, 256,
  1000, 1009, 1024, 2048, 4096, 4097, 4099, 8191, 8192, 9973, 16384, 65536},
  3 seeds each, on normal inputs; on inputs scaled by 10^(2 z) (logits) and
  10^(12 z) (streams, output gradient) for z standard normal (saturated
  sigmoids, subnormal, infinite and NaN products and gradients); and on
  inputs of which 30% are special values (±0, ±inf, NaN, subnormals, ±87 to
  ±89, ±bf16 max);
- every bf16 logit, then every bf16 stream value and output gradient, at
  those shapes with 2^16 elements or more, and -0 products in all four
  streams at all of them;
- at D = 512, 1024, 3072 and 4096, T in {1, 2, 7, 255, 1000, 4097};
- past 2^31 elements: T = 262147 at D = 2048 and T = 262144 at D = 2560.

`tests/test_gated_residual_read_streams.py` checks each claim at the test
cases and every model at 4096 tokens, and every bf16 logit, stream value and
output gradient, the -0 products and subnormal logit gradients.

## Performance

`python benchmarks/bench.py gated_residual_read_streams` on GB300,
microseconds; `inductor_triton` was measured right before and after this
backend on the same GPU (the run before is shown):

| D | tokens | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|---|
| 2048 | 4k | 94.7 / 209.9 | 37.4 / 49.6 | 36.0 / 47.8 | 33.3 / 48.2 |
| 2048 | 16k | 334.8 / 791.2 | 123.0 / 170.5 | 117.2 / 166.4 | 100.7 / 166.4 |
| 2048 | 64k | 1290.6 / 3117.0 | 461.6 / 651.8 | 440.8 / 641.9 | 355.2 / 640.1 |
| 2048 | 256k | 5528.8 / 12415.2 | 1820.8 / 2559.5 | 1738.4 / 2538.9 | 1337.7 / 2522.9 |
| 2560 | 4k | 115.8 / 258.6 | 45.4 / 59.9 | 44.7 / 59.9 | 39.0 / 58.0 |
| 2560 | 16k | 414.2 / 987.7 | 150.0 / 209.4 | 150.0 / 211.5 | 121.3 / 207.2 |
| 2560 | 64k | 1602.9 / 3891.9 | 573.6 / 819.6 | 568.0 / 819.7 | 431.3 / 801.3 |
| 2560 | 256k | 6922.1 / 15555.6 | 2255.5 / 3221.0 | 2245.0 / 3239.3 | 1670.0 / 3163.6 |

- forward: 0.74x to 0.92x `inductor_triton`'s time (0.74x to 0.86x from 16k
  tokens; 91% of the DRAM roofline at 256k, from 68-70%), 0.73x to 0.89x
  `torch.compile`'s (with `strict_pointwise`), 2.8x to 4.1x native's speed;
- backward: at D = 2048 the same time as `inductor_triton` (both at 91% of
  the DRAM roofline from 64k tokens; 0.99x to 1.01x of its two runs), at
  D = 2560 0.97x to 0.98x its time; 0.97x to 0.99x `torch.compile`'s, 4.4x to
  4.9x native's speed.

The forward at an RL generator's sizes (`--regime rl`, inference mode),
microseconds:

| D | tokens | native | torch.compile | inductor_triton | triton |
|---|---|---|---|---|---|
| 2048 | 16 | 10.9 | 10.8 | 7.0 | 6.7 |
| 2048 | 64 | 12.8 | 8.7 | 8.7 | 8.1 |
| 2048 | 256 | 16.9 | 8.7 | 10.4 | 8.7 |
| 2048 | 1k | 29.7 | 16.9 | 14.8 | 13.6 |
| 2048 | 2k | 49.7 | 23.0 | 23.0 | 21.0 |
| 2048 | 8k | 174.6 | 66.0 | 64.0 | 55.8 |
| 2560 | 16 | 12.8 | 10.8 | 6.8 | 6.7 |
| 2560 | 64 | 12.8 | 8.0 | 8.7 | 8.7 |
| 2560 | 256 | 16.9 | 10.8 | 10.8 | 9.2 |
| 2560 | 1k | 35.3 | 18.9 | 16.9 | 16.3 |
| 2560 | 2k | 59.9 | 27.1 | 27.1 | 23.1 |
| 2560 | 8k | 215.5 | 80.4 | 79.5 | 67.9 |

At 16 and 64 tokens every kernel takes one of the launch floors about 2 us
apart (6.7 or 8.7 us); from 256 tokens on this backend takes 0.81x to 0.97x
`inductor_triton`'s time (either run). Host time per forward call: 17 to
20 us, from 27 to 31 us for `inductor_triton`.

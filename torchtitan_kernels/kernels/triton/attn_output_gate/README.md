# kernels/triton/attn_output_gate

The `triton` backend of
[`interfaces.attn_output_gate`](../../../interfaces/attn_output_gate.py):
hand-written Triton kernels (`kernels.py`) for
`(out_THV * sigmoid(gate_THV)).reshape(T, H * V)`, forward and backward,
bitwise with native, run as custom ops by a `TritonOp` (`__init__.py`).

Native runs two bf16 ops (the sigmoid, the product), each computing in fp32
and rounding to bf16, and its autograd three more. These kernels make one
pass each and keep every rounding and order of native's:

- Forward: each program takes ROWS consecutive rows (token, head) of V
  elements and writes `bf16(o * bf16(sigmoid(g)))`. The sigmoid is ATen's
  fp32 sigmoid, `div.rn(1, 1 + expf(-g))`, bit for bit through
  `exact_div.sigmoid_rn` (libdevice's `expf`, then `div.rn`'s fast path on
  packed fp32 pairs, the full path behind one branch per four elements only
  for `1 + expf(-g)` at or past 2^126).
- Backward: the output gradient `t` and the gradients as eager autograd
  computes them: `grad_o = bf16(t * sig)` and `grad_sig = bf16(t * o)` (the
  product's), and ATen's sigmoid backward
  `grad_g = bf16((grad_sig * (1 - sig)) * sig)` in fp32. Bound by memory, it
  takes `sigmoid_rn` with a packed gate from 2^26 elements and otherwise
  Inductor's sigmoid (`rcp.rn`, bit for bit `div.rn`): there, after an L2
  flush, every tile with `sigmoid_rn` measured up to 0.6% slower than the
  `inductor_triton` kernel at some size (a contiguous gate at H = 16, a
  packed gate below 2^26 elements).

H and V are compile-time constants (one compile per head shape and layout);
a row's token and head (for head-major `out_THV`) are an int32 division by
the constant H, and every offset is int64, so any token count runs, past
2^31 elements included. No fma contraction (`enable_fp_fusion=False`), no
flush to zero. Launches after the first go straight to the compiled kernel
(about 10 us less host time than a `JITFunction` launch, as
`mask_padded_routes` does).

Why the forward is faster than the `inductor_triton` kernels, which read and
write the same bytes: Inductor's `rcp.rn` wraps each element's reciprocal in
a range check, a branch and a slow-path call. Those kernels reach 79-89% of
the DRAM roofline at 64k tokens after an L2 flush (84-89% at 256k); with
`sigmoid_rn` these reach 82-92% (90-92%). Right after GEMMs, at the clocks
a training step runs this op at, the gap grows: Inductor's forward takes
1.29-1.36x this one's time.

This keeps one of native's roundings that Inductor's own code drops, and
that the `inductor_triton` recipe's decomposition restores: the sigmoid
backward's product order. Inductor's `grad_sig * (sig * (1 - sig))` rounds
differently from native's `(grad_sig * (1 - sig)) * sig` where the gate
gradient is subnormal (in 2.5e-4 to 2.6e-4 of the gate gradients with logits
near -15 and tiny output gradients).

## Inputs

bf16 CUDA `[T, H, V]` tensors of one shape on one device, with T, H >= 1,
T * H <= 2^30 and 1 <= V <= 1024: `out_THV` contiguous (token-major,
Qwen3.5's attention) or a contiguous `[H, T, V]` transposed (head-major,
QSA's), and `gate_THV` contiguous (QSA's) or the second half of a
contiguous `[T, H, 2V]` query/gate projection (Qwen3.5's), in any of the
four combinations. `kernels.covers` checks these; the interface runs native
on other inputs, which is bitwise with itself. Both gradients are
contiguous `[T, H, V]`, as the `inductor_triton` kernels return them.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | elementwise, fixed launch shapes, no atomics |
| Bitwise with native | yes, output and both gradients | every intermediate rounded where eager rounds it, ATen's fp32 sigmoid bit for bit, the sigmoid backward's order |
| Batch invariant | yes | each token is computed alone |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Nothing checks the target at run time.

Verified bitwise against native on that target (torch.equal on raw bytes,
so NaN payloads and signed zeros count), for the output and both gradients
and the forward alone under inference mode, 4716 of 4716 cases, each in the
four layouts (token-major or head-major `out_THV`, contiguous or packed
`gate_THV`):
- at the models' head shapes, H in {6, 8, 16, 24, 32, 64} with V = 256, and
  T in {1, 2, 3, 7, 13, 16, 64, 127, 255, 256, 257, 1000, 1009, 4097, 8192,
  9973, 16411, 65536}, 3 seeds each (1 from 2^28 elements), on normal
  inputs; on inputs scaled by 10^(2 z) (gate) and 10^(12 z) (`out_THV`,
  output gradient) for z standard normal (saturated sigmoids, subnormal,
  infinite and NaN products and gradients); and on inputs of which 30% are
  special values (±0, ±inf, NaN, subnormals, ±87 to ±104, ±bf16 max);
- every bf16 gate value, then every bf16 `out_THV` value and output
  gradient, and all three at once;
- subnormal gate gradients (logits in [-17, -13] or [7, 11], `out_THV`
  around 1e-9, output gradients around 4e-23) at T = 256 and 4097;
- the head shapes (H, V) = (1, 128), (3, 40), (13, 96), (2, 8), (7, 1),
  (5, 1024), (4, 256), (8, 64), (6, 256), (24, 256), (64, 256) at T in
  {1, 2, 7, 255, 1000, 4097}, and storage offsets of 1 and 8 elements
  (unaligned: the `JITFunction` path);
- past 2^31 elements: T = 2^31 / (H * V) + 3 at each model head shape, both
  `out_THV` layouts with a packed gate.

On the subnormal-gradient inputs at T = 4097 (token-major `out_THV`, packed
gate), the `inductor_triton` kernels differed from native, before their
recipe decomposed the sigmoid backward, in 1653 (H = 6), 2095 (8), 4201
(16), 6414 (24), 8437 (32) and 17032 (64) gate gradients; these kernels in
none.

`tests/test_attn_output_gate.py` checks each claim at the test cases and
every model at 4096 tokens, the fallback to native, and every
bf16 gate value, `out_THV` value and output gradient, and subnormal gate
gradients.

## Performance

`python benchmarks/bench.py attn_output_gate` on GB300 (after an L2 flush),
microseconds; the `inductor_triton` kernels were measured right before and
right after this backend on the same GPU, each backend in a process of its
own (the two runs are shown; `torch.compile` with `strict_pointwise`, the
fastest of 3 compiles). Qwen3.5 4B's head shape (H = 16, V = 256, packed
gate) is Qwen3.5 397B-A17B's at TP2; QSA is head-major `out_THV` and a
contiguous gate.

| model | tokens | inductor_triton fwd | triton fwd | torch.compile fwd | inductor_triton bwd | triton bwd | torch.compile bwd |
|---|---|---|---|---|---|---|---|
| Qwen3.5 122B-A10B (H = 32) | 4k | 39.4 / 39.4 | 37.4 | 37.6 | 55.8 / 55.8 | 55.8 | 55.8 |
| Qwen3.5 122B-A10B (H = 32) | 16k | 123.8 / 123.4 | 119.3 | 121.3 | 194.0 / 194.0 | 193.0 | 193.3 |
| Qwen3.5 122B-A10B (H = 32) | 64k | 464.0 / 464.0 | 447.3 | 453.1 | 747.7 / 748.1 | 745.5 | 746.7 |
| Qwen3.5 122B-A10B (H = 32) | 256k | 1825.5 / 1825.4 | 1762.5 | 1839.6 | 2966.7 / 2966.7 | 2947.7 | 2947.3 |
| Qwen3.5 27B (H = 24) | 4k | 31.2 / 31.2 | 30.8 | 31.2 | 45.1 / 44.4 | 45.5 | 43.6 |
| Qwen3.5 27B (H = 24) | 16k | 96.6 / 96.6 | 92.6 | 94.6 | 147.8 / 147.9 | 146.5 | 146.0 |
| Qwen3.5 27B (H = 24) | 64k | 350.7 / 350.7 | 337.3 | 342.5 | 562.5 / 562.9 | 560.5 | 560.7 |
| Qwen3.5 27B (H = 24) | 256k | 1370.6 / 1370.6 | 1325.1 | 1381.4 | 2228.4 / 2228.6 | 2215.0 | 2214.5 |
| Qwen3.5 4B (H = 16) | 4k | 23.1 / 23.1 | 23.1 | 23.0 | 33.1 / 32.8 | 32.1 | 31.6 |
| Qwen3.5 4B (H = 16) | 16k | 67.9 / 67.2 | 64.0 | 66.3 | 102.2 / 102.1 | 100.9 | 101.5 |
| Qwen3.5 4B (H = 16) | 64k | 238.1 / 238.1 | 227.8 | 231.9 | 378.8 / 379.0 | 376.9 | 380.1 |
| Qwen3.5 4B (H = 16) | 256k | 918.0 / 918.1 | 886.6 | 897.5 | 1487.7 / 1489.6 | 1476.1 | 1479.0 |
| Qwen3.5 0.8B (H = 8) | 4k | 15.5 / 15.4 | 14.8 | 14.8 | 21.0 / 21.0 | 21.0 | 21.0 |
| Qwen3.5 0.8B (H = 8) | 16k | 39.4 / 39.4 | 37.4 | 38.0 | 55.8 / 55.8 | 55.8 | 55.8 |
| Qwen3.5 0.8B (H = 8) | 64k | 123.8 / 123.6 | 119.3 | 121.9 | 194.2 / 194.0 | 193.0 | 193.9 |
| Qwen3.5 0.8B (H = 8) | 256k | 463.8 / 464.0 | 448.2 | 453.1 | 749.5 / 749.6 | 745.8 | 746.2 |
| Qwen3.6 27B TP4 (H = 6) | 4k | 12.8 / 12.8 | 12.8 | 12.8 | 16.9 / 16.9 | 16.9 | 16.9 |
| Qwen3.6 27B TP4 (H = 6) | 16k | 31.2 / 31.2 | 30.0 | 31.2 | 44.6 / 44.5 | 44.2 | 44.0 |
| Qwen3.6 27B TP4 (H = 6) | 64k | 96.7 / 96.7 | 92.5 | 94.7 | 147.8 / 147.9 | 147.4 | 147.0 |
| Qwen3.6 27B TP4 (H = 6) | 256k | 350.8 / 351.1 | 337.7 | 344.4 | 563.6 / 562.1 | 561.2 | 560.3 |
| Qwen3.8 2.4T-A95B (H = 64) | 4k | 68.1 / 68.1 | 64.2 | 66.2 | 100.9 / 100.9 | 100.9 | 101.1 |
| Qwen3.8 2.4T-A95B (H = 64) | 16k | 238.1 / 238.1 | 227.9 | 232.2 | 379.8 / 379.7 | 376.6 | 377.9 |
| Qwen3.8 2.4T-A95B (H = 64) | 64k | 918.0 / 917.9 | 885.6 | 897.5 | 1491.2 / 1491.1 | 1476.7 | 1477.8 |
| Qwen3.8 2.4T-A95B (H = 64) | 256k | 3638.8 / 3641.6 | 3515.2 | 3666.5 | 5924.1 / 5924.7 | 5905.3 | 5879.6 |
| Qwen3.8 Flash Next (QSA, H = 24) | 4k | 31.8 / 31.5 | 29.8 | 30.1 | 44.3 / 44.6 | 44.0 | 44.6 |
| Qwen3.8 Flash Next (QSA, H = 24) | 16k | 100.9 / 100.9 | 92.7 | 92.6 | 148.4 / 148.4 | 148.0 | 148.9 |
| Qwen3.8 Flash Next (QSA, H = 24) | 64k | 371.6 / 371.5 | 339.9 | 338.8 | 565.7 / 565.8 | 563.7 | 563.6 |
| Qwen3.8 Flash Next (QSA, H = 24) | 256k | 1456.7 / 1457.8 | 1331.4 | 1329.2 | 2226.3 / 2228.0 | 2233.9 | 2236.7 |
| Qwen4-MoE 35B-A3B (QSA, H = 16) | 4k | 23.1 / 23.1 | 23.1 | 23.0 | 33.3 / 33.3 | 31.5 | 32.2 |
| Qwen4-MoE 35B-A3B (QSA, H = 16) | 16k | 69.7 / 68.3 | 65.0 | 64.8 | 102.0 / 101.9 | 100.9 | 102.1 |
| Qwen4-MoE 35B-A3B (QSA, H = 16) | 64k | 248.4 / 248.3 | 229.9 | 229.9 | 378.4 / 378.2 | 379.0 | 378.3 |
| Qwen4-MoE 35B-A3B (QSA, H = 16) | 256k | 967.7 / 968.6 | 890.4 | 887.7 | 1491.2 / 1491.3 | 1491.8 | 1489.0 |

- forward: 0.91x to 0.97x the `inductor_triton` kernels' time from 16k
  tokens (QSA 0.91-0.95x), 82-92% of the DRAM roofline from 64k tokens; at
  4k tokens 0.94-0.99x, and the same time at H = 6 and 16.
- backward: 0.99x to 1.00x from 16k tokens (86-92% of the roofline from 64k
  tokens), 0.95-0.98x at 4k tokens and H = 16. Three cells measure above
  both `inductor_triton` runs, by where the tensors land in memory rather
  than by the kernels: Qwen3.5 27B at 4k tokens (45.5 against 45.1 / 44.4;
  on the same buffers, 44.8 against 45.1), and QSA's Qwen4-MoE at 64k
  tokens (379.0 against 378.4 / 378.2) and Flash Next at 256k (2233.9
  against 2226.3 / 2228.0). Run alone at those token counts, the two
  measure 377.8 / 377.6 (`triton`) against 380.0 / 380.3 and 2227.1 /
  2228.3 against 2228.1 / 2229.4, while Flash Next at 64k tokens flips the
  other way (565.9 / 566.3 against 563.7 / 563.7, here 563.7 against
  565.7 / 565.8); on the same buffers, 379.9 against 380.2, 2234.2 against
  2239.0 and 566.2 against 568.3.

The forward at an RL generator's sizes (`--regime rl`, inference mode),
microseconds: the faster of the two `inductor_triton` runs -> this backend
(`torch.compile`):

| model | 16 | 64 | 256 | 1k | 2k | 8k |
|---|---|---|---|---|---|---|
| Qwen3.5 122B-A10B (H = 32) | 7.0 -> 6.7 (6.7) | 6.9 -> 6.7 (6.7) | 8.7 -> 8.7 (8.7) | 14.8 -> 14.8 (14.9) | 23.0 -> 23.1 (23.1) | 68.1 -> 64.0 (66.0) |
| Qwen3.5 27B (H = 24) | 6.7 -> 6.7 (6.7) | 6.8 -> 6.7 (6.7) | 8.7 -> 8.7 (8.7) | 13.0 -> 12.8 (12.8) | 18.9 -> 19.0 (19.0) | 53.7 -> 51.1 (52.3) |
| Qwen3.5 4B (H = 16) | 6.7 -> 6.7 (6.7) | 6.7 -> 6.7 (6.7) | 8.7 -> 8.7 (8.7) | 11.2 -> 10.7 (10.9) | 14.8 -> 14.8 (15.0) | 39.4 -> 37.4 (37.8) |
| Qwen3.5 0.8B (H = 8) | 6.7 -> 6.7 (6.7) | 6.6 -> 6.7 (6.7) | 6.8 -> 6.7 (8.7) | 8.7 -> 8.7 (8.7) | 10.7 -> 10.8 (10.7) | 23.0 -> 23.1 (23.1) |
| Qwen3.6 27B TP4 (H = 6) | 6.7 -> 6.7 (6.7) | 6.7 -> 6.7 (6.7) | 7.0 -> 6.7 (6.7) | 8.7 -> 8.7 (8.7) | 10.7 -> 10.6 (10.4) | 18.9 -> 18.9 (18.9) |
| Qwen3.8 2.4T-A95B (H = 64) | 7.6 -> 6.7 (6.7) | 8.7 -> 8.7 (8.7) | 10.7 -> 10.8 (10.8) | 23.0 -> 23.0 (23.1) | 38.6 -> 37.0 (37.4) | 124.1 -> 119.3 (121.3) |
| Qwen3.8 Flash Next (QSA, H = 24) | 8.7 -> 6.7 (6.7) | 8.7 -> 6.7 (8.7) | 8.7 -> 8.7 (8.7) | 14.8 -> 12.8 (12.8) | 19.5 -> 19.0 (19.0) | 55.8 -> 51.7 (51.1) |
| Qwen4-MoE 35B-A3B (QSA, H = 16) | 6.7 -> 6.7 (6.7) | 6.7 -> 6.7 (6.7) | 8.7 -> 8.7 (8.7) | 10.7 -> 10.8 (10.7) | 14.8 -> 14.8 (14.9) | 39.4 -> 37.4 (37.4) |

At 16 to 256 tokens every kernel takes one of the launch floors about 2 us
apart (6.7, 8.7, 10.7 us); this one takes the lowest at 16 tokens, where
the `inductor_triton` kernels don't for Flash Next (0.77x, and at 64
tokens) and Qwen3.8 2.4T-A95B (0.88x). From 1k tokens it takes 0.86x to
0.99x their time or the same (within 0.1 us). A second run measured the
same but for Qwen4-MoE at 1k tokens, 11.2 against 10.7 (on the same
buffers, 10.71 against 10.73). Host time per forward call: 18 to 21 us,
from 32 to 37 us.

Right after about 30 ms of bf16 8192^3 matmuls on the same stream (the
clocks a training step runs this op at), median microseconds of 30
interleaved calls (`torch.compile`: one compile):

| model | tokens | inductor_triton fwd | triton fwd | torch.compile fwd | inductor_triton bwd | triton bwd | torch.compile bwd |
|---|---|---|---|---|---|---|---|
| Qwen3.5 397B-A17B | 16k | 176.1 | 135.1 (0.77x) | 155.9 | 239.6 | 213.0 (0.89x) | 224.7 |
| Qwen3.5 397B-A17B | 64k | 686.0 | 518.1 (0.76x) | 604.7 | 940.5 | 834.5 (0.89x) | 878.6 |
| Qwen3.5 4B | 16k | 92.1 | 71.6 (0.78x) | 81.9 | 124.9 | 109.6 (0.88x) | 112.6 |
| Qwen3.5 4B | 64k | 346.1 | 264.7 (0.76x) | 307.2 | 473.1 | 419.8 (0.89x) | 444.4 |
| Qwen4-MoE 35B-A3B (QSA) | 16k | 102.4 | 77.8 (0.76x) | 84.0 | 124.9 | 121.4 (0.97x) | 116.7 |
| Qwen4-MoE 35B-A3B (QSA) | 64k | 389.1 | 286.7 (0.74x) | 311.3 | 478.7 | 450.0 (0.94x) | 446.5 |
| Qwen3.8 Flash Next 125B-A6B (QSA) | 16k | 151.6 | 112.6 (0.74x) | 122.9 | 200.7 | 178.2 (0.89x) | 170.0 |
| Qwen3.8 Flash Next 125B-A6B (QSA) | 64k | 579.6 | 426.5 (0.74x) | 468.0 | 774.7 | 667.6 (0.86x) | 660.5 |

With a QSA layout the backward runs `rcp.rn` (Inductor's sigmoid) in its
own tiles; `torch.compile`'s kernels (1D, int32 indexing) take 0.95-0.99x
its time right after GEMMs, and `sigmoid_rn` would take 0.75-0.81x the
`inductor_triton` kernel's, but measured up to 0.6% slower than it after an
L2 flush at H = 16.

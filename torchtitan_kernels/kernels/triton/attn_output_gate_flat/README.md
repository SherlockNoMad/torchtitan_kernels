# kernels/triton/attn_output_gate_flat

The `triton` backend of
[`interfaces.attn_output_gate_flat`](../../../interfaces/attn_output_gate_flat.py):
hand-written Triton kernels (`kernels.py`) for
`out_THV.flatten(-2) * sigmoid(gate_TD)`, forward and backward, bitwise with
native, run as custom ops by a `TritonOp` (`__init__.py`).

Native runs two bf16 ops (the sigmoid, the product), each computing in fp32
and rounding to bf16, and its autograd three more. These kernels make one
pass each and keep every rounding and order of native's:

- Forward: each program takes a tile of TB tokens by HB heads (whole heads
  of V elements) and writes `bf16(o * bf16(sigmoid(g)))`. Head-major
  `out_THV` (Kimi K3.1) is read 8 tokens of one head at a time, 2 KB in one
  piece.
- Backward: the output gradient `t` and the gradients as eager autograd
  computes them: `grad_o = bf16(t * sig)` and `grad_sig = bf16(t * o)` (the
  product's), and ATen's sigmoid backward
  `grad_g = bf16((grad_sig * (1 - sig)) * sig)` in fp32, on Inductor's tile
  shapes: 16 tokens of one head (head-major), 4096 consecutive elements
  (token-major).

The sigmoid is ATen's fp32 sigmoid, `div.rn(1, 1 + expf(-g))`, bit for bit
through `exact_div.sigmoid_rn` (libdevice's `expf`, then `div.rn`'s fast path
on packed fp32 pairs, the full path behind one branch per four elements only
for `1 + expf(-g)` at or past 2^126). From 2^28 elements (21846 tokens at
Kimi K3's head shape) the token-major forward and the backward run
Inductor's tiles, warps and sigmoid (`rcp.rn`, bit for bit `div.rn`)
instead, as the `inductor_triton` backend's kernels ran them when these
were tuned.

H and V are compile-time constants (one compile per head shape and layout); a
program's offsets are int64, so any token count runs, past 2^31 elements
included. No fma contraction (`enable_fp_fusion=False`), no flush to zero.
Launches after the first go straight to the compiled kernel (about 10 us
less host time than a `JITFunction` launch, as `mask_padded_routes` does).

Why these are faster than the `inductor_triton` kernels, which read and write
the same bytes: Inductor's `rcp.rn` wraps each element's reciprocal in a
range check, a branch and a slow-path call. With head-major `out_THV` its
forward reaches 86-87% of the DRAM roofline from 64k tokens after an L2
flush; with `sigmoid_rn` and 2 KB pieces of `out_THV` this one reaches
91-92%. Right after GEMMs, at the clocks a training step runs this op at,
`rcp.rn` costs more: this forward takes 0.80x the time of the
`inductor_triton` kernel's head-major (0.86-0.87x token-major below 2^28
elements), and the backward below 2^28 elements 0.89-0.91x, where after an
L2 flush the backwards take the same time. Where the token-major forward
and the backward run at 91-93% of the roofline (from 2^28 elements), every
tile with `sigmoid_rn` measured 0.2-1% slower than Inductor's kernel after
an L2 flush, so there they run Inductor's tile and `rcp.rn` sigmoid (with
ATen's sigmoid-backward order), which ties its kernels in both states. (Right after GEMMs, `sigmoid_rn`'s tiles would take 0.83x the
backward's and 0.87x the token-major forward's time there; and
`torch.compile`'s kernels, 1D with int32 indexing, take 0.92-0.97x.)

This keeps one of native's roundings that Inductor's own code drops, and
that the `inductor_triton` recipe's decomposition restores: the sigmoid
backward's product order. Inductor's `grad_sig * (sig * (1 - sig))` rounds
differently from native's `(grad_sig * (1 - sig)) * sig` where the gate
gradient is subnormal: the `inductor_triton` kernels differed from native,
before their recipe decomposed it, in 2.7e-4 of the gate gradients with
logits near -15 and tiny output gradients, these in none.

## Inputs

bf16 CUDA tensors on one device: `out_THV` `[T, H, V]` contiguous
(token-major) or a contiguous `[H, T, V]` transposed (head-major), and a
contiguous `gate_TD` `[T, H * V]`, with T, H >= 1 and 1 <= V <= 1024: both
models' layouts, and every head shape. `kernels.covers` checks these; the
interface runs native on other inputs, which is bitwise with itself.
`out_THV`'s gradient is a contiguous `[T, H, V]`, as native's.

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
and the forward alone under inference mode, 538 of 538 cases:
- at H = 96, V = 128 in both layouts and T in {1, 2, 3, 7, 13, 16, 64, 127,
  255, 256, 257, 1000, 1009, 4097, 8192, 9973, 16411, 65536}, 3 seeds each
  (1 from 2^28 elements), on normal inputs; on inputs scaled by 10^(2 z)
  (gate) and 10^(12 z) (`out_THV`, output gradient) for z standard normal
  (saturated sigmoids, subnormal, infinite and NaN products and gradients);
  and on inputs of which 30% are special values (±0, ±inf, NaN, subnormals,
  ±87 to ±104, ±bf16 max);
- every bf16 gate value, then every bf16 `out_THV` value and output
  gradient, and all three at once, in both layouts;
- subnormal gate gradients (logits in [-17, -13] or [7, 11], `out_THV`
  around 1e-9, output gradients around 4e-23) at T = 256 and 4097;
- the head shapes (H, V) = (1, 128), (3, 40), (13, 96), (2, 8), (7, 1),
  (5, 1024), (4, 256), (8, 64) at T in {1, 2, 7, 255, 1000, 4097}, and
  storage offsets of 1 and 8 elements (unaligned: the `JITFunction` path);
- past 2^31 elements: T = 174765 at H = 96, V = 128, both layouts.

`tests/test_attn_output_gate_flat.py` checks each claim at the test cases
and every model at 4096 tokens, the native fallback, and every bf16 gate
value, `out_THV` value and output gradient, and subnormal gate gradients.

## Performance

`python benchmarks/bench.py attn_output_gate_flat` on GB300 (after an L2
flush), microseconds; the `inductor_triton` kernels were measured right
before and right after this backend on the same GPU, each backend in a
process of its own (the two runs are shown; `torch.compile` with
`strict_pointwise`, the fastest of 3 compiles):

| model | tokens | inductor_triton fwd | triton fwd | torch.compile fwd | inductor_triton bwd | triton bwd | torch.compile bwd |
|---|---|---|---|---|---|---|---|
| Kimi K3.1 (head-major) | 4k | 55.9 / 55.3 | 51.6 | 51.3 | 80.1 / 79.5 | 78.6 | 78.3 |
| Kimi K3.1 (head-major) | 16k | 187.0 / 186.8 | 174.6 | 174.5 | 287.1 / 285.3 | 286.9 | 286.5 |
| Kimi K3.1 (head-major) | 64k | 711.2 / 711.0 | 671.4 | 669.6 | 1115.2 / 1115.0 | 1121.6 | 1126.0 |
| Kimi K3.1 (head-major) | 256k | 2810.6 / 2810.6 | 2652.6 | 2762.1 | 4449.1 / 4448.5 | 4435.6 | 4452.9 |
| Kimi K3 (token-major) | 4k | 51.9 / 51.7 | 51.1 | 51.7 | 78.8 / 78.3 | 78.1 | 78.3 |
| Kimi K3 (token-major) | 16k | 176.1 / 176.7 | 174.6 | 176.1 | 285.9 / 285.5 | 285.6 | 288.4 |
| Kimi K3 (token-major) | 64k | 666.4 / 666.1 | 666.1 | 672.2 | 1107.4 / 1107.2 | 1108.3 | 1126.6 |
| Kimi K3 (token-major) | 256k | 2628.0 / 2627.9 | 2629.4 | 2718.5 | 4423.9 / 4423.6 | 4416.6 | 4436.6 |

- forward: head-major 0.93x to 0.94x the `inductor_triton` kernel's time
  (91-92% of the DRAM roofline from 64k tokens, from 86-87%); token-major
  0.99x at 4k and 16k tokens and the same time from 64k (its tile and
  sigmoid; 91-93% of the roofline).
- backward: the same time as the `inductor_triton` kernels (89-92% of the
  roofline from 16k tokens), 0.99x at Kimi K3.1's 4k tokens. Kimi K3.1's
  64k tokens measures 1121.6 against 1115.0 here, a difference of where
  the tensors land in memory, not of the kernels (from 2^28 elements this
  backward runs Inductor's tile and `rcp.rn`): run alone at 64k tokens, the two measure
  1121.7 / 1122.1 (`inductor_triton`) and 1121.9 / 1121.7 (`triton`), and on
  the same buffers 1122.6 and 1122.3.

The forward at an RL generator's sizes (`--regime rl`, inference mode),
microseconds, and host time per forward call:

| model | tokens | inductor_triton | triton | torch.compile | host us, inductor_triton -> triton |
|---|---|---|---|---|---|
| Kimi K3.1 | 16 | 8.7 / 8.7 | 6.6 | 6.7 | 31.2 -> 19.2 |
| Kimi K3.1 | 64 | 8.7 / 8.7 | 7.8 | 8.7 | 32.4 -> 19.4 |
| Kimi K3.1 | 256 | 10.8 / 10.7 | 10.7 | 10.7 | 31.1 -> 20.2 |
| Kimi K3.1 | 1k | 18.9 / 18.9 | 18.9 | 18.9 | 30.7 -> 20.0 |
| Kimi K3.1 | 2k | 31.2 / 31.2 | 29.2 | 29.4 | 31.2 -> 18.6 |
| Kimi K3.1 | 8k | 98.8 / 98.8 | 92.5 | 92.6 | 31.7 -> 19.8 |
| Kimi K3 | 16 | 8.7 / 8.7 | 6.7 | 6.7 | 30.1 -> 19.6 |
| Kimi K3 | 64 | 8.7 / 8.7 | 8.3 | 8.0 | 30.7 -> 19.6 |
| Kimi K3 | 256 | 10.7 / 10.7 | 10.7 | 8.9 | 29.8 -> 19.9 |
| Kimi K3 | 1k | 19.0 / 18.9 | 18.9 | 18.9 | 30.7 -> 20.4 |
| Kimi K3 | 2k | 29.5 / 29.6 | 29.2 | 30.4 | 29.4 -> 19.7 |
| Kimi K3 | 8k | 92.7 / 92.6 | 92.5 | 94.0 | 29.6 -> 19.4 |

At 16 to 256 tokens every kernel takes one of the launch floors about 2 us
apart (6.7, 8.7, 10.7 us); at 16 tokens this one takes the lowest (the
`inductor_triton` kernels launch too few programs), and at 64 it sometimes
does. Host time per forward call: 17 to 20 us, from 27 to 32 us.

Right after about 30 ms of bf16 8192^3 matmuls on the same stream (the clocks
a training step runs this op at), median microseconds of 30 interleaved
calls (`torch.compile`: one compile):

| model | tokens | inductor_triton fwd | triton fwd | torch.compile fwd | inductor_triton bwd | triton bwd | torch.compile bwd |
|---|---|---|---|---|---|---|---|
| Kimi K3.1 | 4k | 73.7 | 59.3 (0.80x) | 67.6 | 94.2 | 86.0 (0.91x) | 88.1 |
| Kimi K3.1 | 16k | 264.2 | 210.9 (0.80x) | 246.8 | 350.2 | 319.5 (0.91x) | 331.8 |
| Kimi K3.1 | 64k | 1035.8 | 828.4 (0.80x) | 971.3 | 1356.8 | 1358.8 (1.00x) | 1274.8 |
| Kimi K3 | 4k | 65.5 | 57.3 (0.87x) | 67.6 | 92.1 | 81.9 (0.89x) | 84.0 |
| Kimi K3 | 16k | 237.6 | 206.8 (0.87x) | 229.4 | 342.0 | 311.3 (0.91x) | 315.5 |
| Kimi K3 | 64k | 916.5 | 923.6 (1.01x) | 887.8 | 1344.5 | 1338.4 (1.00x) | 1238.0 |

From 2^28 elements (64k tokens) the token-major forward and the backward run
Inductor's tile and `rcp.rn`: the same time (another run: 925.5 / 928.1 forward at
Kimi K3's 64k tokens, and 920.6 / 916.5 on the same buffers).

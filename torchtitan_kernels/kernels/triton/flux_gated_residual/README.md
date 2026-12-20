# kernels/triton/flux_gated_residual

The `triton` backend of
[`interfaces.flux_gated_residual`](../../../interfaces/flux_gated_residual.py):
hand-written Triton kernels (`kernels.py`) for Flux's gated residual,
`x + gate * y` with the gate `[B, 1, D]` broadcast over L, run as custom ops
by a `TritonOp` (`__init__.py`).

Native computes it with a bf16 mul and a bf16 add. Its backward passes the
output gradient `g` on as `x`'s gradient, writes `bf16(g * gate)` for `y`,
and sums the bf16 products `g * y` over L for the gate (the mul's
`sum_to_size`): ATen's reduction over dim 1 of a contiguous `[B, L, D]`,
which it runs as its sum over dim 0 of an `[L, B * D]`. Two kernels:

- Forward: one pass, `bf16(x + bf16(gate * y))`.
- Backward: one pass per image and 64 columns. It visits the image's rows in
  ATen's column order (`kernels/triton/column_sum_order.py`,
  `column_sum_config(L, B * D)`), writes `y`'s gradient for them and adds the
  products. With one CTA per sum (fewer than 1021 tokens per image, every
  Flux call site) it writes the gate's gradient; with several, it writes
  their partials and `column_sum_order.combine` adds them. Each loop step
  loads 8 of ATen's per-thread steps (128 rows, with 4 warps along L) before
  it writes any: a small batch has few images, so few programs, and each
  must keep many loads in flight.
  The products are never stored. `x`'s gradient is the output gradient
  itself (`grads` entry `("tangent", 0)`), as native's is.

A bf16 product is exact in fp32, so rounding it once gives eager's bits; no
fma contraction anywhere. The launch shapes never change the bits.

## Inputs

bf16 `x_BLD`, `y_BLD` `[B, L, D]` and `gate_B1D` `[B, 1, D]`, with unit
stride along D (any other strides: the gate is a chunk of a modulation
output), B >= 1, L >= 2 (at L = 1 native sums nothing), D a multiple of 4
from 512 (ATen's 4-column vectors, 32 lanes wide), and an image's `L * D` at
most 2^30 elements. The output gradient is read with its strides (at the
last double block it is a slice of the joint stream's). Where `[B, L, D]`
passes 2^30 elements, ATen splits the images into pieces whose byte offsets
fit in 32 bits, each with its own configuration, and so do these kernels.
`kernels.covers` checks the inputs, and the backend raises `ValueError` on
others.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding op by op, and ATen's column-sum order for the gate's gradient |
| Batch invariant | yes, as native | elementwise, except the gate's sums over L, whose order depends on B only from 1021 tokens per image (native's too) |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The column sums' order belongs to ATen's reduction and the SM
count. Other torch builds or GPUs can change it. Nothing checks the target at
run time.

Verified bitwise against native on that target, the output and all three
gradients:
- 17 shapes B x L x D: 4x256x3072, 3x768x3072, 21x768x3072, 32x512x3072,
  3x129x3072, 64x256x1536, 1x2x512, 2x3x1536, 5x7x512, 5x17x520, 1x15x1536,
  2x16x1536, 2x63x1536, 2x64x1536, and with several CTAs per sum 2x1100x1536,
  2x2000x3072 and 1x4096x3072; 2 seeds each, normal, wide-range (2^-30 to
  2^30) and signed-zero inputs, contiguous and sliced output gradients: 204
  runs;
- B x L x D = 1366 x 256 x 3072, past 2^30 elements, where ATen splits the
  images in two.

`tests/test_flux_gated_residual.py` checks each claim at every call site's
dims, every call site at 4096 tokens, several CTAs per sum and a sliced
output gradient.

## Performance

`python benchmarks/bench.py flux_gated_residual` on GB300, microseconds at
16k tokens (mean of 2 runs):

| Call sites | Dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| flux-dev double block image (+2) | D=3072 L=256 chunks 6 | 168.4 / 193.0 | 51.0 / 64.0 | 50.7 / 53.8 |
| flux-dev double block text | D=3072 L=512 chunks 6 | 167.0 / 194.6 | 50.7 / 64.1 | 51.2 / 55.7 |
| flux-dev single block | D=3072 L=768 chunks 3 | 165.2 / 200.1 | 49.7 / 61.9 | 49.7 / 55.8 |
| flux-schnell single block | D=3072 L=512 chunks 3 | 167.0 / 193.1 | 50.3 / 64.0 | 50.6 / 55.6 |
| flux-debug double block image (+1) | D=1536 L=256 chunks 6 | 90.4 / 103.8 | 29.3 / 35.3 | 29.3 / 33.3 |
| flux-debug single block | D=1536 L=512 chunks 3 | 89.7 / 113.1 | 29.2 / 35.5 | 29.2 / 35.3 |
| flux-debug CP2 double block image (+1) | D=1536 L=128 chunks 6 | 89.1 / 100.9 | 29.2 / 35.3 | 29.2 / 33.3 |
| flux-debug CP2 single block | D=1536 L=256 chunks 3 | 89.2 / 104.0 | 29.3 / 35.3 | 29.2 / 32.9 |

At 4k to 256k tokens (32 cases):
- forward: 3.16x native's speed (geomean; at least 2.28x), and 1.003x
  `torch.compile`'s time (geomean, from 0.99x to 1.04x; above 1.016x only at
  flux-dev single block and 4k tokens, 18.3 vs 17.6 us, where a launch after
  the bench's L2 flush takes one of a few times about 2 us apart);
- backward: 3.43x native's speed (geomean; at least 2.30x), and 0.90x
  `torch.compile`'s time (geomean, from 0.77x to 1.00x).

Both directions are memory bound: the forward reads `x` and `y` and writes
the output, the backward reads `g` and `y` and writes `y`'s gradient.

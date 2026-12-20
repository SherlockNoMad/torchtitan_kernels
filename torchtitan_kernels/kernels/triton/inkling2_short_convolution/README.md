# kernels/triton/inkling2_short_convolution

The `triton` backend of
[`interfaces.inkling2_short_convolution`](../../../interfaces/inkling2_short_convolution.py):
hand-written Triton kernels (`kernels.py`) for Inkling 2's residual depthwise
causal convolution, `(conv(x) + x) / sqrt(K + 1)` with K = 4 taps masked at
document starts, run as custom ops by a `TritonOp` (`__init__.py`). It
implements torchtitan's `inkling2_short_convolution` kernel override.

Native launches 13 kernels forward and 17 backward at 16k tokens and
D = 4608, and materializes fp32 `[T, D, K]` windows, products and their
gradients:
- forward: `x.float()`, the pad, the masked windows, their product with the
  weight, the sum over K, the residual add, the scale and the bf16 cast;
- backward: the scale's backward, the multiply's two gradients, the weight's
  sum over tokens, `masked_fill`'s and `unfold`'s backwards, and the bf16
  casts and add of x's two gradient parts.

These kernels do it in one pass forward and three kernels backward:
- Forward: each program takes 8 rows of a strip of 512 channels and loads
  every row of x they read (3 more above) once, up front, then sums each
  row's taps in native's order, adds the residual, scales and rounds once.
- Backward:
  1. x's gradient: each program takes 4 rows of a strip of 256 channels and
     loads the rows of dy they need (3 more below) once, then adds each
     row's tap terms in `unfold_backward`'s order and the residual's part,
     each rounded to bf16 as native does.
  2. The weight's gradient: the exact fp32 products `g * win` summed over T
     in the order of ATen's reduction over dim 0 of a contiguous fp32
     `[T, D * K]`, with the shared `kernels/triton/column_sum_order.py`: a
     kernel recomputes the products from dy and x and sums each CTA's rows,
     one accumulator set per tap.
  3. A small kernel adds the CTAs (`combine_partials`) into the `[D, 1, K]`
     gradient, onto the earlier row pieces' sums when ATen splits the rows.

`kernels.py`'s docstring spells out each rounding. Two were found by
measurement: ATen's sum over the 4 taps adds `(p0 + p2) + (p1 + p3)` into
accumulators that start at +0 (so a -0 sum is +0), and its division by the
Python float `sqrt(K + 1)` multiplies by the fp32 reciprocal. In each
program every load comes before the first store, since the compiler doesn't
move a load past a store, and the weight is read as one `[BC, 4]` vector
load split in registers. The launch shapes never change the bits.

## Inputs

A contiguous bf16 `x_TD` `[T, D]` (T >= 1), a contiguous fp32 `weight_DCK`
`[D, 1, 4]` and contiguous int64 `positions_T` `[T]`, on one CUDA device:
every Inkling 2 flavor's call sites (the attention and MoE outputs, D = model
dim, and the sliding-window keys and values, D = 1024), with FSDP mixed
precision. `kernels.covers` checks them; the interface raises `ValueError`
for other inputs.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's elementwise roundings, `unfold_backward`'s add order, and the order of ATen's column reduction for the weight's gradient |
| Batch invariant | yes | a token reads only earlier tokens of its document; only the weight's gradient sums over tokens, as native's does |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The weight gradient's order belongs to ATen's reduction and the
SM count, and the elementwise roundings to the compiler ATen is built with.
Other torch builds or GPUs can change them. Nothing checks the target at run
time.

Verified on that target, forward and backward (the output and the gradients
of x and the weight), every bit compared (signed zeros included; NaN
positions must match), for D in {4608, 2304, 1024, 64, 32} (every flavor's,
debug ones included), each with documents of 1-39 tokens (the first continued
from the previous microbatch) and of 1-3 tokens:
- T in {1, 2, 3, 17, 129, 256, 4096}, 2 seeds;
- T in {1, 2, 17, 4096} with large values (products that overflow to inf
  and NaN), denormal values, tie-heavy values and inputs drawn from every
  bf16 bit pattern, 2 seeds each;
- T in {16384, 65536}, 2 seeds (at 65536 ATen splits the weight's sum into
  row pieces for D >= 2304), and T = 16384 with large, denormal and
  tie-heavy values.

All were bitwise. Inkling 2's debug-small and debug-mini models, run with the
override on (bf16 parameters, the fp32 ones kept), give the same logits and
parameter gradients, bit for bit, as without it.

`tests/test_inkling2_short_convolution.py` checks each claim at the test
cases and every model at 4096 tokens, the row-piece split at 29200 tokens,
that inputs the kernels don't take raise, and (with torchtitan's override
point) that `override_kernels` runs the kernel.

## Performance

`python benchmarks/bench.py inkling2_short_convolution` on GB300 (no other
user's process on the GPU), microseconds at 16k tokens:

| Model | Dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Inkling 2 2-small residual stream | D=4608 K=4 | 4277.3 / 4404.8 | 287.2 / 923.6 | 63.2 / 249.4 |
| Inkling 2 2-small, 2-mini keys and values | D=1024 K=4 | 966.8 / 928.3 | 70.1 / 168.4 | 21.0 / 72.0 |
| Inkling 2 2-mini residual stream | D=2304 K=4 | 2161.4 / 2030.8 | 146.9 / 356.8 | 39.4 / 133.6 |

Over every case at 4k to 256k tokens:
- forward: 21.9x to 83.7x native's speed (geomean 56.4x), and 0.25x
  `torch.compile`'s time (geomean; 0.19x to 0.47x);
- backward: 8.5x to 19.2x native's speed (geomean 15.3x), and 0.36x
  `torch.compile`'s time (geomean; 0.26x to 0.60x);
- together: 11.9x to 30.8x native (geomean 24.0x).

The backward's largest kernel at 16k tokens and D = 4608 is the weight's
column sums (about 157 us, latency-bound by ATen's fixed split of the rows),
then x's gradient (about 97 us).

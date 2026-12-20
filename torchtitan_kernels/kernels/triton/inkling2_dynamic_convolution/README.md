# kernels/triton/inkling2_dynamic_convolution

The `triton` backend of
[`interfaces.inkling2_dynamic_convolution`](../../../interfaces/inkling2_dynamic_convolution.py):
hand-written Triton kernels (`kernels.py`) for Inkling 2's residual causal
convolution of a full-attention layer's keys and values, with per-channel
static taps `static_KD` plus per-token, per-KV-head taps `taps_TJK` (K = 4,
lag order, masked at document starts), run as custom ops by a `TritonOp`
(`__init__.py`). It implements torchtitan's `inkling2_dynamic_convolution`
kernel override.

Native launches 17 kernels forward and 19 backward at 16k tokens, and
materializes fp32 `[T, J, N, K]` windows (and a flipped copy), weights,
products and their gradients:
- forward: `x.float()`, the pad, the masked windows and their flip into lag
  order, the weights `static + taps`, their product with the windows, the
  sum over K, the residual add, the scale and the bf16 cast;
- backward: the scale's backward, the multiply's two gradients, the
  weights' sums (`static_KD`'s over tokens, `taps_TJK`'s over each head's
  channels), the flip's, `masked_fill`'s and `unfold`'s backwards, and the
  casts and add of x's two gradient parts.

These kernels do it in one pass forward and three kernels backward:
- Forward: each program takes 4 rows of a strip of 4 heads (512 channels)
  and loads every row of x they read (3 more above), and the rows' taps,
  once, up front, then sums each row's taps in native's order, adds the
  residual, scales and rounds once.
- Backward:
  1. x's and `taps_TJK`'s gradients: each program takes 8 rows of one head
     in chunks of `4 H` channels (H: the warps ATen splits a head's sum
     over, 4 at most token counts). Per chunk it adds the tap terms of x's
     gradient in `unfold_backward`'s order, and adds the products
     `g * win` into the taps' accumulators in chunk order, which is the
     order of each accumulator in ATen's sum over N; then each accumulator
     set is combined as ATen's threads and warps do.
  2. `static_KD`'s gradient: the same products summed over T in the order of
     ATen's reduction over dim 0 of a contiguous fp32 `[T, D * K]`, with the
     shared `kernels/triton/column_sum_order.py`: a kernel recomputes the
     products from dy and x and sums each CTA's rows, one accumulator set
     per tap.
  3. A small kernel adds the CTAs (`combine_partials`), onto the earlier row
     pieces' fp32 sums when ATen splits the rows, and rounds to
     `static_KD`'s dtype.

`kernels.py`'s docstring spells out each rounding. Three were found by
measurement: ATen's sum over the 4 taps adds `(p0 + p2) + (p1 + p3)` (by
lag) into accumulators that start at +0; its division by the Python float
`sqrt(2K + 1)` multiplies by the fp32 reciprocal; and its sum of
`taps_TJK`'s gradient over a head's N channels is a reduction whose fastest
dim is an output, so each thread takes one `(t, j)`'s K outputs and
`column_sum_config(N, T * J * K)` gives its warp split. The launch shapes
never change the bits.

## Inputs

Contiguous bf16 `x_TD` `[T, D]` (T >= 1) and `taps_TJK` `[T, J, 4]` with a
head width `N = D / J` a power of two from 4 to 128, a contiguous bf16 or
fp32 `static_KD` `[4, D]` and contiguous int64 `positions_T` `[T]`, on one
CUDA device: every Inkling 2 flavor's call sites (D = 1024, J = 8; debug
flavors D = 32, J = 2), with `static_KD` bf16 under FSDP mixed precision and
fp32 under autocast. `kernels.covers` checks them; the interface raises
`ValueError` for other inputs.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's elementwise roundings, `unfold_backward`'s add order, and the orders of ATen's reductions for the two tap gradients |
| Batch invariant | yes | a token reads only earlier tokens of its document; `taps_TJK`'s gradient sums within a token; only `static_KD`'s gradient sums over tokens, as native's does |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The reductions' orders belong to ATen's reduction and the SM
count, and the elementwise roundings to the compiler ATen is built with.
Other torch builds or GPUs can change them. Nothing checks the target at run
time.

Verified on that target, forward and backward (the output and the gradients
of x, `static_KD` and `taps_TJK`), every bit compared (signed zeros included;
NaN positions must match), for (J, N) in {(8, 128), (2, 16), (1, 4), (4, 64)}
and both `static_KD` dtypes, each with documents of 1-39 tokens (the first
continued from the previous microbatch) and of 1-3 tokens:
- T in {1, 2, 3, 7, 15, 16, 17, 129, 256, 4096}, 2 seeds (at 2 or 3 tokens
  ATen splits a head's sum over 8 warps, at 1 token over none);
- T in {1, 2, 17, 4096} with large values (products that overflow to inf
  and NaN), denormal values, tie-heavy values and inputs drawn from every
  bf16 bit pattern, 2 seeds each;
- T in {16384, 65536}, 2 seeds; T = 16384 with large, denormal and
  tie-heavy values; and T in {131100, 262144} (ATen splits `static_KD`'s
  sum into row pieces from 131073 tokens at D = 1024).

All were bitwise. Inkling 2's debug-small and debug-mini models, run with the
override on (bf16 parameters, the fp32 ones kept), give the same logits and
parameter gradients, bit for bit, as without it.

`tests/test_inkling2_dynamic_convolution.py` checks each claim at the test
cases (both `static_KD` dtypes) and every model at 4096 tokens, the row-piece
split at 131100 tokens, that inputs the kernels don't take raise, and (with
torchtitan's override point) that `override_kernels` runs the kernel.

## Performance

`python benchmarks/bench.py inkling2_dynamic_convolution` on GB300 (no other
user's process on the GPU), microseconds:

| Model | Dims | Tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|---|
| Inkling 2 2-small, 2-mini | D=1024 J=8 K=4 | 4096 | 327.7 / 360.5 | 12.1 / 68.1 | 10.7 / 33.3 |
| Inkling 2 2-small, 2-mini | D=1024 J=8 K=4 | 16384 | 1314.0 / 1276.2 | 25.1 / 214.2 | 22.5 / 86.5 |
| Inkling 2 2-small, 2-mini | D=1024 J=8 K=4 | 65536 | 5180.7 / 4938.6 | 74.2 / 862.7 | 62.2 / 277.0 |
| Inkling 2 2-small, 2-mini | D=1024 J=8 K=4 | 262144 | 20972.4 / 19899.6 | 270.8 / 3094.9 | 223.1 / 1122.2 |

Over these token counts:
- forward: 30.6x to 94.0x native's speed (geomean 61.2x), and 0.86x
  `torch.compile`'s time (geomean; 0.82x to 0.90x);
- backward: 10.8x to 17.8x native's speed (geomean 15.0x), and 0.39x
  `torch.compile`'s time (geomean; 0.32x to 0.49x);
- together: 15.6x to 30.4x native (geomean 24.1x).

The backward's largest kernel is x's and `taps_TJK`'s gradients (about
58 us at 16k tokens), whose chunks of `4 H` = 16 channels keep its loads
small; `static_KD`'s column sums take about 31 us.

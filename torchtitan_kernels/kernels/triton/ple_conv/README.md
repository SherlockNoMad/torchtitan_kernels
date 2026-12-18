# kernels/triton/ple_conv

The `triton` backend of
[`interfaces.ple_conv`](../../../interfaces/ple_conv.py): hand-written
Triton kernels (`kernels.py`) for
`gated_TC + silu(causal_depthwise_conv(normed_TC))`, run as custom ops by a
`TritonOp` (`__init__.py`).

Native launches 46 kernels forward and 108 backward (copies and memsets
included) at 16k tokens and C = 10240:
- forward: the document starts (`cummax`), W gathers of shifted `normed`
  rows, their fp32 casts and masks, the taps' multiplies and adds, silu, and
  the residual add;
- backward: `silu_backward`, each tap's multiply backward (an fp32
  `[T, C]` product per tap), the weight's 4 sums over tokens, and the taps'
  `index_put` scatter-adds into `normed`'s gradient.

These kernels do it in one pass over the `[T, C]` tensors forward and three
backward, plus small kernels:
- A prep kernel writes each token's tap masks (W bits) and the weight as
  fp32 `[W, C]`. A tap reads its source when the source is at or after the
  token's document start: the source is >= 0 and no position in
  `(source, t]` is 0, so no scan is needed.
- Forward: each program walks a strip of channels down a range of tokens,
  keeping the last `R = (W - 1) * dilation + 1` rows of `normed` in
  registers and loading each input row R rows before it is used, so the
  loads overlap the arithmetic. It sums the taps in native's order, rounds
  to bf16, and applies silu and the residual add. Rows whose taps all read
  their sources skip the masks.
- Backward:
  1. `grad_conv`: the same walk, recomputing the conv, then
     `silu_backward`. It also writes the gated input's gradient, a copy of
     the output gradient (a custom op can't return its input; native
     returns the gradient tensor itself).
  2. `normed`'s gradient: a walk up the tokens with the next R rows of
     `grad_conv` in registers, rounding each tap's term and the taps' adds
     as native's `index_put` and autograd do.
  3. The weight's gradient: the exact fp32 products `grad_conv * tap_w`
     summed over T in the order of ATen's reduction over dim 0 of a
     contiguous fp32 `[T, C]`, with the shared
     `kernels/triton/column_sum_order.py`: a kernel recomputes the products
     and sums each CTA's rows, the module's `combine` adds the CTAs, and a
     small kernel rounds the sums to bf16. That kernel also writes
     `normed`'s gradient at row 0, where `index_put` adds several tokens.

`kernels.py`'s docstring spells out each rounding. Two of them were found by
measurement:
- ATen's bf16 silu equals Triton's fast `exp` and division for every one of
  the 65536 bf16 inputs on the target, so the forward uses them.
- ATen's `silu_backward` is `(dy * s) * fma(x, 1 - s, 1)` with CUDA's
  accurate `expf` and IEEE division. This matches all 2^32 pairs of bf16
  `dy` and `x`; the fast `exp` or division differs on hundreds to
  thousands of them.

The launch shapes and register caps never change the bits.

## Inputs

Contiguous bf16 `gated_TC` and `normed_TC` `[T, C]` (T >= 1, C a multiple
of 4), contiguous int64 `document_positions_T` `[T]`, and a contiguous bf16
`conv_weight_C1W` `[C, 1, W]` with 1 <= W <= 8, `dilation` >= 1 and
`(W - 1) * dilation` <= 64. `kernels.covers` checks them; the interface runs
native for other inputs.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's elementwise roundings, `index_put` and autograd's add orders, and the order of ATen's column reduction for the weight's gradient |
| Batch invariant | yes | a token reads only earlier tokens of its document; only the weight's gradient sums over tokens, as native's does |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The weight gradient's order belongs to ATen's reduction and the
SM count, and the elementwise roundings to the compiler ATen is built with.
Other torch builds or GPUs can change them. Nothing checks the target at run
time.

Verified on that target, forward and backward (the output and the
gradients of gated, normed and each tap's weight), every bit compared
(signed zeros included; NaN positions must match):
- every model's dims (C = 10240 and 8192, W = 4, dilation 3) at T in
  {1, 17, 4096, 65536}, 8 seeds each, with documents of 1-39 tokens, one
  document continued from the previous microbatch, every token a document
  start, and documents of 1-3 tokens;
- the same dims and T with large values (taps that overflow to inf and
  NaN), denormal values and tie-heavy values, 8 seeds each, and inputs drawn
  from every bf16 bit pattern at T <= 4096;
- T = 262144: 8 seeds of normal values, and 2 each of large, denormal and
  tie-heavy (at this T and at 65536 ATen splits the weight's sum into
  32-bit row pieces);
- (C, W) in {(64, 1), (128, 2), (1024, 3), (4096, 4), (2048, 8),
  (1028, 4)} with dilation in {1, 2, 3, 5}, at T in {1, 17, 4096}, with
  documents of 1-39 and of 1-3 tokens, 2 seeds each.

All 214 groups (812 runs) were bitwise.

`tests/test_ple_conv.py` checks each claim at the test cases and every model
at 4096 tokens, and that uncovered inputs run native.

## Performance

`python benchmarks/bench.py ple_conv` on GB300, microseconds at 16k tokens:

| Model | Dims | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|---|
| Qwen3.8 Flash Next 125B-A6B-text | C=10240 W=4 | 6396.3 / 8538.0 | 466.6 / 1801.7 | 454.1 / 1617.8 | 211.4 / 722.7 |
| Qwen4 35B-A3B | C=8192 W=4 | 5146.8 / 6902.3 | 362.3 / 1962.7 | 364.7 / 1483.7 | 173.9 / 571.3 |

Over both models at 4k to 256k tokens:
- forward: 22.9x to 32.7x native's speed (geomean 29.3x), and 0.46x
  `torch.compile`'s time (geomean, up to 0.60x at 4k tokens);
- backward: 10.2x to 13.1x native's speed (geomean 11.9x), and 0.34x
  `torch.compile`'s time (geomean, up to 0.48x at 4k tokens);
- together: 13.1x to 17.6x native (geomean 15.9x), and 1.8x to 2.7x
  `inductor_triton` (geomean 2.35x).

The backward's largest kernels at 16k tokens and C = 10240 are
`grad_conv` (313 us), the weight's column sums (228 us) and `normed`'s
gradient (167 us); the forward is 202 us.

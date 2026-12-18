# kernels/triton/gdn_gate

The `triton` backend of
[`interfaces.gdn_gate`](../../../interfaces/gdn_gate.py): hand-written Triton
kernels (`kernels.py`) for Gated DeltaNet's gates,
`g = -exp(A_log) * softplus(a + dt_bias)` and `beta = sigmoid(b)`, run as
custom ops by a `TritonOp` (`__init__.py`).

Native runs about ten ATen kernels per direction. Its backward writes the
gradients of `a` and `b` and sums two fp32 `[T, H]` products over T for
`A_log` and `dt_bias` with ATen's column reduction, whose last step adds the
CTAs' sums one after another. These kernels compute the same values in fewer
passes:

- Forward: one pointwise pass writes `g` (fp32) and `beta`, which the custom
  op saves with the inputs for the backward.
- Backward, one pass (many tokens): one program per CTA of ATen's column
  reduction computes its rows' `grad_a` and `grad_b` and sums their two
  products as that CTA would.
- Backward, two passes (few tokens, where that reduction has fewer than 128
  CTAs times column blocks): a pointwise pass writes `grad_a`, `grad_b` and
  both products, then a kernel sums them per CTA.
- Either way, a last kernel adds the CTAs' sums in ATen's order and applies
  the per-head tail (`-sum * exp(A_log)` for `A_log`, the sum for `dt_bias`,
  each cast to the parameter's dtype).

The elementwise math is ATen's: fp32 opmath, CUDA's accurate `exp` and
`log1p` (libdevice, compiled without flushing denormals: `exp(a + dt_bias)`
below about -87 is a denormal that native keeps), IEEE division, softplus's
threshold 20.

The column sums follow ATen's reduction over dim 0 of a contiguous fp32
`[T, H]`: its warps and CTAs per T, H and SM count, each thread's four
accumulators, and the trees that combine them (`kernels.py`'s docstring
spells it out). That replica is the same as `grouped_offset_rmsnorm`'s, with
2 and 1 outputs per thread for H not a multiple of 4.

The launch shapes never change the bits.

## Inputs

Contiguous bf16 `a_TH` and `b_TH` `[T, H]` (any T >= 1, H >= 2), and fp32 or
bf16 `A_log_H` and `dt_bias_H` `[H]`. `kernels.covers` checks these; the
interface runs native on other inputs (no model's): native is bitwise with
itself. With one head ATen sums the gradients as a contiguous vector, in
another order.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | ATen's elementwise math, and the order of ATen's column reduction for the parameters' gradients |
| Batch invariant | yes | each token is computed alone; only the parameters' gradients sum over tokens, as native's do |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The parameters' gradients take the order of ATen's reduction
and the SM count. Other torch builds or GPUs can change it. Nothing checks
the target at run time.

Verified bitwise against native on that target (`g`, `beta` and all four
gradients):
- H in {12, 16, 32, 48, 64, 128} at T in {1, 17, 4096, 65536, 262144},
  8 seeds each, with fp32 and with bf16 `A_log` and `dt_bias`, inputs scaled
  so `a + dt_bias` crosses softplus's threshold;
- H in {2, 3, 5, 6, 24, 100, 130, 200} at T in {1, 7, 300, 5000, 70000},
  8 seeds each, both parameter dtypes;
- rows past 2^31 bytes (two pieces): (H, T) in {(128, 4194305),
  (48, 11184811)}, 1 seed, both parameter dtypes.

`tests/test_gdn_gate.py` checks each claim at the test cases (two of them on
the one-pass backward) and every model at 4096 tokens.

## Performance

`python benchmarks/bench.py gdn_gate` on GB300, microseconds at 64k tokens
(every model's H):

| Models | H | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3.6 27B (TP4) (+1) | 12 | 23.7 / 49.8 | 11.9 / 21.6 | 9.3 / 17.5 |
| Qwen3.5 0.8B (+2) | 16 | 26.2 / 54.1 | 12.8 / 21.2 | 9.6 / 19.6 |
| Qwen3.5 4B (+4) | 32 | 33.9 / 61.5 | 14.5 / 25.7 | 13.5 / 21.7 |
| Qwen4 35B-A3B | 32 | 38.0 / 64.6 | 15.5 / 25.7 | 13.4 / 21.7 |
| Qwen3.5 27B (+2) | 48 | 42.1 / 73.2 | 17.5 / 30.3 | 15.5 / 25.8 |
| Qwen3.8-Flash-Next 125B-A6B-text | 48 | 46.4 / 78.4 | 17.5 / 30.9 | 15.5 / 25.7 |
| Qwen3.5 122B-A10B (+1) | 64 | 48.2 / 100.3 | 19.6 / 35.9 | 17.5 / 31.8 |
| Qwen3.8 2.4T-A95B | 128 | 78.8 / 219.0 | 27.3 / 51.6 | 27.8 / 55.6 |

Over every model at 4k to 256k tokens:
- forward: 2.1x to 3.5x native's speed (geomean 2.62x), and 0.90x
  `torch.compile`'s time (geomean, up to 1.12x at H = 128 and 256k tokens);
- backward: 1.9x to 3.9x native's speed (geomean 3.03x), and 0.86x
  `torch.compile`'s time (geomean, up to 1.09x at H = 128 and 256k tokens).

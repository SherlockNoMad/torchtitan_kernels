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

- Forward: one pointwise pass writes `g` (fp32) and `beta`. The custom op
  saves `beta` with `a`, `A_log` and `dt_bias` for the backward. From 2^22
  elements on, where the math bounds it, a tile kernel computes `exp(A_log)`
  once per column a thread holds rather than per element; smaller inputs run
  a flat kernel.
- Backward, one pass (many tokens): one program per CTA of ATen's column
  reduction computes its rows' `grad_a` and `grad_b` and sums their two
  products as that CTA would.
- Backward, two passes (few tokens, where that reduction has fewer than 128
  CTAs times column blocks): a pointwise pass writes `grad_a`, `grad_b` and
  both products, then a kernel sums them per CTA.
- Either way, a last kernel adds the CTAs' sums in ATen's order and applies
  the per-head tail (`-sum * exp(A_log)` for `A_log`, cast to its dtype; the
  fp32 sum itself for `dt_bias`). With a single CTA, the two-pass sum kernel
  applies the tail itself.
- `dt_bias`'s gradient leaves the op in fp32 whatever `dt_bias`'s dtype, as
  the backward of native's fp32 add `a.float() + dt_bias` hands it on, and
  autograd casts it to the parameter's grad dtype, exactly as for native: a
  plain bf16 leaf gets it rounded to bf16, but FSDP's unsharded parameter
  (`grad_dtype` set to the fp32 reduce dtype) gets the unrounded sum.
  `A_log`'s leaves in its own dtype, as `A_log.float()`'s backward casts it.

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
  (48, 11184811)}, 1 seed, both parameter dtypes;
- the forward's tile kernel with 1-, 2- and 4-column groups and ragged T:
  (H, T) in {(12, 400000), (3, 1500000), (2, 2200000), (48, 100000),
  (16, 262145), (64, 65537), (128, 32769)}, 2 seeds, both parameter dtypes;
- extreme inputs: `a` and `b` drawn from {+-200, -120, +-100, -90.5, -88,
  -87.5, -87, -86, -50, -20.5, +-0.001, +-0, 19.9, 20, 20.1, 30, 88, 89}
  (rounded to bf16), so `exp(a + dt_bias)` is denormal, overflows or crosses
  the threshold, at
  (H, T) in {(16, 4096), (128, 65536), (48, 262144)}, both parameter dtypes.

`tests/test_gdn_gate.py` checks each claim at the test cases (two of them on
the one-pass backward and the forward's tile kernel) and every model at 4096
tokens, and bitwise results where `exp(a + dt_bias)` is denormal.

## Performance

`python benchmarks/bench.py gdn_gate` on GB300, microseconds at 64k tokens
(every model's H):

| Models | H | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3.6 27B (TP4) (+1) | 12 | 25.0 / 46.0 | 11.9 / 20.1 | 8.7 / 16.8 |
| Qwen3.5 0.8B (+2) | 16 | 24.8 / 49.4 | 12.4 / 20.9 | 10.0 / 18.8 |
| Qwen3.5 4B (+4) | 32 | 33.3 / 62.7 | 13.5 / 24.7 | 12.9 / 19.1 |
| Qwen4 35B-A3B | 32 | 35.7 / 64.0 | 14.1 / 24.7 | 13.3 / 19.5 |
| Qwen3.5 27B (+2) | 48 | 40.8 / 73.5 | 17.7 / 29.6 | 14.7 / 24.5 |
| Qwen3.8-Flash-Next 125B-A6B-text | 48 | 45.2 / 76.0 | 16.8 / 31.6 | 15.2 / 24.5 |
| Qwen3.5 122B-A10B (+1) | 64 | 47.8 / 100.2 | 18.3 / 34.8 | 16.7 / 27.5 |
| Qwen3.8 2.4T-A95B | 128 | 79.5 / 220.4 | 27.0 / 52.1 | 25.3 / 44.6 |

Over every model at 4k to 256k tokens:
- forward: 2.3x to 3.9x native's speed (geomean 2.82x), and 0.85x
  `torch.compile`'s time (geomean, up to 0.98x at H = 128 and 256k tokens);
- backward: 2.2x to 4.9x native's speed (geomean 3.18x), and 0.82x
  `torch.compile`'s time (geomean, up to 0.98x at H = 32 and 4k tokens).

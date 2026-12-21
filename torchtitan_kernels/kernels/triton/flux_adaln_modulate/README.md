# kernels/triton/flux_adaln_modulate

The `triton` backend of
[`interfaces.flux_adaln_modulate`](../../../interfaces/flux_adaln_modulate.py):
hand-written Triton kernels (`kernels.py`) for Flux's adaLN modulation,
`(1 + scale) * layer_norm(x) + shift` with a parameter-free LayerNorm (eps
1e-6), run as custom ops by a `TritonOp` (`__init__.py`).

Native runs ATen's vectorized LayerNorm, then three bf16 elementwise ops. Its
backward runs ATen's LayerNorm input gradient on `bf16(g * (1 + scale))`, and
sums `g` and `bf16(g * n)` over L for `shift` and `scale` with ATen's
reduction, as its sum over dim 0 of an `[L, B * D]`. Three kernels:

- Forward: one row per program. ATen's Welford mean and variance in its
  order (`kernels/triton/layernorm_order.py`), then the output, rounded as
  native's ops are. Writes each row's mean and rstd, which the custom op
  saves with `x` and the scale.
- Input gradient: two rows per program, ATen's two row sums
  (`layernorm_order`), then `dx`.
- Modulation gradients: per image and 256 columns, the rows in ATen's column
  order (`kernels/triton/column_sum_order.py`, `column_sum_config(L, B * D)`),
  adding `g` and `bf16(g * n)` with `n` recomputed from `x` and the row's
  mean and rstd. One CTA per sum, as at every Flux call site (fewer than
  1021 tokens per image), writes the bf16 gradients; with several, the
  kernel writes their partials and `column_sum_order.combine` adds them.

Every op rounds as native's does (no fma contraction besides ATen's own,
libdevice's rsqrt without flushing denormals). The launch shapes never change
the bits.

## Inputs

bf16 `x_BLD` `[B, L, D]` and `scale_B1D`, `shift_B1D` `[B, 1, D]` (any
strides with unit stride along D: the last layer's `x` is a slice of the
joint stream, and `scale` and `shift` are chunks of a modulation output), D
a multiple of 512 up to 8192, `x_BLD` 8-byte aligned in its storage if
contiguous (else ATen's LayerNorm takes another path), and at most 2^30
elements (else ATen splits its sums over L for 32-bit indexing). The output
gradient is read as autograd passes it, made contiguous. `kernels.covers`
checks the inputs, and the backend raises `ValueError` on others.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | ATen's LayerNorm order (forward and input gradient), ATen's column order for the sums over L, and native's rounding op by op |
| Batch invariant | yes, as native | the norm's order depends on D; the sums over L depend on B only from 1021 tokens per image (native's too) |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The orders belong to ATen's kernels (the LayerNorm's, read
from their source and SASS, and the reduction's), and the column sum's to
the SM count too. Other torch builds or GPUs can change them. Nothing checks
the target at run time.

Verified bitwise against native on that target (the output and all three
gradients): D in {512, 1024, 1536, 2048, 3072, 4096, 6144, 8192} at B x L in
{1x1, 1x2, 1x3, 1x15, 2x16, 1x17, 3x100, 1x129, 5x200, 16x256, 64x256,
21x768, 1x4096, 2x1100} (2x1100: several CTAs per sum), with contiguous and
sliced `x`, normal inputs (2 seeds) and inputs offset by 100, scaled by 1e4,
and scaled by 1e-30: 784 runs. `tests/test_flux_adaln_modulate.py` checks
each claim at every call site's dims, every call site at 4096 tokens, several
CTAs per sum, and constant rows.

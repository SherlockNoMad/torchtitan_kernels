# kernels/triton/mxfp8_linear_quantize_1x32

The `triton` backend of
[`interfaces.mxfp8_linear_quantize_1x32`](../../../interfaces/mxfp8_linear_quantize_1x32.py):
one hand-written Triton kernel (`kernels.py`) that casts a bf16 `[M, K]` to
MXFP8 GEMM operands in 1x32 blocks, rowwise, colwise or both, and writes
their scales swizzled. It runs as a forward-only custom op (`__init__.py`).

Native runs two to five kernels: a copy of `x` if it isn't contiguous, and
another if M isn't a multiple of 32 (zero-padding to `M_pad = ceil(M / 32) *
32` rows), TorchAO's CUDA cast of the orientations requested, and one TorchAO
Triton launch per orientation that swizzles its scales into the 128 x 4 tiles
`F.scaled_mm` reads (`SWIZZLE_32_4_4`). Inductor can't generate it: the cast
and the swizzle are TorchAO custom ops, so `torch.compile` runs the same
kernels.

This kernel reads `x` once, with TMA, in 32-row tiles (128 columns, or 64
when it casts both orientations), and per tile:

- Scales: each block's amax (NaN and Inf as Inf), times `float32(1 / 448)`,
  rounded up to a power of two from the product's bits (E8M0 RCEIL: byte 0
  for products up to 2^-127, the exponent plus one if any mantissa bit is
  set, 255 for Inf).
- Elements: `x * 2^(127 - e)`, exact, cast to float8_e4m3fn rounding to
  nearest even with saturation (NaN, 0x7F, throughout a block with
  `e = 255`).
- Stores: the rowwise elements row-major (TMA), the colwise elements
  column-major (strides `(1, M_pad)`, 32-byte column segments), and each
  scale straight to its swizzled byte.

The grid covers `x` padded to the scale tiles (128 rows, 128 columns), so a
padding block reads zeros and writes the zero scale native's swizzle pads
with, and padded rows need no copy of `x`. An `x` TMA can't read (column
stride other than 1, rows or base not 16-byte aligned) is copied contiguous
first, as native copies a non-contiguous one. Every launch turns off fp
fusion and denormal flushing.

## Inputs

`covers` takes a bf16 CUDA `[M, K]` (any strides) with M >= 1 and K a
positive multiple of 32, and at least one orientation. Other inputs raise
`ValueError`.

## Numerics

| Backend | Deterministic | Bitwise | Batch invariant |
|---|---|---|---|
| `triton` | yes | yes | no |

Bitwise with native on the validated target: GB300 (sm_103), torch
2.17.0.dev20261215+cu132, Triton 3.9.0, TorchAO 0.19.0.dev20261105. Checked
at every DeepSeek-V3 671B cast at 256, 33, 1 and 4096 tokens; every finite
bf16 magnitude as a block's amax (each E8M0 scale RCEIL can give), rowwise
and colwise; NaN, Inf, the largest bf16, subnormals, -0.0 and values at and
past 448; a column-major `x`; and past 2^31 elements (16,620 and 16,640
tokens of the 129,280-wide LM head gradient, both orientations): all four
outputs, strides included. Not batch invariant, as native isn't: a colwise
block spans 32 tokens.

## Performance

`benchmarks/bench.py mxfp8_linear_quantize_1x32 --tokens 4096 16384 65536`
on GB300: every DeepSeek-V3 671B cast at 4k (the MXFP8 recipe's microbatch),
16k and 64k tokens, 51 cases. Time ratio of the `triton` kernel to
`torch.compile` (which runs native's TorchAO kernels; native is within 1%):

| Cases | geomean | worst |
|---|---:|---:|
| rowwise (9) | 0.918 | 1.010 |
| colwise (9) | 0.973 | 1.001 |
| both (33) | 0.972 | 1.063 |
| 4096 tokens (17) | 0.916 | 1.022 |
| all (51) | 0.963 | 1.063 |

The cast is bandwidth-bound and TorchAO's CUDA kernel already runs near the
copy's rate. This kernel saves the swizzle launches and native's padding
copy, but its colwise stores (32-byte column segments) write slower than the
rowwise ones. Casting both orientations of an `x` of 100M elements or more
runs up to 6% slower than native (17 of those 19 cases are over 1.00); every
other case is within 1% of native's time or below it.

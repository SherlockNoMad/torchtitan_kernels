# kernels/triton/mxfp8_linear_quantize_1x32

The `triton` backend of
[`interfaces.mxfp8_linear_quantize_1x32`](../../../interfaces/mxfp8_linear_quantize_1x32.py):
one hand-written Triton kernel (`kernels.py`, in Gluon, Triton's tile language
with explicit layouts) that casts a bf16 `[M, K]` to MXFP8 GEMM operands in
1x32 blocks, rowwise, colwise or both, and writes their scales swizzled. It
runs as a forward-only custom op (`__init__.py`).

Native runs two to five kernels: a copy of `x` if it isn't contiguous, and
another if M isn't a multiple of 32 (zero-padding to `M_pad = ceil(M / 32) *
32` rows), TorchAO's CUDA cast of the orientations requested, and one TorchAO
Triton launch per orientation that swizzles its scales into the 128 x 4 tiles
`F.scaled_mm` reads (`SWIZZLE_32_4_4`). Inductor can't generate it: the cast
and the swizzle are TorchAO custom ops, so `torch.compile` runs the same
kernels.

This kernel reads `x` once, with TMA, in 128-row, 64-column tiles, one per
program, and reads each tile from shared memory once per orientation: for the
rowwise cast each thread holds whole 32-column blocks of a row, for the
colwise cast whole 32-row blocks of a column pair, so a block's amax and its
cast take no data exchange between threads. Per block:

- Scales: the amax of `|x|`, in bf16, two elements per instruction (NaN if
  any element is NaN), times `float32(1 / 448)`, rounded up to a power of two
  from the product's bits (E8M0 RCEIL: byte 0 for products up to 2^-127, the
  exponent plus one if any mantissa bit is set, 255 for NaN and Inf).
- Elements: `x * 2^(127 - e)` in bf16, two at a time, then cast to
  float8_e4m3fn rounding to nearest even with saturation (NaN, 0x7F,
  throughout a block with `e = 255`). The product is exact down to 2^-126;
  below that e4m3 rounds it, and the float32 product native casts, to the
  same signed zero.
- Stores: both orientations through shared memory and TMA: rowwise
  row-major, colwise transposed into `qdata_col_MK`'s `[K, M_pad]` row-major
  storage; each scale straight to its swizzled byte.

Programs run along K first, so the tiles in flight cover whole rows of `x`:
on GB300 the large casts at 16k and 64k tokens run up to 19% faster than in
an M-first order, whose tiles in flight form column strips. The programs
cover `x` padded to the scale tiles (128 rows, 128 columns), so a padding
block reads zeros and writes the zero scale native's swizzle pads with, and
padded rows need no copy of `x`. An `x` TMA can't read (column stride other
than 1, rows or base not 16-byte aligned) is copied contiguous first, as
native copies a non-contiguous one. Every launch turns off fp fusion and
denormal flushing.

## Inputs

`covers` takes a bf16 CUDA `[M, K]` (any strides) with M >= 1 and K a
positive multiple of 32, and at least one orientation. Other inputs raise
`ValueError`. The kernel needs compute capability 10.0 or later (the bf16x2
to e4m3x2 conversion is sm_100a's), as native's TorchAO cast does.

## Numerics

| Backend | Deterministic | Bitwise | Batch invariant |
|---|---|---|---|
| `triton` | yes | yes | no |

Bitwise with native on the validated target: GB300 (sm_103), torch
2.17.0.dev20261215+cu132, Triton 3.9.0, TorchAO 0.19.0.dev20261105. Checked
at every DeepSeek-V3 671B cast at 256, 33, 1, 4096 and 16384 tokens, and at
65536 tokens for K = 512, 1536 and 7168; at Kimi K3's other casts (K = 96,
128, 3584, 6144, 12288, 33792, 67584 and 163840) at 4096 and 16384 tokens;
every finite bf16 magnitude as a block's amax (each E8M0 scale RCEIL can
give), positive and negative, rowwise and colwise; blocks of bf16
subnormals; NaN, Inf, the largest bf16, -0.0 and values at and past 448; a
column-major `x` and one TMA can't read; and past 2^31 elements (16,620 and
16,640 tokens of the 129,280-wide LM head gradient, both orientations): all
four outputs, strides included. Not batch invariant, as native isn't: a
colwise block spans 32 tokens.

## Performance

`benchmarks/bench.py mxfp8_linear_quantize_1x32 --tokens 4096 16384 65536`
on GB300: every DeepSeek-V3 671B cast at 4k (the MXFP8 recipe's microbatch),
16k and 64k tokens, 51 cases. Time ratio of the `triton` kernel to
`torch.compile` (which runs native's TorchAO kernels) and to the previous
`triton` kernel (32-row tiles in Triton, M first), on one GPU, and the
bytes-weighted fraction of the DRAM roofline (bytes over time over 7928
GB/s):

| Cases | vs torch.compile, geomean | worst | vs previous, geomean | worst | roofline, previous -> now |
|---|---:|---:|---:|---:|---:|
| rowwise (9) | 0.861 | 0.907 | 0.935 | 1.000 | 76% -> 83% |
| colwise (9) | 0.882 | 0.928 | 0.918 | 0.963 | 77% -> 81% |
| both (33) | 0.760 | 0.816 | 0.794 | 0.870 | 65% -> 84% |
| 4096 tokens (17) | 0.756 | 0.875 | 0.848 | 1.000 | 59% -> 72% |
| 16384 tokens (17) | 0.800 | 0.919 | 0.834 | 0.960 | 65% -> 82% |
| 65536 tokens (17) | 0.839 | 0.928 | 0.833 | 0.963 | 67% -> 85% |
| all (51) | 0.798 | 0.928 | 0.838 | 1.000 | 66% -> 84% |

Every case runs faster than native and `torch.compile`. The casts of K =
16384 and wider run at 82 to 89% of the roofline from 16k tokens up (68 to
83% at 4k). The previous kernel cast both orientations at about 65% of the
roofline: one warp per 32 x 64 tile, a byte store per colwise element, and
~20 instructions per element left it issue-bound. This one takes ~8 per
element for both orientations, ~4 for one.

The small casts at 4k tokens (K = 512 to 1536) take 8.7 to 10.8 us here, the
benchmark's floor for a kernel moving a few MB (an empty kernel measures 4.6
us, a 4 MB copy 8.7 us); in a DeepSeek-V3 671B training step's profile, with
nothing flushing L2 first, the previous kernel took 4 to 8 us on them.

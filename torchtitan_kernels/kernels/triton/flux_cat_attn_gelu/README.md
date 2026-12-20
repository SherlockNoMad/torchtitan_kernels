# kernels/triton/flux_cat_attn_gelu

The `triton` backend of
[`interfaces.flux_cat_attn_gelu`](../../../interfaces/flux_cat_attn_gelu.py):
hand-written Triton kernels (`kernels.py`) for Flux's single-stream concat,
`cat(attn_BLD, gelu_tanh(mlp_BLF))` on the last dim, run as custom ops by a
`TritonOp` (`__init__.py`). The interface's default backend.

Native runs ATen's CUDA GELU kernel (fp32 math, some multiply-adds contracted
into fmas by nvcc), then the concat's copy. Its backward passes
`grad_out[..., :D]` to `attn_BLD` as a view and runs ATen's GELU backward on
`grad_out[..., D:]` for `mlp_BLF`. These kernels:

- Forward: one launch. A program writes 8 rows of a 1024-column block of the
  output: a block of `attn_BLD`'s columns (a copy; all 8 rows' loads are
  issued before any store) or of `mlp_BLF`'s (GELU, a loop over the rows
  that Triton software-pipelines 4 deep).
- Backward: one launch, 8 or 16 rows of a 1024-column block of `mlp_BLF`'s
  gradient, pipelined the same way. `attn_BLD`'s gradient is the output
  gradient narrowed to its first D columns (the runtime's `grads` entry
  `("tangent", 0, 2, 0)`): a view of it, as eager's.

```
out [B, L, D + F]:   | attn_BLD (copy)  | gelu(mlp_BLF)                  |
column blocks:       | 0 .. NCA-1       | NCA ..                         |
program:             8 rows x 1024 columns, 16-byte loads and stores
```

Both kernels are bound by instruction issue as much as by DRAM: each loop
step (8 elements per thread) is about 170 SASS instructions forward and 210
backward. `_tanh` is libdevice's `tanhf` (what
Triton 3.9's `libdevice.tanh` calls) written out op for op, so that Triton
pairs its multiply-adds into f32x2 instructions; libdevice's call is scalar.
The written-out `tanh` leaves out libdevice's select of 1 for |x| >= 9.0109,
which its formula already gives: it is identical to `libdevice.tanh` at all
2^32 fp32 inputs on GB300 (checked once, exhaustively). The pipelined loops
keep 4 rows of loads in flight per program through shared memory, where
loads held in registers would cut occupancy.

## Inputs

bf16 `attn_BLD` `[B, L, D]` and `mlp_BLF` `[B, L, F]` with unit stride along
the last dim (any other strides: `mlp_BLF` is the last F columns of
`linear1`'s output) and B, L, D, F >= 1 (`kernels.covers`). The output
gradient is read with its strides (copied first only if its last dim isn't
contiguous). Other inputs raise `ValueError`. Indexing is int64: sizes past
2^31 elements run. Rows load and store as 16-byte vectors when D, F and the
row strides are multiples of 8, as at every Flux call site.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | elementwise, fixed launch shapes |
| Bitwise with native | on the target below: the output and both gradients | ATen's fp32 GELU formulas with fmas exactly where nvcc put them, `enable_fp_fusion=False` (no other fma), libdevice's `tanhf`, `enable_reflect_ftz=False` (subnormals kept); `attn_BLD`'s gradient is the output gradient's own elements |
| Batch invariant | yes | elementwise |

The fma placements are the `inductor_triton` recipe's: the forward's
`x + kKappa * x^3`, and the backward's `1 - t * t` and `1 + 3 * kKappa * x^2`.
The backward adds `0.5 * (1 + t)` to the rest of the derivative as one fma:
halving `1 + t` (0, or at least 2^-24) is exact, so the fma rounds once, as
native's add does.

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Nothing checks the target at run time.

Verified bitwise against native on that target:
- `tests/test_flux_cat_attn_gelu.py`: every finite bf16 value as an MLP input
  (the forward and the MLP gradient are functions of each input element, so
  this covers every input), every recipe's dims, signed zeros and bf16
  subnormals in the MLP input and the output gradient, B or L of 1, D and F
  that aren't multiples of 8 or of the column block, a transposed attention
  output, a contiguous MLP input, and output gradients transposed or with a
  column stride of 2; `attn_BLD`'s gradient is checked to be a view of the
  output gradient;
- flux-debug's dims at 600 images (307k tokens, 2.4 x 10^9 output elements,
  past 2^31): the whole output, and the MLP gradient at the first images,
  around element 2^31 of `mlp_BLF`'s and of the gradient's storage, and the
  last images.

## Performance

`python benchmarks/bench.py flux_cat_attn_gelu --compile-tries 2` on GB300,
GPU time in microseconds at 16k tokens:

| Recipe (dims) | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| flux-dev (L=768 D=3072 F=12288) | 609.7 / 528.9 | 195.1 / 203.3 | 215.5 / 205.3 | 150.2 / 180.7 |
| flux-schnell (L=512 D=3072 F=12288) | 619.1 / 537.1 | 197.1 / 205.3 | 219.6 / 207.4 | 154.0 / 182.8 |
| flux-debug (L=512 D=1536 F=6144) | 313.1 / 272.9 | 102.9 / 107.0 | 113.5 / 109.0 | 81.7 / 96.8 |
| flux-debug CP2 (L=256 D=1536 F=6144) | 313.7 / 272.9 | 102.9 / 107.0 | 113.2 / 109.0 | 81.6 / 96.8 |

At 4k to 256k tokens (16 cases per direction), triton's time as a
fraction, geomean (worst):

| | of native | of torch.compile | of inductor_triton |
|---|---|---|---|
| forward | 0.257x (0.327x) | 0.761x (0.884x) | 0.708x (0.781x) |
| backward | 0.348x (0.413x) | 0.879x (0.942x) | 0.883x (0.934x) |

The worst cases are flux-debug at 4k tokens, where launch and ramp-up
dominate. Fraction of the DRAM roofline (7928 GB/s) over the bytes each
direction moves (forward: both inputs in, the output; backward: the output
gradient's F columns and `mlp_BLF` in, `mlp_BLF`'s gradient), forward and
backward: 82% to 83% at 16k tokens for D = 3072 (78% to 79% for D = 1536),
86% to 89% at 64k and 256k tokens; the bench's elementwise reference
(`torch.neg` over 2 GiB) reaches 88%. `torch.compile` reaches 58% to 67%
forward and 71% to 77% backward there. Host time per forward call: about 36 us.

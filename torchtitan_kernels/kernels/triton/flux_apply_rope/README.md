# kernels/triton/flux_apply_rope

The `triton` backend of
[`interfaces.flux_apply_rope`](../../../interfaces/flux_apply_rope.py):
hand-written Triton kernels (`kernels.py`) for Flux's RoPE, which rotates
each channel pair of the queries and keys by its 2x2 matrix
`M = freqs_cis[b, l, 0, p]`, run as custom ops by a `TritonOp`
(`__init__.py`). The interface's default backend.

Native promotes `x` and `M` to fp32 and computes
`out[2p + i] = M[i, 0] * x[2p] + M[i, 1] * x[2p + 1]`: each product rounded
to fp32, then the sum, then the result to bf16. Its backward is the
transpose, `M[0, j] * g[2p] + M[1, j] * g[2p + 1]`, rounded the same way,
plus the +0 that the select backward of the pair's other channel fills in
(so a -0 gradient comes out +0). These kernels:

- Forward: one launch for both tensors. A program takes 16 (token, head)
  rows: TB tokens by HB heads, with HB the largest power of two up to 8 that
  divides H (8 for H = 24, 4 for H = 12). It loads each token's 64 matrices
  once for its heads of the queries and the keys, and loads and stores rows
  of 128 channels as 16-byte vectors; a channel pair sits in one thread and
  splits in registers. A token's head blocks run as consecutive programs, so
  its `freqs_cis` comes from DRAM once.
- Backward: the same, with the transposed matrices and the +0.

```
program (token block, head block): TB = 16 / HB tokens x HB heads

freqs_cis [TB, 64, 2, 2] --load once--> M[p, i, j] in registers
xq [TB, HB, 128] --16 B vectors--> (x[2p], x[2p+1]) pairs --rotate--> out_q
xk [TB, HB, 128] --16 B vectors--> (x[2p], x[2p+1]) pairs --rotate--> out_k
```

## Inputs

Contiguous bf16 `xq` and `xk` of one shape `[B, L, H, 128]` with B, L and
H >= 1 (any H: Flux's 24 and 12, odd ones in blocks of one head), and a
contiguous bf16 or fp32 `freqs_cis` `[B, L, 1, 64, 2, 2]` that takes no
gradient (`kernels.covers`). Every Flux call site passes these: FSDP casts
`freqs_cis` to bf16 in every recipe, and `EmbedND` builds it in fp32. Other
inputs raise `ValueError`. Indexing is int64: sizes past 2^31 elements run.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below, both outputs and both gradients | native's rounding op by op: no fma (`enable_fp_fusion=False`), fp32 denormals kept (`enable_reflect_ftz=False`), the backward's +0 |
| Batch invariant | yes | elementwise: each token is computed alone |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Nothing checks the target at run time.

Verified bitwise against native on that target, forward and both gradients,
for both `freqs_cis` dtypes:
- `tests/test_flux_apply_rope.py`: every recipe's dims and the shapes no
  recipe uses, with `freqs_cis` from Flux's position ids (whose text tokens'
  identity matrices hold -0.0) and signed zeros in the inputs and output
  gradients; and a sweep over B, L or H of 1, each head-block width, inputs
  and output gradients from 2^-120 to 2^120 (fp32 denormal products),
  random matrices with signed zeros, all -0 output gradients, and sliced
  output gradients;
- flux-dev's dims at 1366 images (2^20 + 768 tokens, 3.2 x 10^9 elements
  per tensor, past 2^31), with random matrices: the first images, the images
  around element 2^31, and the last images.

## Performance

`python benchmarks/bench.py flux_apply_rope --compile-tries 2` on GB300,
GPU time in microseconds at 16k tokens (bf16 `freqs_cis`, as the recipes
run):

| Recipe (dims) | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| flux-dev (L=768 H=24) | 1181.5 / 2456.3 | 119.3 / 153.0 | 115.2 / 109.0 | 64.1 / 65.6 |
| flux-schnell (L=512 H=24) | 1199.1 / 2495.6 | 122.4 / 154.7 | 117.2 / 109.9 | 64.6 / 65.9 |
| flux-debug (L=512 H=12) | 617.4 / 1256.0 | 66.0 / 80.4 | 64.0 / 60.0 | 37.5 / 37.4 |
| flux-debug CP2 (L=256 H=12) | 616.9 / 1256.6 | 66.1 / 80.5 | 64.0 / 60.3 | 37.6 / 37.4 |

At 4k to 256k tokens (16 cases per direction), triton's time as a
fraction, geomean (worst):

| | of native | of torch.compile | of inductor_triton |
|---|---|---|---|
| forward | 0.059x (0.095x) | 0.560x (0.707x) | 0.576x (0.707x) |
| backward | 0.029x (0.047x) | 0.449x (0.591x) | 0.605x (0.707x) |

Both directions move 88% to 91% of the DRAM roofline (7928 GB/s) at 64k
and 256k tokens for H = 24 (84% to 90% for H = 12), and 78% to 80% at 16k
(71% for H = 12): about what `torch.neg` reaches over the same bytes on
GB300. With fp32 `freqs_cis` the kernels take at most 5% longer than with
bf16. Host time per forward call: about 35 us.

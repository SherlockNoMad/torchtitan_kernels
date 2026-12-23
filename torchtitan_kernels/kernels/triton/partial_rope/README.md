# kernels/triton/partial_rope

The `triton` backend of
[`interfaces.partial_rope`](../../../interfaces/partial_rope.py): a
hand-written Triton kernel (`kernels.py`) that rotates the first R channels of
each query and key head by its token's cos/sin values, gathered from the fp32
MRoPE cache by position (text `[T]` or multimodal `[T, 3]` positions), and
copies the other channels, forward; and computes the query's and key's
gradients, backward.

Native upcasts the rotary channels to fp32, gathers the cache rows (with
multimodal positions it assembles each row from the temporal, height and
width rows as `mrope_section` assigns the columns), computes
`x * cos + cat(-x2, x1) * sin` with each op rounded, casts back and
concatenates the unrotated channels. The `inductor_triton` backend runs four
kernels each way (the query's and key's rotary channels, then their copies),
each element on its own: at RL's token counts the launches dominate (15-21
us at 16 to 1024 tokens against this kernel's 9-15).

This kernel runs one launch each way for the query and the key (the query's
programs, then the key's):
- a program takes BLOCK_H heads (the largest power of 2 dividing the head
  count, up to 16) of BLOCK_T tokens, 16 rows with 16 heads or with 8 of a
  larger head count (Qwen3.5 27B's 24 query heads), else 8, with 2 warps
  (the best of a sweep of rules over every model's layout at 16 to 256k
  tokens: rows of the query's and the key's programs, warps, heads per step
  and per program);
- it loads each of its tokens' cos/sin values once (4 per column pair: cos
  and sin of the column and of its partner, each from the row the column's
  position picks), then the heads' two rotary halves and their unrotated
  channels in 16-byte vectors, and stores whole rows;
- the query and key are read in place at any token and head stride with
  contiguous heads; other layouts are copied to contiguous first;
- offsets are int32 within a program, from its first token's int64 offset,
  so any size runs (2^31 elements and more);
- after its first call with a given specialization (the tensors' 16-byte
  alignment, the integers' Triton flags and the constants) it launches as
  the compiled kernel, without `JITFunction.run`'s per-call specialization:
  about 20 us less host time per call, at compile's.

Each position is checked on the device as eager indexing checks it: a
negative position counts from the cache's end, and one outside `[-P, P)`
stops the program with a device-side assert (Triton's `debug` option, with
no other checks).

The backward is the same kernel with the backward's formula (below). A
`TritonOp` (`__init__.py`) runs it as custom ops and saves only the positions
and the cache (no copies): the backward gathers the values again.

## Inputs

CUDA tensors on one device: a bf16 query `[T, N, D]` and key `[T, K, D]`, any
strides (read in place when each head's D columns are contiguous),
contiguous int64 positions `[T]` or `[T, 3]`, and a contiguous fp32
`cache_PC` `[P, 2R]` (cos then sin) that takes no gradient, R even and at
most D; with multimodal positions, an `mrope_section` whose height and width
columns (`3 i + 1`, `3 i + 2`) fall in the first R / 2, as native's indexing
needs. That is what every model passes (`mrope_section = (11, 11, 10)`, R =
64, D = 256). `kernels.covers` checks them; the interface raises `ValueError`
for other inputs (no positions, other dtypes, a cache that requires grad).
Any T, N and K (1 included).

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | each output element is computed alone, no atomics |
| Bitwise with native | yes, both outputs and both gradients | native's ops in its order, each rounded in fp32 (no fma), cast once to bf16, the unrotated channels copied bit for bit (below) |
| Batch invariant | yes | elementwise: each token is computed alone |

Per column pair (j, j + F), F = R / 2, with the cache values of column j and
j + F (`c = cos[j]`, `c' = cos[j + F]`, `s = sin[j]`, `s' = sin[j + F]`,
from the row column j's position picks) and x (or the output gradient g)
widened to fp32:

    forward:   out[j]     = x[j] * c + (-x[j + F]) * s
               out[j + F] = x[j + F] * c' + x[j] * s'
               out[R:]    = x[R:]  (the bits)
    backward:  dx[j]      = bf16((g[j + F] * s' + 0.0) + g[j] * c) + 0.0
               dx[j + F]  = bf16((-(g[j] * s) + 0.0) + g[j + F] * c') + 0.0
               dx[R:]     = g[R:] + 0.0

each cast once to bf16 (round to nearest even). Native's backward, from
autograd, adds the zero-padded gradients of `cat`'s two halves inside the
rotation, and of each head's two slices (rotary and unrotated) after it:
every `+ 0.0` turns a -0 into +0 (`test_triton_zero_gradients`).

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. Nothing checks the target at run time.

Verified on that target against native, every bit compared, forward and
backward, query and key: 198 runs, none differing, over every model's
layout (N / K of 6 / 1, 8 / 1, 8 / 2, 16 / 1, 16 / 2, 16 / 4, 24 / 4, 32 / 2
and 64 / 4) at 1, 2, 16, 129, 1000, 4096 and 65536 tokens with text and
multimodal positions; inputs and output gradients a fifth of whose values
are +-0, +-inf, NaN, +-1e-40 (subnormal) or +-3e38; packed and negative
positions. `tests/test_partial_rope.py` checks the claims at every model's
dims, text and multimodal, and a misaligned query, a key at an odd head
stride, a non-contiguous key, non-contiguous output gradients, negative
positions and -0 gradients.

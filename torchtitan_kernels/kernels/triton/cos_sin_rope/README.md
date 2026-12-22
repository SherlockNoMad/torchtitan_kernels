# kernels/triton/cos_sin_rope

The `triton` backend of
[`interfaces.cos_sin_rope`](../../../interfaces/cos_sin_rope.py): a
hand-written Triton kernel (`kernels.py`) that rotates the query and key by
each token's row of the fp32 cos/sin RoPE cache, gathered by position,
forward, and computes their gradients, backward.

Native upcasts each tensor to fp32, gathers the cache rows, computes
`x * cos + cat(-x2, x1) * sin` with each op rounded and casts back. The
`inductor_triton` backend runs one kernel per tensor each way and computes
each output element on its own, with masked loads of its partner element and
of both cache values. With fp32 rope math and index arithmetic per element,
it needs SM cycles per byte: in Qwen3 235B's step (the GPU at its power cap
after the GEMMs) its backward takes 217 us per call against 173 us in bench.

This kernel runs one launch each way for the query and the key (the query's
programs, then the key's):
- a thread takes 8 or 16 consecutive columns of a head's first half and their
  partners in its second half (16-byte loads), so each pair's two outputs
  come from one load of each element;
- a program takes BLOCK_T tokens and all their heads, BLOCK_H heads per step
  (the largest power of 2 dividing the head count, up to 4 or 16): it loads
  each token's 4 cache values per column pair once (cos and sin of the column
  and of its partner) and reuses them for every head. With 512 column pairs
  per query token or fewer, 2 warps of 8 pairs per thread and up to 4 heads
  per step; above, 1 warp of 16 pairs per thread and up to 16 heads per step
  (the best of five launch rules over every model's layout at 4k to 64k
  tokens). With fewer than 1024 token blocks (RL's short calls), a program
  takes one step's heads, for more programs;
- the query and key are read in place at any token and head stride with
  contiguous heads (the first R columns of wider heads, as Qwen3.5's
  `partial_rope` passes them); other layouts are copied to contiguous first;
- offsets are int32 within a program, from its first token's int64 offset,
  so any size runs (2^31 elements and more).

Each position is checked on the device as eager indexing checks it: a
negative position counts from the cache's end, and one outside `[-P, P)`
stops the program with a device-side assert (Triton's `debug` option, with
no other checks).

The backward is the same kernel with the backward's formula (below). A
`TritonOp` (`__init__.py`) runs it as custom ops and saves only the positions
and the cache (no copies): the backward gathers the rows again.

## Inputs

CUDA tensors on one device: a bf16 query `[T, N, R]` and key `[T, K, R]` (or
None) with R even, any strides (read in place when each head's R columns are
contiguous), contiguous int64 `positions_T` `[T]`, and a contiguous fp32
`cache_PC` `[P, 2R]` (cos then sin) that takes no gradient. That is what every
model passes. `kernels.covers` checks them; the interface raises
`ValueError` for other inputs (no positions, other dtypes, a cache that
requires grad). Any T, N, K (1 included) and even R.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | each output element is computed alone, no atomics |
| Bitwise with native | yes, both outputs and both gradients | native's ops in its order, each rounded in fp32 (no fma), cast once to bf16 (below) |
| Batch invariant | yes | elementwise: each token is computed alone |

Per column pair (j, j + F), F = R / 2, with token t's row of the cache at
`p = positions_T[t]`, `c = cos[p, j]`, `c' = cos[p, j + F]`, `s = sin[p, j]`,
`s' = sin[p, j + F]`, and x (or the output gradient g) widened to fp32:

    forward:   out[j]     = x[j] * c + (-x[j + F]) * s
               out[j + F] = x[j + F] * c' + x[j] * s'
    backward:  dx[j]      = (g[j + F] * s' + 0.0) + g[j] * c
               dx[j + F]  = (-(g[j] * s) + 0.0) + g[j + F] * c'

Native's backward, from autograd, adds the two zero-padded slice gradients of
`cat` (one is +0 at each column) before the cos term: the `+ 0.0` turns a -0
into +0 (`test_triton_zero_gradients` fails without it).

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. Nothing checks the target at run time.

Verified on that target against native, every bit compared, forward and
backward, query and key: 447 runs, none differing, over every model's
call-site layout and 7 others (R in {2, 6, 32, 64, 96, 128}, heads 64 to 256
wide with odd strides, 1 to 64 heads, with and without a key) at 1 to 65536
tokens and once past 2^31 elements; normal values and values with +-0,
subnormals, +-3e38, +-inf and NaN; torchtitan's cache, a random one with
+-0 and subnormals, and exact quarter turns; packed and negative positions;
a misaligned query and non-contiguous output gradients.
`tests/test_cos_sin_rope.py` checks the claims at every model's dims.

# kernels/triton/complex_rope

The `triton` backend of
[`interfaces.complex_rope`](../../../interfaces/complex_rope.py): a
hand-written Triton kernel (`kernels.py`) that rotates the query and key by
each token's row of the complex RoPE cache, gathered by position, forward,
and their gradients by the conjugate rotation, backward.

Native upcasts each tensor to fp32, gathers the cache rows, multiplies as
complex64 and casts the product back, through fp32 intermediates. The
`inductor_triton` backend runs one kernel per tensor plus one that saves the
gathered rows, forward, and computes each output element on its own (with
masked loads of both elements of its pair and both cache values): it moves
35% (forward) and 63% (backward) of the DRAM roofline.

This kernel runs one launch each way for the query and the key (the query's
programs, then the key's):
- each bf16 pair `(x[2j], x[2j + 1])` is loaded as one int32 and each
  complex64 cache entry as one int64; a bf16 widens to fp32 exactly by
  moving its bits to the high half, so the pair's two fp32 values are a
  shift and a mask of the int32, and the two bf16 results are packed back
  into one int32;
- a program takes 8 pairs per thread (two 16-byte loads), with 2 warps for
  a query of up to 512 pairs per token and 4 above (the best of a sweep of
  tile shapes over the models' dims): 512 or 1024 consecutive pairs of one
  token (16 of Llama 3 405B's 128 query heads), or several whole tokens
  when a token has fewer, so its rows are contiguous and a token's cache
  row, loaded for each head, comes from L1;
- the query and key are read in place at any token and head stride with
  contiguous rows of whole pairs (the last R columns of wider rows, as MLA
  and DeepSeek-V4 pass them); other layouts are copied to contiguous first;
- the input loads are issued before the position and the cache row it
  selects (a dependent load), which keeps both in flight: up to 11% shorter
  than the other order at 64k tokens;
- offsets are int32 within a program, from its first token's int64 offset,
  so any size runs (2^31 elements and more).

Each position is checked on the device as eager indexing checks it: a
negative position counts from the cache's end, and one outside `[-P, P)`
stops the program with a device-side assert (Triton's `debug` option, with
no other checks).

The backward is the same kernel with the cache's sine negated, as eager's
`grad * cache.conj()`. A `TritonOp` (`__init__.py`) runs it as custom ops and
saves the positions and the cache (no copies). A call of up to 2^18 pairs
over the query and key that takes a gradient also writes each token's cache
row in the forward (`[T, R / 2]` complex64, as native saves its gathered
rows), and its backward reads the rows rather than gathering them by
position: that backward is latency bound, and the gather adds a dependent
load (DeepSeek-V4's compressor at 4k tokens: median 6.7 us with the rows,
7.0 to 7.9 us gathering). Above that, gathering from the cache (1 or 2 MB at
a 4k context, in L2) is faster than reading the rows (at 32k tokens: 10.4
us with the rows, 8.7 us gathering).

## Inputs

CUDA tensors on one device: a bf16 query `[T, N, R]` and key `[T, K, R]` (or
None) with R even, any strides (read in place when each head's R columns
are contiguous whole pairs, 4-byte aligned), contiguous int64 `positions_T`
`[T]`, and a contiguous complex64 `cache_PF` `[P, R / 2]` that takes no
gradient; `inverse` either way. That is what every model passes.
`kernels.covers` checks them; the interface raises `ValueError` for other
inputs (no positions, other dtypes, a cache that requires grad). Any T, N, K
(1 included) and even R.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | each output element is computed alone, no atomics |
| Bitwise with native | yes, both outputs and both gradients | eager CUDA's complex multiply: `out[2j] = fma(x[2j], c, -(x[2j + 1] * s))`, `out[2j + 1] = fma(x[2j + 1], c, x[2j] * s)` in fp32, cast once to bf16 (round to nearest even); `-s` with `inverse` and in the backward (not both) |
| Batch invariant | yes | elementwise: each token is computed alone |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. Nothing checks the target at run time.

Verified on that target against native, every bit compared, forward and
backward, query and key: 27063 runs, none differing, over every model's
call-site layout and 12 others (R from 2 to 128, 96 included, rows up to
576 wide, 1 to 40 heads, with and without a key, `inverse` with and without
a key), at 13 token counts (1, 2, 7, 16, 64, 255, 256, 1024, 2048, 4097,
8191, 8192 and 65536), 3 seeds, 2 kinds of values (normal; a mix of signed
zeros, bf16 denormals, values near bf16's largest whose rotations overflow,
magnitudes over the whole range, inf, -inf and NaN) and 4 caches (as
`ComplexRoPE` builds it, random angles, random angles and magnitudes, and
exact quarter turns with signed-zero parts), gathered at packed, random and
negative positions; each run three times, with the backward gathering by
position, reading the forward's rows, and as the size picks. In the same
runs, the product without eager's FMAs differs from native in 4392 of 8640
(2208 of 3240 with normal values and a non-trivial cache). Also equal to
the `inductor_triton` backend wherever it runs (7476 runs per pass), and to
native past 2^31 elements: Llama 3 405B's query at 2^17 + 3 tokens (2^31 +
49152 elements) and DeepSeek-V3's query rows at 2^17 + 5 tokens (3.2e9
elements of storage), forward and backward. An out-of-range position
(4096, -4097 or 10^9 with a 4096-row cache) stops the program with the
device-side assert.

`tests/test_complex_rope.py` checks each claim at the test cases and every
model at 4096 tokens, inputs that start off a 4-byte boundary or have odd
strides (copied first), strided output gradients, negative positions, what
the backward saves, and that every model's layout is read in place.

## Performance

`python benchmarks/bench.py complex_rope` on GB300, microseconds at 16k
tokens (the best of two runs each, `inductor_triton` measured before and
after `triton` on the same GPU):

| Models | Dims | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|---|
| Llama 3 1B | N=32 K=8 R=64 | 147.9 / 148.9 | 146.3 / 146.0 | 70.1 / 61.9 | 32.2 / 31.9 |
| Llama 3 3B | N=24 K=8 R=128 | 235.1 / 235.9 | 231.9 / 232.1 | 143.8 / 110.7 | 47.6 / 47.6 |
| Llama 3 8B | N=32 K=8 R=128 | 287.4 / 289.5 | 286.1 / 285.3 | 129.3 / 113.1 | 55.8 / 55.8 |
| Llama 3 70B | N=64 K=8 R=128 | 502.0 / 505.0 | 499.3 / 500.3 | 211.3 / 188.9 | 93.2 / 93.4 |
| Llama 3 70B (TP8) | N=8 K=1 R=128 | 77.8 / 78.9 | 76.3 / 74.5 | 51.7 / 37.3 | 18.9 / 18.9 |
| Llama 3 405B | N=128 K=8 R=128 | 930.2 / 933.1 | 927.0 / 927.6 | 374.0 / 340.5 | 168.5 / 168.6 |
| DeepSeek-V3 16B (+2) | N=16 K=1 R=64 | 101.4 / 74.8 | 71.7 / 70.2 | 37.4 / 31.4 | 18.9 / 17.8 |
| DeepSeek-V3 671B (+1) | N=128 K=1 R=64 | 665.0 / 453.1 | 450.3 / 450.1 | 182.8 / 158.2 | 84.1 / 84.3 |
| Kimi K2.7 Kimi-K2.5 | N=64 K=1 R=64 | 345.2 / 240.0 | 238.0 / 235.7 | 99.4 / 86.5 | 46.8 / 47.6 |
| DeepSeek-V4 deepseek_v4_flash attention | N=64 K=1 R=64 | 346.2 / 240.1 | 238.1 / 236.1 | 100.8 / 86.5 | 47.6 / 47.0 |
| DeepSeek-V4 deepseek_v4_flash attention output | N=64 R=64 | 338.5 / 226.9 | 231.9 / 225.8 | 143.4 / 82.4 | 47.1 / 46.1 |
| DeepSeek-V4 deepseek_v4_pro indexer (+1) | N=64 R=64 | 334.3 / 229.9 | 228.0 / 228.3 | 92.6 / 82.4 | 45.5 / 45.8 |
| DeepSeek-V4 deepseek_v4_pro compressor (+1) | N=1 R=64 | 16.9 / 16.4 | 15.1 / 14.8 | 12.8 / 8.7 | 8.7 / 8.7 |
| DeepSeek-V4 deepseek_v4_pro attention | N=128 K=1 R=64 | 666.1 / 454.4 | 452.7 / 449.0 | 184.8 / 158.2 | 86.1 / 84.5 |
| DeepSeek-V4 deepseek_v4_pro attention output | N=128 R=64 | 658.0 / 440.8 | 446.4 / 439.7 | 269.2 / 154.4 | 84.5 / 82.9 |
| Muse Glimmer 30B | N=32 K=2 R=128 | 248.3 / 250.2 | 247.1 / 245.1 | 105.0 / 95.3 | 49.7 / 49.4 |
| Muse Spark 816B-A42B | N=128 K=16 R=64 | 499.4 / 501.5 | 497.7 / 496.4 | 195.6 / 182.8 | 92.7 / 92.8 |
| Muse Spark 816B-A42B (TP4) | N=32 K=4 R=64 | 137.9 / 138.5 | 137.7 / 135.7 | 62.3 / 56.7 | 29.2 / 29.2 |
| Muse Spark 816B-A42B (TP8) | N=16 K=2 R=64 | 76.3 / 76.4 | 74.2 / 74.2 | 37.4 / 33.3 | 18.9 / 18.9 |

Over every model's dims at 4k to 256k tokens (96 cases each way):
- forward: 1.09x to 4.35x `inductor_triton`'s speed (geomean 2.26x), 1.73x
  to 8.5x native's (5.59x) and 1.49x to 5.74x `torch.compile`'s (4.52x);
- backward: 1.00x to 2.56x `inductor_triton`'s speed (geomean 1.85x),
  1.88x to 6.01x native's (4.66x) and 1.70x to 5.78x `torch.compile`'s
  (4.54x). The 1.00x are DeepSeek-V4's compressor (0.5 and 2 MB per
  tensor) at 4k and 16k tokens, where both kernels are latency bound at the
  same times (6.6 and 8.7 us, to 0.01 us over 12 alternating runs).

The forward moves 83% of the DRAM roofline (`inductor_triton`: 35%),
time-weighted over the cases at 16k to 64k tokens, and 85% to 90% at Llama
3 405B and Muse Glimmer 30B from 64k tokens, near what a plain elementwise
kernel moves (88%). The backward moves the same bytes (the
output gradients in, the gradients out) in the same time; bench counts the
inputs too for it, which this backward doesn't read.

The RL generator's forward (`--regime rl`, 16 to 8192 tokens, under
inference mode): 1.28x to 3.08x `inductor_triton`'s speed (geomean 1.74x),
1.79x to 7.35x native's (3.17x) and 1.62x to 5.26x `torch.compile`'s
(2.77x).

Host time per forward call (bench's `host_fwd_us`, no autograd, the
fastest of the runs): 54 us without a key and 62 to 63 us with one, against
62 to 65 us and 87 to 92 us for `inductor_triton` and 67 to 83 us and 111
to 118 us for native.

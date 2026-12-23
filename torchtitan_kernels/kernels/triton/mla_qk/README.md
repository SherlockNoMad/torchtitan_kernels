# kernels/triton/mla_qk

The `triton` backend of
[`interfaces.mla_qk`](../../../interfaces/mla_qk.py): a hand-written Triton
kernel (`kernels.py`) that copies each query head's N nope columns and
rotates its R rope columns and the head-shared rope key by each token's row
of the complex RoPE cache, gathered by position, forward, and does the same
with the conjugate rotation to the output gradients, backward.

Native splits the query, upcasts the rope columns and the key to fp32,
gathers the cache rows, multiplies as complex64, casts back and
concatenates the query, through fp32 intermediates. The `inductor_triton`
backend runs four kernels forward and computes each output element on its
own, with int64 index math that divides by runtime sizes: it moves 50% (forward) of the DRAM roofline at
Kimi-VL's shape after an L2 flush, and 40% right after GEMMs, where the GPU
runs at its power cap and a lower SM clock.

This kernel is one launch each way for the query and the key:
- a program takes 16 query rows (one head of one token) on 2 warps: whole
  tokens when a token has at most 16 heads (one token for DeepSeek-V3 16B,
  moonlight and Kimi-VL), else 16 heads of one token; the first head block
  of a token also rotates its key, from the same cache row;
- each thread loads four 16-byte vectors of nope columns and two of rope
  pairs (8 bf16 pairs); every bf16 pair is one int32 and every complex64
  cache entry one int64; a bf16 widens to fp32 exactly by moving its bits to
  the high half, so a pair's two fp32 values are a shift and a mask of the
  int32, and `cvt.rn.bf16x2.f32` rounds and packs both results in one
  instruction;
- the head count, widths and (for a contiguous query) strides are
  constants, so the index math has no division and the loads and stores
  take immediate offsets; a last block past the final token repeats it
  instead of masking (its extra lanes store the same values);
- the input loads are issued before the position and the cache row it
  selects (a dependent load): the position check's barrier keeps the
  compiler from sinking the nope loads to their stores (with the check after
  the stores they sink, and the kernel takes 4% to 10% longer after GEMMs
  at 16k to 128k tokens);
- offsets are int32 within a program, from its first token's int64 offset,
  so any size runs (2^31 elements and more).

The query and key are read in place at any token and head stride with
contiguous rows of whole pairs (the rope key as the last R columns of
wkv_a's output, as the models pass it); other layouts are copied to
contiguous first. The backward is the same kernel with the cache's sine
negated, as eager's `grad * cache.conj()`. A `TritonOp` (`__init__.py`) runs
it as custom ops and saves only the positions and the cache (no copies).

Each position is checked on the device as eager indexing checks it: a
negative position counts from the cache's end, and one outside `[-P, P)`
stops the program with a device-side assert (Triton's `debug` option, with
no other checks).

The rotation is `kernels/triton/complex_rope`'s arithmetic, in the same
order. Blackwell's packed `mul.rn.f32x2` / `fma.rn.f32x2` (as
`attention_residual` uses) give the same bits but no fewer instructions:
the complex multiply's cross terms need each pair swapped into another
register pair, and the moves cost what the packed math saves.

## Inputs

CUDA tensors on one device: a bf16 query `[T, H, N + R]` and rope key
`[T, R]` with N and R even and R > 0, any strides (read in place when each
row is contiguous whole pairs, 4-byte aligned); contiguous int64
`positions_T` `[T]`, or None (token t takes the cache's row t, T at most
P); and a contiguous complex64 `cache_PF` `[P, R / 2]` that takes no
gradient. Any T and H > 0 (1 included). That covers every model's call.
`kernels.covers` checks them; the interface raises `ValueError` for other
inputs (other dtypes, odd N, a cache that requires grad).

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | each output element is computed alone, no atomics |
| Bitwise with native | yes, both outputs and both gradients | nope columns copied; rope pairs as eager CUDA's complex multiply: `out[2j] = fma(x[2j], c, -(x[2j + 1] * s))`, `out[2j + 1] = fma(x[2j + 1], c, x[2j] * s)` in fp32, rounded once to bf16 (round to nearest even); `-s` in the backward |
| Batch invariant | yes | elementwise: each token is computed alone |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. Nothing checks the target at run time.

Verified on that target against native, every bit compared, forward and
backward, query and key: 21924 runs, none differing, over every model's
dims (H = 16, 64 and 128 heads; N = 128, R = 64) and 9 others (1, 2, 3, 4,
5, 8, 33 and 40 heads; N from 0 to 256, R from 2 to 128, widths that aren't
powers of 2 included), at 12 token counts (1, 2, 7, 16, 64, 255, 256, 1024,
2048, 4097, 8191 and 8192, and 65536 for the models' dims), 3 seeds (2 for
the other dims), 2 kinds of values in the query, key and output gradients
(normal; a mix of signed zeros, bf16 denormals, values near bf16's largest
whose rotations overflow, magnitudes over the whole range, inf, -inf and
NaN), 3 caches (as `ComplexRoPE` builds it, random angles and magnitudes,
and exact quarter turns with signed-zero parts) and 4 kinds of positions
(packed, random, negative, and none), with the query contiguous, with
padded rows (read in place, with transposed output gradients) and one
element off a 4-byte boundary (copied). In the same runs, the rotation
without eager's FMAs differs from native in 4287 of 7308 (normal values, a
non-trivial cache), so the check would catch the wrong formula. Also equal
to the `inductor_triton` backend wherever it runs (2628 runs), and to
native past 2^31 elements: DeepSeek-V3's query at 2^17 + 5 tokens and
Kimi-VL's at 2^20 + 3 tokens (3.2e9 elements each), forward and backward.
An out-of-range position (4096, -4097 or 10^9 with a 4096-row cache) stops
the program with the device-side assert.

`tests/test_mla_qk.py` checks each claim at the test cases and every model
at 4096 tokens, and adds calls without positions, every model's layout read
in place, a misaligned query, an odd key stride, padded query rows and
strided output gradients, random, negative and absent positions over three
caches and three cache lengths, extreme values, widths and head counts no
model uses, and what the backward saves.

## Performance

`python benchmarks/bench.py mla_qk` on GB300 (L2 flushed before each
call), microseconds, forward / backward, `inductor_triton` measured before
and after `triton` on the same GPU (their mean):

| Models | Dims | Tokens | native | torch.compile | inductor_triton | triton |
|---|---|---|---|---|---|---|
| DeepSeek-V3 16B, Kimi K2.7 moonlight and Kimi-VL | H=16 | 4k | 88.8 / 90.6 | 33.5 / 33.2 | 27.3 / 24.8 | 15.1 / 15.2 |
| | | 16k | 297.8 / 298.6 | 93.0 / 92.8 | 66.3 / 68.3 | 37.6 / 37.7 |
| | | 64k | 1132.5 / 1129.8 | 319.7 / 320.3 | 213.2 / 242.4 | 125.3 / 125.1 |
| Kimi K2.7 Kimi-K2.5 | H=64 | 4k | 295.0 / 293.4 | 91.2 / 90.8 | 60.8 / 66.8 | 37.4 / 37.5 |
| | | 16k | 1115.1 / 1116.8 | 310.2 / 310.2 | 195.2 / 236.3 | 123.0 / 122.5 |
| | | 64k | 4385.7 / 4379.8 | 1177.3 / 1176.8 | 732.3 / 912.5 | 462.8 / 463.1 |
| DeepSeek-V3 236B and 671B | H=128 | 4k | 569.4 / 568.0 | 165.3 / 163.3 | 104.7 / 122.9 | 65.5 / 65.3 |
| | | 16k | 2198.5 / 2196.4 | 596.5 / 595.5 | 368.0 / 459.5 | 235.2 / 235.2 |
| | | 64k | 8725.6 / 8705.0 | 2316.6 / 2317.6 | 1425.7 / 1805.6 | 912.3 / 912.5 |

Over these 9 cases, 1.56x to 1.81x `inductor_triton`'s speed forward
(geomean 1.64x) and 1.63x to 1.98x backward (1.87x); 2.2x to 2.6x
`torch.compile`'s and 5.9x to 9.6x native's. The forward moves 86.5% of the
DRAM roofline, bytes-weighted (`inductor_triton`: 54.6%), and 89% at 64k
tokens with 64 or 128 heads, about what a plain elementwise kernel moves
(88%). At 4k and 16k tokens with 16 heads it is as fast as ATen's `neg`
over the same bytes (15.0 and 39.7 us in a separate run), the floor for a
kernel of that size after the flush. The backward moves the same bytes (the output
gradients in, the gradients out) in the same time; bench's backward column
also counts the inputs, which it doesn't read.

Right after ~30 ms of bf16 GEMMs, with the GPU at its power cap (the
condition a model step runs it in), `inductor_triton` takes 1.1x to 1.4x
its time above and this kernel 0.84x to 0.99x of its own: 2.11x
`inductor_triton`'s speed forward (geomean, 1.95x to 2.35x) and 2.82x
backward (2.45x to 2.90x), 88.7% of the roofline bytes-weighted
(`inductor_triton`: 44.4%).

Kimi-VL's training shape (131072 tokens, 16 heads), which bench's token
counts don't include:

| | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|
| L2 flushed | 412.0 / 473.9 | 240.1 / 240.1 |
| after GEMMs | 518.3 / 672.4 | 234.8 / 234.6 |

that is 86.5% (88.5% after GEMMs) of the roofline, against 50% (40%).

Host time per forward call (bench's `host_fwd_us`): 61 to 65 us, against
110 to 131 us for `inductor_triton`.

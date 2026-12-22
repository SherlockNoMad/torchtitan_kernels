# kernels/triton/gdn_split_in_proj

The `triton` backend of
[`interfaces.gdn_split_in_proj`](../../../interfaces/gdn_split_in_proj.py):
a hand-written Triton kernel (`kernels.py`) that copies each key head's six
sections of `projected_TC` (`[q K | k K | v E | z E | a R | b R]`) into
`mixed_qkv_TQ`, `gate_THV`, `a_TH` and `b_TH`, forward, and the four output
gradients back into `projected_TC`'s gradient, backward. Each section is a
contiguous run of its width in its source and in its destination.

Native copies with `torch.cat` and three `.contiguous()` calls, forward,
and autograd's slices and `cat`, backward. The `inductor_triton` backend
runs four or five kernels forward (one per output, the two for `a` and `b`
reading 2 to 16 bytes of each key head's row) and one backward that picks
each element's source with five comparisons and int64 index math, over a
column grid that spills past the row (772 columns in two blocks of 512 for
Qwen3.6 35B-A3B at TP2). At 64k tokens it moves 69% to 84% of the DRAM
roofline forward and 35% to 67% backward over the models' dims, and 51% and
42% on Qwen3.5 397B-A17B's TP2 shard.

This kernel runs one launch each way, and every program copies all six
sections of BLOCK_T rows of one key head:
- each section is one tile of the largest power of two of its width and
  one of the rest (384 = 256 + 128 for R = 3), so no lane is masked off
  for the model widths;
- the program loads all of them before storing any, so all of its loads
  are in flight at once (copying one section at a time, each load waiting
  for the previous store, reached at most 85% forward and 79% backward for
  Qwen3.6 35B-A3B's TP2 shard at 128k tokens, over a sweep of its launch
  shapes; this order reaches 89% each way);
- the dims and row strides are constexprs, so the alignment of every run
  is known: the wide sections' stores to the outputs and loads from the
  output gradients are 16-byte vectors, and their accesses to
  `projected_TC` are as wide as its per-head width allows (16 bytes for
  R = 4 and 8, 8 bytes for R = 2, 4 bytes for R = 1 and 3). As a runtime
  argument, a row stride that isn't a multiple of 16 elements (Qwen3.6
  27B's TP4 shard: 4120) compiled to 2-byte accesses;
- BLOCK_T is the most rows (a power of two up to 32) within 8192 elements
  per program, with 4 warps: 8 rows for R = 1 and 2, 4 for R = 3 and 4, 2
  for R = 8 (the best of a sweep of 2 to 16 rows and 4 or 8 warps over the
  models' dims at 4k and 16k tokens; at 64k and 128k tokens, for the two
  TP2 shards, all were within 2% of each other);
- programs go key head fastest, so a row's sections, whose 32-byte sectors
  straddle key heads, are written by programs that run together;
- elements are copied as 16- or 32-bit integers: nothing converts them;
- offsets are int32 within a program, from its first row's int64 offset,
  so any size runs (2^31 elements and more).

The backward reads only the four output gradients: the op saves nothing
for it (native saves nothing either).

## Inputs

A 2-D CUDA `projected_TC` of bf16, fp16 or fp32, any strides (read in
place when its channels are contiguous and its row stride is below 2^26;
otherwise copied to contiguous first), six positive `split_sizes` whose sum
divides its channels (up to 2^26), and a positive `value_head_dim` that
divides the key heads' z channels. Any T, 1 included. Output gradients of
any strides (read in place when each row's channels are contiguous).
`kernels.covers` checks them; the interface raises `ValueError` for other
inputs (other dtypes, CPU tensors, an empty section, channels that aren't
whole key heads). Every model passes contiguous bf16 `[T, C]` (`GDN.in_proj`'s
output) with `split_sizes` `[128, 128, 128 R, 128 R, R, R]`.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | copies, each element written once |
| Bitwise with native | yes, the four outputs and the gradient | copies of the same bits (NaN payloads included) |
| Batch invariant | yes | each token's row is copied alone |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. Nothing checks the target at run time.

Verified on that target against native, every bit compared, forward and
backward: every model's dims at 1, 2, 3, 33, 129, 256, 1029 and 4096
tokens, random bit patterns (NaN payloads, signed zeros, subnormals),
other split sizes (q and k, a and b of different widths, none a power of
two), fp16 and fp32, strided, misaligned and transposed inputs, strided and
expanded output gradients, and past 2^31 elements: Qwen3.5 397B-A17B at
TP2 at 2^18 + 3 tokens (2.70e9 elements) and Qwen3.8 2.4T-A95B at 2^16 + 7
(2.43e9), both on random bits. `tests/test_gdn_split_in_proj.py` checks
each claim.

## Performance

`python benchmarks/bench.py gdn_split_in_proj` on GB300, microseconds at
64k tokens, all on one GPU: main's `inductor_triton`, then `triton`,
`native` and `torch.compile`, then main's `inductor_triton` again (A/B/A; the
two agree to 0.8%, and the faster is shown). Roofline: each element read
once and written once (2 x 2 bytes x T x C) over the DRAM roofline (7928
GB/s), both ways; bench's backward column also counts `projected_TC`, which
no backward reads, so it shows 1.5x these.

| Models | Dims | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd | roofline before -> after, fwd / bwd |
|---|---|---|---|---|---|---|
| Qwen3.5 0.8B (+1) | G=16 R=1 | 1408.8 / 1877.6 | 686.6 / 750.8 | 396.0 / 740.5 | 320.0 / 309.9 | 69% -> 85% / 37% -> 88% |
| Qwen3.5 4B (+3) | G=16 R=2 | 2013.3 / 2823.1 | 703.3 / 904.2 | 543.1 / 803.3 | 460.2 / 459.5 | 75% -> 89% / 51% -> 89% |
| Qwen3.5 27B (+2) | G=16 R=3 | 2625.4 / 3779.2 | 1234.2 / 1824.0 | 716.8 / 1528.2 | 625.1 / 607.6 | 76% -> 87% / 36% -> 90% |
| Qwen3.5 122B-A10B (+1) | G=16 R=4 | 1399.6 / 4728.6 | 920.0 / 1120.7 | 840.3 / 1186.3 | 763.0 / 762.6 | 81% -> 89% / 57% -> 89% |
| Qwen3.6 27B (TP4) (+1) | G=4 R=3 | 666.4 / 949.3 | 426.5 / 461.3 | 190.8 / 387.6 | 162.8 / 158.2 | 71% -> 84% / 35% -> 86% |
| Qwen3.6 35B-A3B (TP2) | G=8 R=2 | 1010.5 / 1409.7 | 328.2 / 455.1 | 279.7 / 404.7 | 234.4 / 234.1 | 73% -> 87% / 50% -> 87% |
| Qwen3.8 2.4T-A95B | G=16 R=8 | 2372.9 / 1573.2 | 1596.7 / 1914.6 | 1459.1 / 1833.5 | 1366.2 / 1367.7 | 84% -> 90% / 67% -> 90% |
| Qwen3.8 2.4T-A95B (TP4) | G=4 R=8 | 594.8 / 2159.1 | 402.9 / 481.4 | 378.1 / 463.5 | 348.8 / 349.1 | 81% -> 88% / 66% -> 88% |

Over every model's dims at 4k, 16k and 64k tokens (24 cases each way):
- forward: 1.07x to 1.38x the speed of `inductor_triton` (geomean 1.18x),
  1.71x to 4.40x native's and 1.13x to 2.62x `torch.compile`'s;
- backward: 1.28x to 2.52x (geomean 1.73x), 1.15x to 6.22x native's and
  1.28x to 3.00x `torch.compile`'s.

Bytes-weighted over those cases, the forward moves 86% of the DRAM roofline
(`inductor_triton`: 77%) and the backward 87% (51%). At 64k tokens it moves
84% to 90% in every case, 88% forward and 89% backward bytes-weighted
(`inductor_triton`: 79% and 52%), against 88% for a plain elementwise
kernel. At 4k tokens (`projected_TC` of 34 to 304 MB, calls of 17 to 95 us)
both reach less: `triton` 47% to 81%.

The TP2 e2e configs run shapes bench.py doesn't (MODEL_DIMS has no
Qwen3.5 397B-A17B TP2 entry, and the Qwen3.6 35B-A3B shard runs at 128k
tokens): the token count `GDN.in_proj` sees after the sequence-parallel
gather, on the shard's key heads. Timed the same way (bench.py's
`gpu_us`, in the same A/B/A job):

| Config | Dims, T | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd | roofline before -> after, fwd / bwd |
|---|---|---|---|---|---|---|
| Qwen3.6 35B-A3B, TP2 | G=8 R=2, 131072 | 2010.1 / 2821.9 | 658.5 / 903.7 | 546.6 / 801.0 | 459.1 / 459.8 | 75% -> 89% / 51% -> 89% |
| Qwen3.5 397B-A17B, TP2 | G=8 R=4, 65536 | 697.4 / 2370.6 | 445.3 / 563.7 | 664.1 / 811.5 | 385.6 / 386.0 | 51% -> 88% / 42% -> 88% |

`inductor_triton` has no specialization pinned to 8 key heads at R = 4, so
the 397B-A17B shard runs its kernels for any key head count (five forward,
the gate copied twice).

Host time per forward call (bench's `host_fwd_us`, no autograd): 66 to 81
us, against 86 to 115 us for `inductor_triton` and 51 to 61 us for
`torch.compile`.

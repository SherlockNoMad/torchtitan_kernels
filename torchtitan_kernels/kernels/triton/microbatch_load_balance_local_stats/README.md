# kernels/triton/microbatch_load_balance_local_stats

The `triton` backend of
[`interfaces.microbatch_load_balance_local_stats`](../../../interfaces/microbatch_load_balance_local_stats.py):
hand-written Triton kernels (`kernels.py`) for the per-expert routing counts
and L1-normalized score sums over tokens, run as custom ops by a `TritonOp`
(`__init__.py`).

Native runs ATen's kernels one at a time: each token's L1 norm over its E
experts, `clamp_min`, the division, the padding mask's product and the sum
over tokens, then the routing map's cast and its sum. Backward, the
division's, the mask's, `clamp_min`'s and the norm's gradients, with a sum
over the experts per token, each a kernel of its own. These kernels do it in
one pass over the tokens each way, plus a small final sum forward:

- Forward: ATen's sum over tokens is a set of accumulator chains: each
  thread of each CTA adds its rows into 4 accumulators in turn. The kernels
  read each token's scores and routing map once, compute its norm (stored
  for the backward) and normalized scores, and add both terms onto their
  chain in order. Up to 8k tokens at E = 64 (64 of ATen's CTAs) and below
  1k at E = 160 and 256 (one CTA) this is one launch,
  `_forward_chains_kernel`. Where ATen runs one CTA (below 2k tokens at
  E = 64, 1k at 160 and 256), each program takes one of its chains (all four of a thread,
  below 128 tokens at E = 64 and 17 at 160 and 256), and loads up to 32 of
  a chain's steps at once instead of one per step. Past one CTA, a program
  per CTA loads its 4 steps at once. The last program to finish (an atomic
  ticket; no program waits) adds the chains and the CTAs in ATen's order.
  Its ticket counter comes from a pool zeroed once per device, outside any
  CUDA graph capture, and is zero again after each launch, so no call (and
  no graph replay) needs a memset; each stream's eager calls share one, and
  each call captured in a graph has its own. At more tokens each program
  is one CTA, and a second kernel adds the programs' results. The launches
  for each shape are planned once and cached.
- Backward: a persistent grid, each program taking a few tokens at a time
  and issuing the next tokens' loads before this block's math. It recomputes
  each score's quotient by the stored norm and writes the gradient. At E =
  160 a row is five 32-column chunks over 8 threads, not a 256-wide padded
  tile.

Every sum adds in the order of the ATen reduction native runs:
- Each token's sum over its experts (the norm forward, the norm's gradient
  backward) follows ATen's reduction over the last dim. From E = 128 the row
  is read in 4-element vectors. Each of 32 lanes (64 below 16 tokens, where
  ATen's blocks are wider) takes every 32nd vector (element, below E = 128)
  into 4 accumulators. The lanes then combine by halving tree
  (`kernels.row_order`; [`row_sum_order.py`](../row_sum_order.py) models E >=
  128 from 16 tokens, and these kernels add E = 64 and fewer tokens).
- Both sums over tokens follow ATen's sum over dim 0
  ([`column_sum_order.py`](../column_sum_order.py)): its warps, CTAs and
  accumulators over the rows, set by T, E and the SM count, and its row
  pieces above 2^31 bytes. The counts sum 0s and 1s, exact in any order below
  2^24 tokens, but they take the same order.
- Divisions are IEEE `div.rn.f32` with subnormals kept (libdevice's
  `div_rn` flushes them under Triton). Each divides by a token's clamped
  norm, so the kernels run `div.rn`'s own fast path with its reciprocal step
  once per token, and `div.rn` itself, four elements at a time, where an
  operand leaves the range in which that path is exact (the comment above
  `_FAST_D_MIN` in `kernels.py`). `clamp_min` keeps NaN, and the mask
  multiplies by 1.0 or 0.0, as the bool tensor's promotion does. Zero
  numerators take the slow path, so padding columns read 1.0 (masked out of
  every result), and the backward divides the tangent before the mask's
  product: `(g / d) * keep` is native's `(g * keep) / d` bit for bit.
- Every sum starts from +0, as ATen's accumulators do.

Kernels launch with fp fusion off, so nothing is contracted that native
doesn't contract.

## Inputs

Contiguous fp32 `scores_TE` `[T, E]` with T >= 1, E one of the models' (64,
160, 256) and a storage offset that is a multiple of 4 elements (16 bytes:
native's vector loads shift at other offsets). A contiguous bool
`routing_map_TE` of the same shape, and a contiguous bool `padding_mask_T`
`[T]` or None. `kernels.covers` checks these; the interface runs native on
other inputs, which is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | the orders of ATen's reductions over the experts and over the tokens, and ATen's IEEE divisions |
| Batch invariant | no | both statistics sum over tokens, in an order set by the token count (as native's) |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The orders belong to ATen's CUDA reduction kernels, and the
sums over tokens' split to the GPU's SM count. Other torch builds or GPUs can
change them. Nothing checks the target at run time.

Verified bitwise against native on that target, for both statistics and the
scores' gradient:
- at every model's E, T in {1, 2, 3, 7, 15, 16, 17, 31, 63, 64, 100, 129, 255,
  256, 257, 1000, 1021, 4096, 4097, 16384, 65536}, with and without padding,
  3 seeds each of sigmoid and softmax scores, signed scores, zero rows, rows
  small enough for `clamp_min`, rows scaled by up to e^±30, and special
  values (±0, ±inf, NaN, subnormals, 3e38) with zeros in the tangent;
- at 262144 to 8388609 tokens, through the sums over tokens' row pieces (2
  pieces from 2097153 tokens at E = 256, 3355444 at 160 and 8388609 at 64; 4
  at 4.5M tokens and E = 256).

`tests/test_microbatch_load_balance_local_stats.py` checks each claim at the
test cases and every model at 4096 tokens.

## Performance

`python benchmarks/bench.py microbatch_load_balance_local_stats` on GB300,
microseconds at 16k tokens, with padding:

| Models | E | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| DeepSeek-V3 16B | 64 | 61.2 / 47.2 | 21.2 / 8.9 | 15.1 / 8.9 |
| DeepSeek-V3 236B | 160 | 125.3 / 72.4 | 25.4 / 13.0 | 17.1 / 10.9 |
| DeepSeek-V3 671B | 256 | 111.0 / 98.0 | 30.3 / 13.1 | 19.2 / 13.1 |

At 4k to 64k tokens:
- forward: 3.9x to 11.3x native's speed (geomean 5.81x), and 0.71x
  `torch.compile`'s time (geomean, up to 0.92x);
- backward: 4.0x to 12.4x native's speed (geomean 6.59x), and 0.98x
  `torch.compile`'s time (geomean, up to 1.09x). About 2 us of each
  backward is autograd zero-filling the counts' tangent before the kernel
  (a memset), which `torch.compile`'s graph doesn't do.

The RL generator's forward (`--regime rl`: forward only, under inference
mode), the device time of each call's kernels (CUPTI), microseconds with
padding, triton / `torch.compile`:

| Tokens | E = 64 | E = 160 | E = 256 |
|---|---|---|---|
| 16 | 2.3 / 4.8 | 2.9 / 5.0 | 3.0 / 5.1 |
| 64 | 3.0 / 5.5 | 4.5 / 5.8 | 4.6 / 5.8 |
| 256 | 4.4 / 9.6 | 5.1 / 13.0 | 5.1 / 12.5 |
| 1024 | 5.0 / 13.8 | 9.3 / 13.1 | 9.3 / 14.4 |
| 2048 | 6.7 / 10.5 | 9.4 / 14.7 | 9.9 / 11.4 |
| 8192 | 8.0 / 13.6 | 9.9 / 17.9 | 10.7 / 14.2 |

`torch.compile` doesn't match native's bits: it adds each token's norm and
the sums over tokens in its own order.

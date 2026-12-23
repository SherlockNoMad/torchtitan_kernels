# kernels/triton/attention_residual

The `triton` backend of
[`interfaces.attention_residual`](../../../interfaces/attention_residual.py):
hand-written Triton kernels (`kernels.py`) for
`sum_N softmax_N(rms_norm(v_TND) . (g_D * w_D)) * v_TND`, run as custom ops by
a `TritonOp` (`__init__.py`). There is one op for a call with a partial block
and one for a call without.

Native concatenates the entries and casts them to fp32. It then runs one ATen
kernel per op: a pow, a mean, an add, an rsqrt, two multiplies and a sum for the
scores, the warp softmax, and a multiply and a sum for the output. Its autograd
runs about 25 more, most of them materializing an fp32 `[T, N, D]` tensor. These
kernels read the bf16 entries in place, never write an fp32 `[T, N, D]`, and
keep every rounding and every order of native's:

- Forward: per row (token, entry), the variance's mean and the score, each a
  row sum over D in ATen's order; the row stays in registers between the two
  sums, so it is read once. Per token, the softmax over the entries and the
  softmax-weighted sum of the entries. It saves the per-row `rstd` and
  probabilities.
- Backward: per row, the probabilities' gradient (a row sum). Then, per row,
  the softmax backward and the rstd's gradient (a row sum), written with the
  row's rstd and probability as one 16-byte record. Then one pass over the
  values in the order of ATen's column sum (the same configuration as
  `grouped_offset_rmsnorm`'s, imported from there) computes the score
  weight's gradient, a sum over the T * N rows, and, as it visits each value
  once, the entry's gradient, which adds autograd's three contributions in
  the order they arrive. ATen splits a large column sum into row pieces;
  pieces of one size run in one launch. Last, one small kernel adds the
  pieces' sums and computes both weights' gradients (ATen's multiplies and
  casts).

From 2048 tokens on, the forward runs as one Gluon kernel instead
(`fused.py`) that reads each value from DRAM once (the rows and output
kernels read it twice). It is persistent, one CTA per SM taking a token at a
time, and its warps specialize: a loader warp streams the rows into a ring of
row slots in shared memory with TMA; two-warp row workers compute each row's
rstd and score from its slot in the same order; a softmax warp runs the
token's softmax once its scores are in; the output warps sum the entries from
the slots and free them for later rows. It takes D a multiple of 1024 and at
least 16 rows, with 16-byte aligned rows and strides; other inputs, and fewer
tokens, where it is no faster, run the kernels above.

The orders, from ATen's kernels (`kernels.py`'s docstring spells out each
rounding):
- A row sum over D is ATen's reduction of a contiguous fp32 `[R, D]`. Each row
  has W lanes: 32 from 16 rows on, more below. Lane x adds its 16-byte vectors
  x, x + W, ... into 4 accumulators, then chains them, then the lanes combine
  by a halving tree. The mean multiplies by ATen's fp32 factor.
- The softmax is ATen's warp softmax: next_pow2(N) lanes with the padding
  masked, CUDA's `expf`, a halving-tree sum and IEEE division. Its backward is
  `tmp - probs * sum(tmp)` with nvcc's contraction, signed zeros included.
- The sum over the entries puts entry n in accumulator n % 4, then chains
  them.
- `rsqrt` is ATen's `rsqrtf` (`rsqrt.approx.f32`, denormals kept).

The launch shapes (rows per program, warps, columns per program) never change
the bits. Neither does how the elementwise fp32 math is issued: on pairs of
adjacent values, one instruction per pair (bf16 unpacking, and Blackwell's
packed fp32 multiply and add, `mul/add.rn.f32x2`, which round each element as
the scalar instructions do; they need sm_100 or newer).

## Inputs

bf16 `block_residual_TND` `[T, N, D]` and `partial_block_TD` `[T, D]` (or
None), with 1 to 32 entries in all, any T >= 1, and D a multiple of 4 (up to
the width at which ATen splits a row across warps). The weights
`projection_weight_1D` `[1, D]` and `norm_weight_D` `[D]` are bf16 or fp32.
With a partial block, any strides work as long as the last dim is contiguous
(native concatenates the values into a contiguous tensor); without one, the
block residual must be contiguous, as native reduces it in its own layout.
`eps` is a runtime argument. `kernels.covers` checks these; the interface runs
native on other inputs, which is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | every rounding and order of native's ATen kernels |
| Batch invariant | no, as native | below 16 rows (tokens x entries) ATen's row sums take more lanes per row; from 16 rows on each token is computed alone |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The orders are ATen's, and its column sum's blocking depends on
the GPU's SM count. Other torch builds or GPUs can change them. Nothing checks
the target at run time.

Verified bitwise against native on that target, for the output and all four
gradients:
- at D = 7168, T in {1, 2, 3, 8, 17, 129, 1000, 4096, 16384}, 2 to 10 entries
  with and without a partial block, 3 random seeds each;
- the same shapes with extreme values, 2 seeds each: rows scaled by 10^(4 z)
  and gradient rows by 10^(3 z) (z standard normal), zero values, and large
  projection weights (saturated softmaxes, subnormal probabilities, signed
  zero gradients);
- the softmax alone against `torch.softmax`, for 1 to 32 entries, on scores
  whose sum depends on the order.

The fused forward was checked bit for bit against the two-kernel forward
(output, rstd, probabilities, score weight, and the backward's gradients from
them): at T in {2048, 2049, 3001, 4096, 8192}, 2 to 14 entries with and
without a partial block, contiguous and strided layouts, bf16 and fp32
weights, random and extreme values, 2 seeds; and, with its token threshold
lowered, at T from 2 to 1000.

`tests/test_attention_residual.py` checks each claim at the test cases and
every model at 4096 tokens.

## Performance

`python benchmarks/bench.py attention_residual` on GB300 (a full block residual
and a partial block: 9 entries), microseconds:

| tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|
| 4k | 3152.9 / 6433.4 | 899.8 / 673.2 | 150.3 / 377.4 |
| 16k | 12436.8 / 25449.1 | 3554.3 / 13969.6 | 541.7 / 1349.8 |
| 64k | 49593.8 / 101641.0 | 13791.2 / 74480.2 | 2098.2 / 5259.5 |
| 256k | out of memory | out of memory | 8335.7 / 20830.4 |

At 4k to 64k tokens:
- forward: 21.0x to 23.6x native's speed (geomean 22.5x), and 0.16x
  `torch.compile`'s time (geomean, up to 0.17x); 49% to 57% of the DRAM
  roofline;
- backward: 17.0x to 19.3x native's speed (geomean 18.4x), and 0.16x
  `torch.compile`'s time (geomean, up to 0.56x at 4k tokens).

The fused forward is the larger part of that at fewer entries: at 4096
tokens it takes 0.68x to 0.69x the two-kernel forward's time at 4 or 5
entries and 0.80x at 9. Right after about 30 ms of GEMMs (the GPU at lowered
clocks, as in a model step) the margin narrows, to 0.85x at 5 entries and
0.97x at 9: the fused kernel's per-token chain runs at the SM clock.

The backward's column kernel does its row index math in 32 bits when the
host has checked that every row index fits (fewer than 2^31 rows; 64-bit
math otherwise), widening each product to 64 bits (and, for a contiguous
block residual, with no multiplies by runtime strides), and loads a step's
four row blocks before its math. At 4096 tokens and the model's 4 to 9
entries the backward takes 0.96x to 0.97x the time of the kernel before it,
and 0.93x right after about 30 ms of GEMMs (the GPU at lowered clocks, as in
a model step).

The forward at an RL generator's sizes (`--regime rl`, inference mode),
microseconds; below 2048 tokens these are the two-kernel forward's:

| tokens | native | torch.compile | triton |
|---|---|---|---|
| 16 | 75.0 | 21.2 | 15.1 |
| 64 | 101.1 | 27.3 | 17.1 |
| 256 | 254.7 | 72.6 | 25.6 |
| 1k | 830.1 | 244.4 | 58.6 |
| 2k | 1613.5 | 477.9 | 87.2 |
| 8k | 6235.0 | 1786.6 | 281.1 |

Native and `torch.compile` hold fp32 `[T, N, D]` intermediates (68 GB each
at 256k tokens and 9 entries); these kernels hold only per-row scalars.

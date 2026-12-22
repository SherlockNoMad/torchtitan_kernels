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
  the softmax backward and the rstd's gradient (a row sum). Last, one pass
  over the values in the order of ATen's column sum (the same configuration
  as `grouped_offset_rmsnorm`'s, imported from there) computes the score
  weight's gradient, a sum over the T * N rows, and, as it visits each value
  once, the entry's gradient, which adds autograd's three contributions in
  the order they arrive. ATen splits a large column sum into row pieces;
  pieces of one size run in one launch.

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
the bits.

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

`tests/test_attention_residual.py` checks each claim at the test cases and
every model at 4096 tokens.

## Performance

`python benchmarks/bench.py attention_residual` on GB300 (a full block residual
and a partial block: 9 entries), microseconds:

| tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|
| 4k | 3198.3 / 6494.4 | 901.5 / 674.1 | 192.1 / 481.5 |
| 16k | 12629.3 / 25730.2 | 3559.2 / 14008.8 | 722.2 / 1663.4 |
| 64k | 50363.1 / 102763.6 | 13804.3 / 73813.6 | 2830.2 / 6428.3 |
| 256k | out of memory | out of memory | 11259.8 / 25404.6 |

At 4k to 64k tokens:
- forward: 16.6x to 17.8x native's speed (geomean 17.3x), and 0.21x
  `torch.compile`'s time (geomean, up to 0.21x);
- backward: 13.5x to 16.0x native's speed (geomean 14.9x), and 0.19x
  `torch.compile`'s time (geomean, up to 0.71x at 4k tokens).

The forward at an RL generator's sizes (`--regime rl`, inference mode),
microseconds:

| tokens | native | torch.compile | triton |
|---|---|---|---|
| 16 | 72.2 | 16.7 | 16.9 |
| 64 | 98.8 | 27.1 | 18.9 |
| 256 | 258.8 | 70.9 | 27.1 |
| 1k | 842.0 | 244.2 | 60.8 |
| 2k | 1635.5 | 477.6 | 104.9 |
| 8k | 6327.0 | 1785.9 | 369.0 |

Native and `torch.compile` hold fp32 `[T, N, D]` intermediates (68 GB each
at 256k tokens and 9 entries); these kernels hold only per-row scalars.

# kernels/triton/deepseek_v4_hc_post

The `triton` backend of
[`interfaces.deepseek_v4_hc_post`](../../../interfaces/deepseek_v4_hc_post.py):
hand-written Triton kernels (`kernels.py`) for DeepSeek V4's hyper-connection
write-back after an attention or MoE block,
`y[t, j] = post[t, j] * x[t] + sum_i comb[t, i, j] * residual[t, i]` over
the M = 4 branches. A `TritonOp` (`__init__.py`) runs them as custom ops.

Native computes in fp32 and rounds once to bf16. Its sum over `i` is ATen's
reduction over a strided dim of 4. The backward, with `g` the output gradient
in fp32, has two parts:

- The gradients of `x` and `residual` are the fp32 products `g[t, j] * post[t, j]`
  and `g[t, j] * comb[t, i, j]`. Autograd sums them over `j` in fp32 (the
  broadcast dim), then rounds once to bf16.
- The gradients of `post` and `comb` are fp32 products `g[t, j, d] * x[t, d]`
  and `g[t, j, d] * residual[t, i, d]`, summed over D. ATen does this as a
  sum over the last dim of a contiguous fp32 `[rows, D]`, with 4 T and
  16 T rows.

Inductor can't match those sums over D at every token count, so no
`inductor_triton` backend is bitwise. These kernels are:

- **Forward:** one pass over 2 tokens by 512 columns per program.
- **Backward:** one pass, one program per 2 tokens. It loops over D in
  128-column steps (software-pipelined 4 deep). Each step reads the gradient,
  `x` and `residual` once, stores both bf16 gradients, and adds into the
  20 accumulators of the sums over D. Below 4 tokens, `post`'s 4 T rows get
  64 or 128 lanes from ATen, so a second small kernel sums them.

Both sums follow ATen's order:

- **Over a strided dim of 4:** 4 accumulators start at +0, take one product
  each, and are added in order. So four -0 products give +0, as native's do.
- **Over D:** each of the rows gets L lanes from setReduceConfig. L is 32 from
  16 rows on, 64 for 8 to 15 rows, and 128 for 4 to 7 rows. Lane l loads
  the 4-element vectors l, l + L, ... and adds element e of each into its
  accumulator e, from +0. The 4 accumulators are added in order, then the
  lanes combine by a halving tree (`row_sum_order`).

## Inputs

The kernels take contiguous inputs:

- bf16 `x_TD` `[T, D]` and `residual_TMD` `[T, 4, D]`;
- fp32 `post_TM` `[T, 4]` and `comb_TMM` `[T, 4, 4]`.

T must be at least 1, and D a multiple of 4 from 128 to 8064. In that range
ATen's sums load 4-element vectors and keep each row within one warp's
lanes. From D = 8068 it splits rows across warps, which isn't modeled.
`kernels.covers` checks these conditions. On other inputs the backend raises
`ValueError` and doesn't fall back to native.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding op by op, and ATen's order for every sum |
| Batch invariant | no | as native: `post`'s sums over D take 64 or 128 lanes below 4 tokens and 32 from 4 on |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
The sums' order belongs to ATen's reductions, and other torch builds can
change it. Nothing checks the target at run time.

These cases were verified bitwise against native on that target, covering
the forward and all four gradients:

- D in {4096, 7168 (the models'), 128, 132, 1000, 2048, 5120, 8064} at T in
  {1, 2, 3, 4, 5, 17, 129, 4096};
- the models' D at T in {1, 2, 3, 5, 17, 129, 4096}, 2 seeds each, with:
  - wide-range inputs (2^-30 to 2^30 magnitudes, `post` and `comb`
    included);
  - +0 and -0 inputs with an all -0 output gradient;
- T = 32771 and 81921 at D = 7168, and 139265 at D = 4096. There native's
  `[T, 4, 4, D]` and `[T, 4, D]` fp32 tensors pass 2^31 elements, and ATen
  splits them for 32-bit indexing.

`tests/test_deepseek_v4_hc_post.py` checks each claim at the test cases and
at every model's dims at 4096 tokens.

## Performance

`python benchmarks/bench.py deepseek_v4_hc_post` on GB300, in microseconds
at 16k tokens:

| Model | D | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| DeepSeek-V4 flash | 4096 | 6335.1 / 11038.3 | 233.7 / 565.8 | 196.7 / 305.7 |
| DeepSeek-V4 pro | 7168 | 11110.5 / 19263.4 | 397.9 / 1127.0 | 338.2 / 517.9 |

Over 4k to 256k tokens on both models (8 cases), the time ratio of `triton`
to `torch.compile` is:

- forward: 0.83x to 0.86x (geomean 0.84x);
- backward: 0.46x to 0.56x (geomean 0.51x).

`triton` runs at 81% to 84% of DRAM bandwidth in both directions; an
elementwise kernel reaches 88%. Native runs at about 2%: it builds the
`[T, 4, 4, D]` fp32 products, and runs out of memory at 256k tokens on pro.
The backward's launch shape (2 tokens and 2 warps per program, a 4-deep
pipeline) is twice as fast as one token on 4 warps.

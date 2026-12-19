# kernels/triton/deepseek_v4_hc_pre_reduce

The `triton` backend of
[`interfaces.deepseek_v4_hc_pre_reduce`](../../../interfaces/deepseek_v4_hc_pre_reduce.py).
These are hand-written Triton kernels (`kernels.py`) for DeepSeek V4's
hyper-connection branch reduction before an attention or MoE block,
`y[t] = sum_m pre[t, m] * x[t, m]` over the M = 4 branches. A `TritonOp`
(`__init__.py`) runs them as custom ops.

Native computes in fp32 on the fp32 branches and rounds once to bf16. Its sum
over `m` is ATen's reduction over a strided dim of 4. The backward takes `g`,
the output gradient in fp32, and produces two gradients:

- `x`'s gradient is the fp32 product `pre[t, m] * g[t]`.
- `pre`'s gradient is the fp32 products `g[t, d] * x[t, m, d]` summed over D.
  ATen computes it as a sum over the last dim of a contiguous fp32
  `[4 T, D]`.

Inductor can't match that sum over D at every token count, so no
`inductor_triton` backend is bitwise. These kernels are:

- **Forward:** one pass, over 2 tokens by 512 columns per program.
- **Backward:** one pass. Each program takes 2 tokens and loops over D in
  steps of `4 L` columns, software-pipelined 4 deep. It reads the gradient
  and `x` once, stores `x`'s gradient, and adds into the 4 accumulators of
  `pre`'s sums over D.

Both sums follow ATen's order:

- **Over a strided dim of 4:** 4 accumulators start from +0, each takes one
  product, and they are added in order. So four -0 products give +0, as
  native's do.
- **Over D:** each of the 4 T rows gets L lanes from setReduceConfig. L is 32
  from 16 rows on, 64 for 8 to 15 rows, and 128 for 4 to 7 rows. Lane l
  loads the 4-element vectors l, l + L, ..., and adds element e of each into
  its accumulator e, from +0. The 4 accumulators are added in order, then
  the lanes combine by a halving tree (`row_sum_order`).

## Inputs

The kernels take contiguous fp32 `x_TMD` `[T, 4, D]` and `pre_TM`
`[T, 4]`, with `out_dtype` bf16. T must be at least 1, and D a multiple of 4
from 128 to 8064. In that range ATen's sum over D loads 4-element vectors and
keeps each row within one warp's lanes; from D = 8068 it splits rows across
warps, which isn't modeled. `kernels.covers` checks these conditions. The
backend raises `ValueError` on other inputs and doesn't fall back to native.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding op by op, and ATen's order for both sums |
| Batch invariant | no | as native: `pre`'s sums over D take 64 or 128 lanes below 4 tokens and 32 from 4 on |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
The sums' order belongs to ATen's reductions, and other torch builds can
change it. Nothing checks the target at run time.

The forward and both gradients were verified bitwise against native on that
target, in these cases:

- D in {4096, 7168 (the models'), 128, 132, 1000, 2048, 5120, 8064} at T in
  {1, 2, 3, 4, 5, 17, 129, 4096};
- the models' D at T in {1, 2, 3, 5, 17, 129, 4096}, 2 seeds each, with:
  - wide-range inputs (2^-30 to 2^30 magnitudes, `pre` included);
  - +0 and -0 inputs with an all -0 output gradient;
- T = 32771 and 81921 at D = 7168, and 139265 at D = 4096. There native's
  `[T, 4, D]` fp32 product passes 2^31 bytes or elements, and ATen splits it
  for 32-bit indexing.

`tests/test_deepseek_v4_hc_pre_reduce.py` checks each claim at the test cases
and at every model's dims at 4096 tokens.

## Performance

`python benchmarks/bench.py deepseek_v4_hc_pre_reduce` on GB300, in
microseconds at 16k tokens:

| Model | D | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| DeepSeek-V4 flash | 4096 | 930.3 / 1588.2 | 180.7 / 329.2 | 183.6 / 341.8 |
| DeepSeek-V4 pro | 7168 | 1610.8 / 2762.0 | 303.9 / 576.2 | 309.6 / 598.8 |

Over 4k to 256k tokens on both models (8 cases), the time ratio of `triton`
to `torch.compile` is:

- forward: 0.93x to 1.03x (geomean 1.01x);
- backward: 1.01x to 1.07x (geomean 1.04x).

Both backends are memory-bound. From 16k tokens on, `triton` runs at 83%
to 92% of DRAM bandwidth and `torch.compile` at 84% to 93%; an elementwise
kernel reaches 88%. The largest gap is the backward at 4k tokens (1.07x).
Other backward shapes were no faster: one program per `(t, m)` row as
Inductor writes it, more tokens or warps per program, eviction hints,
deeper pipelines, a fully unrolled loop over D. Neither were other forward
shapes (a flat 1D grid, other block sizes).

# kernels/triton/deepseek_v4_hc_split_sinkhorn

The `triton` backend of
[`interfaces.deepseek_v4_hc_split_sinkhorn`](../../../interfaces/deepseek_v4_hc_split_sinkhorn.py):
hand-written Triton kernels (`kernels.py`) for DeepSeek V4's hyper-connection
mixing weights. Each token's 24 logits become `pre` and `post` (sigmoids)
and `comb`, a 4 x 4 softmax followed by `sinkhorn_iters` Sinkhorn
normalizations. A `TritonOp` (`__init__.py`) runs them as custom ops.

Native runs each op as its own small ATen kernel (more than a hundred
forward, a few hundred backward), each rounding to fp32. The parameters' gradients sum over every token in ATen's
reduction orders. These kernels reproduce each op's rounding:

- **sigmoid:** `div.rn(1, 1 + expf(-x))`, with libdevice's `expf`.
- **softmax over a row of 4** (`softmax_warp_forward`): `expf(z - max)` per
  lane, the lanes' sum by a butterfly, `(e0 + e2) + (e1 + e3)`, then
  `div.rn`.
- **A row's sum** (comb's last dim, contiguous): 4 lanes from +0 and a halving
  tree, `(v0 + v2) + (v1 + v3)`.
- **A column's sum** (dim -2, stride 4): 4 accumulators from +0 added in
  order.

The backward follows autograd's formulas:

- For `c / d`, with `d` a row's or column's sum plus eps:
  - `c` gets `g / d`;
  - `d` gets `(-g) * ((c / d) / d)`, summed over the row or column.
- Softmax's backward (`softmax_warp_backward` on `p = g * y`) is
  `fma(-y, sum(p), p)`: nvcc contracts `p - y * sum` into an FMA. This is
  the one fused multiply-add. A separate multiply and subtract differ from
  native in about 1 in 6,000 elements.
- Sigmoid's backward is `(g * (1 - y)) * y`.

The parameters' gradients sum over T:

- `hc_base`'s: sums over dim 0 of the `[T, 4]`, `[T, 4]` and `[T, 16]`
  gradients (`column_sum_order`);
- `hc_scale`'s: full sums of their products with `mixes` (`full_sum_order`).
  Below 128 values ATen reads one value per thread instead of 16-byte
  vectors: thread x of `last_pow2(n)` adds values x and x + `last_pow2(n)`,
  then a halving tree.

The kernels:

- **Forward:** one kernel, one token per thread, 32 tokens per program.
- **Backward:** one per-token kernel, then the sums over T: per sum, a
  partial kernel and, when ATen splits it across several CTAs, a final one.
  The per-token kernel works in three steps:
  - it recomputes the forward, keeping the 2 `sinkhorn_iters` - 1 states
    before each normalization in a scratch buffer (2.5 KB per token at 20
    iterations, freed when the backward returns);
  - it walks the states back;
  - it writes `mixes`' gradient and the per-token gradients the sums read.

## Inputs

The kernels take contiguous fp32 `mixes_TC` `[T, 24]`, `hc_scale_3` `[3]`
and `hc_base_C` `[24]`, with `hc_mult` 4, `sinkhorn_iters` >= 1 and
1 <= T <= 33,554,431. Within that range ATen sums the `[T, 16]` gradients
without splitting them for 32-bit indexing. `kernels.covers` checks these
conditions. The backend raises `ValueError` on other inputs and doesn't fall
back to native.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding op by op, and ATen's order for every sum |
| Batch invariant | yes | as native: a token's outputs and `mixes`' gradient are its own (the parameters' gradients sum over T) |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
The orders belong to ATen's kernels, and other torch builds can change them.
Nothing checks the target at run time.

These cases were verified bitwise against native on that target, covering
the three outputs and the three gradients:

- T in {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 31, 32, 33, 64, 129, 1000, 4096,
  65537, 262147, 1048579}. This crosses the full sums' unvectorized and
  vectorized orders and their multi-CTA splits, and the column sums'
  one-thread, warp-split and multi-CTA configurations.
- Each T with three input sets:
  - the test's;
  - logits scaled by 8 (peaked softmaxes, saturated sigmoids);
  - negated `hc_scale` with 30% of the output gradients zero.

`tests/test_deepseek_v4_hc_split_sinkhorn.py` checks each claim at the test
cases and at every model's dims at 4096 tokens.

## Performance

`python benchmarks/bench.py deepseek_v4_hc_split_sinkhorn` on GB300, in
microseconds (both flavors have the same dims):

| Tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|
| 4096 | 275.1 / 682.2 | 68.1 / 247.0 | 27.5 / 147.9 |
| 16384 | 292.0 / 760.3 | 86.5 / 273.3 | 29.2 / 214.0 |
| 65536 | 446.3 / 1174.4 | 109.0 / 406.0 | 35.4 / 174.9 |
| 262144 | 1060.0 / 2924.4 | 251.5 / 874.8 | 94.7 / 466.8 |

The time ratio of `triton` to `torch.compile` is:

- forward: 0.33x to 0.40x (geomean 0.36x);
- backward: 0.43x to 0.78x (geomean 0.57x).

The per-token work is a chain of about 2,500 correctly rounded divisions in
the backward and 700 in the forward. Up to 16k tokens it is bound by that
chain's latency: too few tokens fill the GPU. The 32-token, 1-warp programs
spread the tokens over the most SMs.

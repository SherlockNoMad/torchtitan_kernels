# What Inductor can and can't make bitwise with native

2026-12-18, GB300 (sm_103), torch 2.17.0.dev20261215, Triton 3.9.0.

An `inductor_triton` kernel is Inductor's output for an op's native reference,
frozen. "Bitwise" means every output and gradient has native's exact bits.
This log covers why Inductor's kernels differ from native, the tricks that
close the gap, and what Inductor can't reach.

## Verdict

| What the op does | Bitwise with Inductor? | How |
|---|---|---|
| Elementwise math | **Yes** | `strict_pointwise`, plus `generate`'s rewrites (below) |
| A sum over a small static dim (≤ 8) | **Yes** | Inductor unrolls it into adds in eager's order |
| A sum or mean that native runs through ATen's reduction (`x.sum(dim)`, `x.pow(2).mean(-1)`, autograd's `sum_to_size`, `mse_loss`'s sum) | **Yes, at a cost** | `ATEN_REDUCTIONS`: Inductor fuses the elementwise work and the frozen wrapper calls ATen's reduction on its output. That costs one extra write and read of the reduction's input |
| The same sums, in Inductor's own Triton reduction | **No**, except by rewriting the generated code into ATen's layout (#141) | ATen picks its layout, and for sums over tokens its number of CTAs, from the sizes and the SM count |
| A reduction inside a fused native kernel (`F.rms_norm`'s CuTe kernel, cuBLAS, attention) | **No** | The order exists only inside that kernel. Only a hand-written Triton kernel that reproduces it matches |

## 1. What wasn't bitwise

Seven `inductor_triton` backends declared `is_bitwise=False` on main (4655b67).
Each ran against native on the op's test cases plus every model layout at
4k and 64k tokens. The table lists which outputs or gradients differed, in
how many cases, the largest fraction of elements and the largest distance in
ULPs:

| op | differs | doesn't differ | the reduction behind it |
|---|---|---|---|
| mse_loss | loss: 2/5 cases, 1 ULP | gradient | the loss's sum over every element |
| muse_spark_residual | gate gradient: 3/5 cases, ≤2e-4 of elements, 1 ULP | output, stream and branch gradients | sums over tokens |
| gated_residual_add_residuals | write gradient: 4/10, ≤6e-5, 2 ULP | output, update and residual gradients | a sum over D per token |
| ple_conv | weight gradient: 8/10, ≤4e-4, 56 ULP | output, gated and normed gradients | a sum over tokens |
| residual_sum_and_offset_rmsnorm | normed output: 41/50, 1 ULP; input gradients: 29/50, ≤4e-6 (up to 15360 ULP where the dot product cancels to near 0); weight gradient: 18/50, 4 ULP | the residual sum | the mean square and the backward's dot product over D; the weight gradient's sum over tokens |
| muse_spark_input_scaled_rmsnorm | output 4/10, input gradient 9/10, weight gradient 7/10 | | `F.rms_norm` (a fused kernel) and the weight gradient's sum over tokens |
| muse_spark_attention_output | output 7/16, input gradient 13/16, gate gradient 6/15 | | `F.rms_norm` over the head dim |

Every mismatch is in a reduction. Every elementwise output and gradient
matched, including those of the same kernels.

## 2. Why Inductor's reductions differ

A floating-point sum's bits depend on the order of its adds, and native's
order comes from the kernel that runs it.

- **ATen's reductions** (`Reduce.cuh`) pick a configuration from the sizes
  and the GPU (`setReduceConfig`):
  - each thread takes 16-byte vectors and keeps up to 4 accumulators, which
    it adds as `((a0 + a1) + a2) + a3`;
  - warps combine by a halving tree;
  - for a sum over many rows (a weight gradient's sum over tokens, or a whole
    tensor), several CTAs split the rows once there are enough of them, and
    the last CTA adds their partial sums.

  The number of CTAs changes with the row count and the SM count.
- **Inductor's reductions** pick their own tile. `tl.sum` adds the elements
  each thread holds as a tree, `(a0 + a2) + (a1 + a3)`, and a split
  reduction's number of partial sums is fixed when the kernel compiles. A
  frozen kernel keeps all of these at every size.
- **Fused native kernels** have their own order. `F.rms_norm` runs torch's
  CuTe-DSL norm kernel, which gives each lane a sequential fma chain over its
  vectors, combines lanes by butterfly, and uses `rsqrt.approx.ftz` and
  `div.rn`. Inductor decomposes `rms_norm` into `pow`, `mean` and `rsqrt`, so
  even with the same tree its arithmetic differs.
- **Smaller differences** that a recipe can remove: Inductor's `mean` divides
  the sum by N, where ATen's multiplies by the fp32 value of 1/N. These differ
  in 20-33% of rows at N = 2560, 3072 and 5120 (#141). Contracting a multiply
  and an add into an fma also changes the bits; the frozen kernels compile
  with `enable_fp_fusion` off.

## 3. Tricks that work

**Elementwise math: `strict_pointwise` and `generate`'s rewrites.**
`strict_pointwise` makes Inductor round as eager does. On top of it,
`generate`:

- multiplies and divides a bf16 tensor by a Python scalar in fp32;
- computes the `tanh`, `sigmoid` and `silu` backward with eager's formulas;
- decomposes complex `mul` with eager's FMAs.

The 22 `inductor_triton` backends that were already bitwise on main rely on
these.

**Small static sums unroll.** A sum over a static dim of at most 8 elements
(`unroll_reductions_threshold`) becomes adds in eager's order.
gated_residual_add_residuals pins S = 4 so that update's gradient, a sum over
the 4 streams, is bitwise.

**`ATEN_REDUCTIONS`: reductions as ATen calls (new, #215).** A recipe lists the
reduction overloads native runs through ATen. Inductor writes the
reduction's input in one fused kernel, and the frozen wrapper calls the same
ATen op on it. That's bitwise by construction whenever native reduces the
same values with the same op. A reduction Inductor would unroll keeps
Inductor's lowering. Results:

| op | ATEN_REDUCTIONS | now |
|---|---|---|
| mse_loss | `aten.sum.default` | bitwise (every verify case, the op's tests, and every model layout) |
| muse_spark_residual | `aten.sum.dim_IntList`, `aten.sum.default` | bitwise |
| gated_residual_add_residuals | same | bitwise |
| ple_conv | same | bitwise |
| residual_sum_and_offset_rmsnorm (experiment, not landed) | also `aten.mean.dim` | bitwise at every verify case, up to 524k tokens: its norm's native is `x.pow(2).mean(-1)` |

What it costs, as time ratios of the bitwise kernel on GB300 at 4k to 256k
tokens (geomean, worst case in parentheses). "Old" is the op's previous
non-bitwise `inductor_triton` kernel; triton is its hand-written bitwise
backend:

| op | pass | vs old | vs torch.compile | vs native | vs triton |
|---|---|---|---|---|---|
| mse_loss | fwd | 1.91x (2.24) | 1.76x | 0.70x | 1.74x |
| muse_spark_residual | bwd | 1.60x (1.72) | 1.57x | 0.46x | 1.94x |
| gated_residual_add_residuals | bwd | 1.76x (1.84) | 1.79x | 0.25x | (none yet) |
| ple_conv | bwd | 1.13x (1.33) | 0.92x | 0.15x | 2.70x |
| residual_sum_and_offset_rmsnorm | fwd / bwd | 2.21x / 2.70x | 2.28x / 2.17x | 0.32x / 0.25x | 2.20x / 2.39x |

The other pass of each op is unchanged. Each ATen reduction costs a write and
a read of its input, `[T, D]` in fp32 for a sum over tokens, where Inductor's
own reduction would have consumed it in registers. That's 1.1-2.7x of the
fused kernel, yet still 1.4-7x faster than native, because the elementwise
work around the reductions stays fused. A hand-written kernel that adds in
ATen's order without the round trip is 1.7-2.7x faster again.

**ATen's layout in Triton (#141, closed).** `REDUCTION_ORDER = "aten"`
rewrote each row reduction Inductor generated into ATen's layout:
- 32 or 512 lanes per row and 16-byte vectors;
- a helper that chains each lane's accumulators;
- the mean multiplied by fl(1/N).

It made offset_rmsnorm's rows bitwise (#142), but needed a dozen generate-time
rules and refusals. Persistent and mix-order reductions, rows under 32
elements, unaligned rows and sums over tokens were refused, and fewer than 16
rows ran native. Its backward was 1.7-2.2x native's speed but 3.65x
`torch.compile`'s time, because the weight gradient still ran native. It was
closed in favor of hand-written Triton kernels that follow ATen's order
directly (`kernels/triton/row_sum_order.py`, `column_sum_order.py`).

## 4. What doesn't work, or can't

- **Inductor config knobs alone.** Tile sizes, persistent vs looped
  reductions and split counts change Inductor's order, but none of them
  selects ATen's. `tl.sum`'s tree inside a thread isn't configurable.
- **A frozen Triton reduction over tokens or a whole tensor.** ATen's order
  for these depends on the row count and the SM count: its number of CTAs
  grows with the rows. A kernel frozen at one size can't follow that. Only an
  ATen call (`ATEN_REDUCTIONS`), or a hand-written kernel that recomputes
  ATen's configuration at run time (`column_sum_order.py`), matches at every
  size.
- **Matching a fused native kernel.** muse_spark_attention_output and
  muse_spark_input_scaled_rmsnorm call `F.rms_norm`, which runs torch's CuTe
  norm kernel. Handing the whole norm to an ATen call would be bitwise, but
  then Inductor fuses nothing. Their bitwise backends are hand-written Triton
  that reproduces the CuTe order (`kernels/triton/rmsnorm_order.py`).
- **Determinism isn't bitwise.** Every frozen kernel is deterministic: fixed
  launch configs and no atomics. That keeps its bits stable run to run, but
  not equal to native's.

## 5. Which backend to use

| The op's reductions | Backend |
|---|---|
| None, or small static ones | `inductor_triton`, bitwise as generated |
| ATen sums or means, where the reduction's input is cheap next to the rest of the op (a loss, a weight gradient) | `inductor_triton` with `ATEN_REDUCTIONS` |
| ATen reductions on the hot path (a norm's row reduction) | hand-written Triton in ATen's order (`row_sum_order.py`, `column_sum_order.py`); `ATEN_REDUCTIONS` is bitwise but gives up the fusion |
| A reduction inside a fused native kernel | hand-written Triton that reproduces that kernel's order |

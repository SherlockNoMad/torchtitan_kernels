# kernels/triton/input_dtype_sigmoid_gated_rmsnorm

The `triton` backend of
[`interfaces.input_dtype_sigmoid_gated_rmsnorm`](../../../interfaces/input_dtype_sigmoid_gated_rmsnorm.py):
hand-written Triton kernels (`kernels.py`) for `(bf16(rms_norm(x)) * weight)
* sigmoid(gate)` over each head's V = 128 values, run as custom ops by a
`TritonOp` (`__init__.py`).

Native casts `x` to fp32 and runs torch's fused RMSNorm without a weight on
the fp32 rows (on sm_90 and newer, `torch._native`'s CuTe-DSL kernel). It
rounds the result to bf16, multiplies by the bf16 weight, then by ATen's fp32
sigmoid of the gate, and casts back to bf16, each step a kernel of its own.
Its autograd sums the weight's gradient as ATen's reduction over rows of a
bf16 product. These kernels do it in one pass forward and one pass backward,
plus a small sum for the weight gradient:

- Forward: a program takes 8 rows (one per token and head). It sums each
  row's squares, writes `out` and the per-row `rstd`, which the custom op
  saves with `x`, the gate and the weight for the backward. It is
  [`sigmoid_gated_rmsnorm`](../sigmoid_gated_rmsnorm/README.md)'s forward
  (its row sums' and sigmoid's PTX, launch shapes and eviction hints) with
  this op's two bf16 roundings: `cvt.rn.bf16x2` of `x * rstd`, then
  `mul.rn.bf16x2` by the weight.
- Backward: a program per block of ATen's sum (below), 2 warps, 16 of its
  rows an iteration (one tile, or two of 8 below 2^20 rows). It computes
  `grad_x` and `grad_gate` for its rows, and adds the bf16 product
  `d_nbw * nb` into its accumulators without writing it; it asks L2 for its
  next 16 rows while it computes these. A second kernel adds the programs'
  partial sums.

Both directions load rows as int32 pairs of bf16 and run their arithmetic in
inline PTX: packed f32x2 over two rows, `mul.rn.bf16x2` for the bf16 x bf16
products (exact in fp32, so one rounding, as ATen's), and in the backward a
mixed-precision fma and add for `dy * nbw` and the weight gradient's sums,
which read the bf16 operands without unpacking them.

The norm adds in the CuTe-DSL kernel's order, which
[`rmsnorm_order.py`](../rmsnorm_order.py) spells out. The weight gradient adds
in the order of ATen's CUDA sum (`Reduce.cuh`) of a contiguous bf16 `[M, 128]`
over its M = T * H rows, which `kernels.py`'s docstring spells out:
- Each thread holds 4 adjacent columns. From 64 rows, a block's 4 warps split
  the rows. Past 1020 rows, blocks split them too: 16 per SM, but at least
  one per 1024 rows and at most one per 64.
- A thread adds its rows into 4 accumulators in turn, then chains them; a
  block's warps, then the blocks, add by fixed trees and sequences.
- Past 2^23 rows (ATen's 32-bit indexing), the rows split in halves, each
  summed alone, and the halves' sums add in row order.

The gating rounds as ATen's elementwise kernels do: CUDA's `expf` and IEEE
division in the sigmoid, and the sigmoid backward's order. Kernels launch with
fp fusion off, so nothing is contracted that native doesn't contract. The
launch shapes (rows per program, warps, tiles) never change the bits. For a
call's gates with `|g| < 87` the sigmoid takes libdevice's `expf` steps
without `.sat` (a no-op there) and one Newton step from `rcp.approx`, which is
`div.rn`'s quotient for every such bf16 gate; otherwise the call runs
libdevice's `expf` and `div.rn` (one check per call of 16 elements).

## Inputs

bf16 `x_THV` and `gate_THV` of one shape `[T, H, 128]` (T, H >= 1), with
`x_THV` contiguous, and a bf16 `weight_V` `[128]` (the weight is in `x`'s
dtype). `eps` is a runtime argument; a non-contiguous gate is copied to
contiguous, and a tensor that isn't 4-byte aligned (the kernels load bf16
pairs as int32) to one that is. `kernels.covers` checks these; the
interface runs native on other inputs, which is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | the order of native's fused RMSNorm, ATen's roundings of the gating, and the order of ATen's sum for the weight gradient |
| Batch invariant | yes | each row is computed alone; only the weight gradient sums over rows, in ATen's order |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132,
nvidia-cutlass-dsl 4.8.1 and Triton 3.9.0. Native's order belongs to torch's
fused RMSNorm and the compiler it is built with, and ATen's sum's blocking to
the GPU's SM count. Other torch builds, cutlass-dsl versions or GPUs can
change it. Nothing checks the target at run time.

Verified bitwise on that target, for `out`, `rstd` and every gradient:
- the forward against native and the previous kernels, each launch shape
  forced, at T in {1, 3, 16, 129, 256, 4096, 4099, 16384} and H in {1, 5, 7,
  32, 48}: random gates, every bf16 gate (in order and shuffled), special
  gates (signed zeros, infinities, NaN, +-87, subnormals) and x rows (zero,
  scaled by 1e-30 and 1e30, infinities), a weight with zero, tiny and huge
  values (468 runs);
- the backward against the previous kernels, each launch shape forced and
  without the L2 prefetch (4-byte aligned tensors): up to 20011 tokens at
  H in {1, 4, 5, 7, 32, 48} with every bf16 gate and dy value, special gates
  and NaN / inf dy columns (204 runs), and at 65536 to 262144 tokens at
  H = 32 and 48, up to 12.6M rows in two of ATen's 32-bit halves (25 runs);
- the previous kernels against native: at the models' H (32, 48),
  `eps=1e-6`, at T in {1, 2, 17, 129, 256, 4096, 65536}, 8 seeds each, at
  T in {3, 5, 8, 31, 64, 1000, 16384}, 4 seeds each, and at 180000 and
  262144 tokens; the same shapes with extreme values; and the weight
  gradient's sum alone against ATen's at every row count up to 79 and from
  100 to 25,165,831 across every boundary of ATen's layout.

`tests/test_input_dtype_sigmoid_gated_rmsnorm.py` checks each claim at the
test cases and every model at 4096 tokens, each launch shape forced on every
bf16 gate, and (with 40 GiB free) 64k and 180k tokens at H = 48: more than 16
of ATen's blocks per SM, and its two 32-bit halves.

## Performance

`python benchmarks/bench.py input_dtype_sigmoid_gated_rmsnorm --compile-tries 3`
on GB300, microseconds at 16k tokens:

| Models | H | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen4 35B-A3B | 32 | 755.2 / 1242.8 | 65.4 / 132.9 | 67.5 / 126.2 |
| Qwen3.8 Flash Next 125B-A6B | 48 | 1119.0 / 1785.5 | 93.6 / 187.5 | 94.5 / 176.5 |

Over both models at 4k to 256k tokens:
- forward: 7.9x to 13.3x native's speed (geomean 11.46x), and 1.00x
  `torch.compile`'s time (geomean, 0.98x to 1.03x);
- backward: 8.5x to 11.1x native's speed (geomean 9.98x), and 0.96x
  `torch.compile`'s time (geomean, 0.93x to 1.01x).

`torch.compile` doesn't match native's bits: it uses approximate `exp` and
division, and adds in its own orders. Right after large GEMMs (lower clocks,
L2 full of their data) this backward is still 1.03x to 1.13x
`torch.compile`'s time at 16k to 256k tokens: the exact sigmoid (libdevice's
`expf` and a correctly rounded division) and ATen's rounding steps issue more
instructions per element than `torch.compile`'s backward.

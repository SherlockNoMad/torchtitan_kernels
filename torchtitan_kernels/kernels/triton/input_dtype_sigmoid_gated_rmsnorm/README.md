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

- Forward: a program takes a few rows (one per token and head). It sums each
  row's squares, writes `out` and the per-row `rstd`, which the custom op
  saves with `x`, the gate and the weight for the backward.
- Backward: a program per warp of ATen's sum (below). It computes `grad_x`
  and `grad_gate` for its rows, and adds the bf16 product `d_nbw * nb` into
  its accumulators without writing it. A second kernel adds the programs'
  partial sums.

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
forward's launch shape (rows per program, warps) never changes the bits.
[`exact_div.py`](../exact_div.py) issues that `expf` and the division's
fast path itself, packed two elements per instruction, and the full
division only when an element is outside the fast path's exact range
(one check per call of 4 to 16 elements).

## Inputs

bf16 `x_THV` and `gate_THV` of one shape `[T, H, 128]` (T, H >= 1), with
`x_THV` contiguous, and a bf16 `weight_V` `[128]` (the weight is in `x`'s
dtype). `eps` is a runtime argument; a non-contiguous gate is copied to
contiguous, and in the forward a tensor that isn't 4-byte aligned (its kernel
loads bf16 pairs as int32) to one that is. `kernels.covers` checks these; the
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

Verified bitwise against native on that target, for `out` and every gradient:
- at the models' H (32, 48), `eps=1e-6`, at T in {1, 2, 17, 129, 256, 4096,
  65536}, 8 seeds each, and at T in {3, 5, 8, 31, 64, 1000, 16384}, 4 seeds
  each, and at 180000 and 262144 tokens (two of ATen's 32-bit parts);
- the same shapes with extreme values (rows scaled from 1e-6 to 1e6,
  saturated and zero gates, zero rows), 2 or 3 seeds each;
- the weight gradient's sum alone against ATen's, at every row count up to 79
  and from 100 to 25,165,831 across every boundary of ATen's layout.

`tests/test_input_dtype_sigmoid_gated_rmsnorm.py` checks each claim at the
test cases and every model at 4096 tokens.

## Performance

`python benchmarks/bench.py input_dtype_sigmoid_gated_rmsnorm --compile-tries 3`
on GB300, microseconds at 16k tokens:

| Models | H | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen4 35B-A3B | 32 | 766.4 / 1254.9 | 64.1 / 133.4 | 72.2 / 135.7 |
| Qwen3.8 Flash Next 125B-A6B | 48 | 1137.8 / 1803.3 | 92.3 / 185.1 | 102.9 / 191.0 |

Over both models at 4k to 256k tokens:
- forward: 7.3x to 11.9x native's speed (geomean 10.51x), and 1.12x
  `torch.compile`'s time (geomean, 1.10x to 1.14x);
- backward: 8.6x to 10.0x native's speed (geomean 9.39x), and 1.03x
  `torch.compile`'s time (geomean, 0.98x to 1.07x).

`torch.compile` doesn't match native's bits: it uses approximate `exp` and
division, and adds in its own orders. The exact sigmoid's arithmetic
(libdevice's `expf` and a correctly rounded division) takes most of the
forward's gap to it.

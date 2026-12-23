# kernels/triton/sigmoid_gated_rmsnorm

The `triton` backend of
[`interfaces.sigmoid_gated_rmsnorm`](../../../interfaces/sigmoid_gated_rmsnorm.py):
hand-written Triton kernels (`kernels.py`) for `rms_norm(x, weight) *
sigmoid(gate)` over each head's V = 128 values, run as custom ops by a
`TritonOp` (`__init__.py`).

Native casts `x`, the gate and the weight to fp32, runs torch's fused RMSNorm
on the fp32 rows (on sm_90 and newer, `torch._native`'s CuTe-DSL kernel),
multiplies by ATen's sigmoid of the gate and casts back to bf16, each step a
kernel of its own. These kernels do it in one pass forward and one pass
backward, plus a small sum for the weight gradient:

- Forward: a program takes 8 rows (one per token and head). It sums each
  row's squares, writes `out` and the per-row `rstd`, which the custom op
  saves with `x`, the gate and the weight for the backward. The launch
  depends on the row count (`_forward_config`, bf16 weight):
  - 2 warps (two rows per thread) up to 2**19 rows (~5.5k tokens at H = 96).
    From 4096 rows on, the gate's sigmoid is computed before the row sums'
    shuffles, in the same basic block; only the multiplies by `rstd` and the
    weight wait for the sum.
  - One warp (four rows per thread) from 2**19 rows on, with more of each
    warp's loads in flight.
  - Below 2**20 rows (~11k tokens) the loads of `x` and the gate, read once,
    are evicted from L2 first, which keeps the output in L2.

  The weight's bf16 pairs are widened in the inline asm. An fp32 weight takes
  2 warps, the sigmoid after the row sums, and no eviction hint.
- Backward: native's persistent grid of 16 programs per SM, 2 warps each at
  126 registers, so 8 per SM are resident and the grid runs in two even
  waves. Each program computes `grad_x` and `grad_gate` for its rows and
  accumulates the weight gradient over them as native's kernel does, asking
  L2 for its next tile (`cp.async.bulk.prefetch.L2`) while it computes this
  one. A second kernel adds the programs' partial sums in native's order,
  stored in the weight's dtype.

The norm adds in the CuTe-DSL kernel's order, which
[`rmsnorm_order.py`](../rmsnorm_order.py) spells out:
- Each fp32 row is split into 16-byte vectors over 16 lanes.
- Each lane runs a sequential fp32 fma chain over its vectors.
- The lanes combine by halving trees.
- `rstd = rsqrt.approx.ftz(div.rn(sum, V) + eps)`, and the input gradient's
  multiply is folded into the subtraction.
- The weight gradient takes native's grid of `min(rows, 16 * SMs)` programs,
  its 8 row slots per program and its final sum's layout.

The gating rounds as ATen's elementwise kernels do: CUDA's `expf` and IEEE
division in the sigmoid, and the sigmoid backward's order. Kernels launch with
fp fusion off, so nothing is contracted that native doesn't contract. The
forward's launch (warps, where the sigmoid runs, the eviction hint) never
changes the bits: every row and element takes the same operations.

The gate is bf16, so its sigmoid is a function of 16 bits, and the kernels'
shortcuts are checked bit for bit on all 65536 of them. When every gate of an
asm call (a thread's pairs of two rows) has `|g| < 87`:
- `expf` runs libdevice's steps without `.sat`, which is a no-op there.
- The multiply by the exponent scale `2**n` becomes `n` added to `e`'s bits,
  one integer multiply-add. Both `e` and the product are normal there.
- `1 / (1 + e)` is one Newton step from `rcp.approx`, `fma(r, fma(-d, r, 1),
  r)`. That is already `div.rn`'s quotient for every such gate; `div.rn`
  takes a second step.

Otherwise the call runs libdevice's `expf` (from
[`exact_div.py`](../exact_div.py)) and `div.rn`. The arithmetic runs packed,
two elements per f32x2 instruction. Rows load as int32 pairs of bf16, and
every inline-asm operand stays in that layout split by pair. That keeps
`tl.sum` over a row's 16 lanes the halving tree native adds in. Every output
of a multi-step asm block is early-clobber (`=&r` / `=&f`): the blocks write
some outputs before they read their last inputs, and a plain output may share
a register with an input still to be read.

## Inputs

bf16 `x_THV` and `gate_THV` of one shape `[T, H, 128]` (T, H >= 1), with
`x_THV` contiguous, and a bf16 or fp32 `weight_V` `[128]`. `eps` is a runtime
argument; a non-contiguous gate is copied to contiguous, and a tensor that
isn't 4-byte aligned (the kernels load bf16 pairs as int32) to one that is.
`kernels.covers` checks these; the interface runs native on other inputs,
which is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | the order of native's fused RMSNorm, forward and backward, and ATen's roundings of the gating |
| Batch invariant | yes | each row is computed alone; only the weight gradient sums over rows, in native's order |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132,
nvidia-cutlass-dsl 4.8.1 and Triton 3.9.0. Native's order belongs to torch's
fused RMSNorm and the compiler it is built with, and its weight gradient's
blocking to the GPU's SM count. Other torch builds, cutlass-dsl versions or
GPUs can change it. Nothing checks the target at run time.

Verified bitwise against native on that target, for `out` and every gradient:
- at the models' H (96), `eps=1e-5`, at T in {1, 2, 17, 129, 256, 4096,
  65536}, 8 seeds each;
- the same shapes with extreme values (rows scaled from 1e-6 to 1e6,
  saturated and zero gates, zero rows), 3 seeds each;
- every bf16 gate, shuffled across rows and in order, and rows that don't
  fill the last 8-row tile (H = 5), with a bf16 and an fp32 weight; and
  rows scaled by 1e-30 and 1e30, inf and NaN in `x` and `dy`;
- the forward with each of its launches for a bf16 weight forced: T in {1,
  2, 3, 17, 43, 129, 256, 4096, 6000, 16384} at H = 96, 5 and 1, T = 65536
  at H = 96, every bf16 gate (shuffled and in order), rows scaled from 1e-6
  to 1e6, and inf, NaN and saturated gates; `out` against native and `rstd`
  against the previous forward's.

`tests/test_sigmoid_gated_rmsnorm.py` checks each claim at the test cases and
every model at 4096 tokens, and each forward launch on every bf16 gate.

## Performance

`python benchmarks/bench.py sigmoid_gated_rmsnorm --regime both --compile-tries 3`
on GB300, microseconds at 16k tokens:

| Models | H | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Kimi K3, Kimi K3.1 | 96 | 1309.5 / 1883.1 | 178.6 / 346.6 | 177.5 / 324.4 |

At 4k to 256k tokens:
- forward: 6.7x to 7.8x native's speed (geomean 7.38x), and 0.985x
  `torch.compile`'s time (geomean, 0.956x to 1.011x);
- backward: 5.2x to 6.1x native's speed (geomean 5.79x), and 0.92x
  `torch.compile`'s time (geomean, 0.80x to 0.98x).

The RL forward (16 to 8192 tokens, inference mode) takes 0.92x
`torch.compile`'s kernel time (CUPTI `fwd_kernel_us`, geomean, 0.65x to
1.01x). Run interleaved with it in one process, it takes 0.99x to 1.00x at 1k
to 8k tokens, where `torch.compile` runs at a bf16 elementwise kernel's speed,
and 0.66x to 0.88x at 64 to 256 tokens.

Host time per call: after a kernel's first launch with a given
specialization, it launches as the compiled kernel (`_launch`), without
`JITFunction.run`'s per-call specialization; tensors that aren't 16-byte
aligned and launches with a Triton launch hook set (a profiler's) take
`JITFunction.run`'s path. With the weight gradient stored in the weight's
dtype by its sum kernel, the inference forward takes ~24 us through the
interface (47 us when every launch went through `JITFunction.run`),
`kernels.forward` 14 us (37) and `kernels.backward` 29 us (91), on GB300's
Grace CPU.

`torch.compile` doesn't match native's bits: it uses approximate `exp` and
division, and adds each row in its own order. On an idle GPU the forward is
memory-bound from about 1k tokens. Right after GEMMs, when the GPU runs at
its power cap and lower clocks, the forward takes 0.91x to 1.00x
`torch.compile`'s time at 4k to 256k tokens and the backward 0.82x to 1.07x
(slower only from 16k tokens, where the exact sigmoid's arithmetic costs more
than the approximate one).

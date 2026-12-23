# kernels/triton/silu_gated_rmsnorm

The `triton` backend of
[`interfaces.silu_gated_rmsnorm`](../../../interfaces/silu_gated_rmsnorm.py):
hand-written Triton kernels (`kernels.py`) for `rms_norm(x, weight) *
silu(gate)` over each head's V = 128 values, run as custom ops by a
`TritonOp` (`__init__.py`).

Native casts `x`, the gate and the weight to fp32, runs torch's fused RMSNorm
on the fp32 rows (on sm_90 and newer, `torch._native`'s CuTe-DSL kernel),
multiplies by ATen's SiLU of the gate and casts back to bf16, each step a
kernel of its own. These kernels do it in one pass forward and one pass
backward, plus a small sum for the weight gradient:

- Forward: a program takes 8 rows (one per token and head), or 16 tokens of
  one head when `x` is token-minor. It sums each row's squares, writes `out`
  and the per-row `rstd`, which the custom op saves with `x`, the gate and
  the weight for the backward. It issues all its loads (`x`, the gate, the
  weight) before it uses any of them.
- Backward: native's persistent grid of blocks, one block per program (8-row
  tiles, 2 rows per thread). Each program computes `grad_x` and `grad_gate`
  for its rows and accumulates the weight gradient over them as native's
  kernel does, in the block's 8 slots, and asks L2 for its next tile while it
  works on the current one. A second kernel adds the blocks' partial sums in
  native's order (`reduce_rows_kernel`'s, a copy that issues its loads 8 rows
  at a time).
- Every kernel starts as a programmatic dependent launch (waiting on the
  kernel before), so its launch overlaps that kernel's end.

Each thread holds one lane of a row (its 8 columns, as bf16 pairs), so a
lane's fma chains run in its registers and a row's 16 lanes combine by warp
shuffles, with no shared memory except to transpose a token-minor `x`.

The norm adds in the CuTe-DSL kernel's order, which
[`rmsnorm_order.py`](../rmsnorm_order.py) spells out:
- Each fp32 row is split into 16-byte vectors over 16 lanes.
- Each lane runs a sequential fp32 fma chain over its vectors.
- The lanes combine by halving trees.
- `rstd = rsqrt.approx.ftz(div.rn(sum, V) + eps)`, and the input gradient's
  multiply is folded into the subtraction.
- The weight gradient takes native's grid of `min(rows, 16 * SMs)` blocks,
  its 8 row slots per block and its final sum's layout.

The gating rounds as ATen's elementwise kernels do: CUDA's `expf` and IEEE
division in the SiLU, and in its backward the one multiply-add nvcc contracts
(`1 + g * (1 - s)`). Kernels launch with fp fusion off, so nothing else is
contracted. The forward's launch shape (rows per program, warps) never changes
the bits.

The gate is bf16, so its SiLU and sigmoid are functions of 16 bits, and the
kernels' shortcuts are checked bit for bit on all 65536 of them. When every
gate of a call is `|g| < 87`, the kernels run libdevice's `expf` steps without
`.sat` (a no-op there), add the exponent scale to `e`'s bits with one integer
multiply-add, and from `rcp.approx(1 + e)` take one correction step for the
SiLU and one Newton step for the sigmoid: for every such gate both are already
`div.rn`'s quotients. Otherwise the call runs libdevice's `expf` and
`div.rn`. The arithmetic is packed two elements per f32x2 instruction (two
rows of a column in the backward), and the steps run negated, which keeps the
sign of a zero gate's SiLU.

## Inputs

bf16 `x_THV` and `gate_THV` of one shape `[T, H, 128]` (T, H >= 1), and a
bf16 or fp32 `weight_V` `[128]` (the models keep it in fp32). `x_THV` is
contiguous or token-minor (storage `[H, V, T]`, as the packed GatedDeltaNet
kernel returns it). The forward reads a token-minor `x_THV` in place (a
program takes a block of tokens of one head); the backward starts with one
transposing copy of it. A non-contiguous gate is copied to contiguous, and a
tensor the kernels load as int32 pairs of bf16 (a contiguous `x_THV`, the
gate, `dy`, a bf16 weight) that isn't 4-byte aligned to one that is. `eps` is
a runtime argument. `kernels.covers` checks these; the interface runs
native on other inputs, which is bitwise with itself.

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
- at every model's H (12, 16, 32, 48, 64, 128), fp32 weight, `eps=1e-6`, at T
  in {1, 2, 17, 129, 256, 4096, 65536}, 8 seeds each, with `x_THV`
  contiguous and token-minor;
- the same shapes with extreme values (rows scaled from 1e-6 to 1e6,
  saturated and zero gates, zero rows), 3 seeds each.

`tests/test_silu_gated_rmsnorm.py` checks each claim at the test cases and
every model at 4096 tokens, and the triton kernels at every bf16 gate value.

## Performance

`python benchmarks/bench.py silu_gated_rmsnorm --tokens 4096 16384 65536` on
GB300 (token-minor `x_THV`), microseconds at 16k tokens:

| Models | H | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3.6 27B (TP4), Qwen3.8 27B (TP4) | 12 | 207.6 / 282.3 | 53.4 / 164.9 | 35.6 / 70.4 |
| Qwen3.5 0.8B and 2B, Qwen3.6 35B-A3B (TP2) | 16 | 274.5 / 374.7 | 66.3 / 224.6 | 43.8 / 88.8 |
| Qwen3.5 4B, 9B and 35B-A3B, Qwen3.6 35B-A3B, Qwen3.8 2.4T-A95B (TP4) | 32 | 529.4 / 726.5 | 105.4 / 518.9 | 76.5 / 158.5 |
| Qwen3.5 27B, Qwen3.6 27B, Qwen3.8 27B | 48 | 779.4 / 1072.0 | 164.1 / 784.4 | 109.3 / 229.8 |
| Qwen3.5 122B-A10B and 397B-A17B | 64 | 1035.0 / 1428.1 | 195.6 / 1032.1 | 142.1 / 299.4 |
| Qwen3.8 2.4T-A95B | 128 | 2049.7 / 2812.4 | 375.5 / 3810.1 | 274.4 / 590.6 |

Over every model at 4k to 64k tokens:
- forward: 3.3x to 7.5x native's speed (geomean 6.29x), and 0.69x
  `torch.compile`'s time (geomean, 0.63x to 0.73x);
- backward: 2.8x to 4.9x native's speed (geomean 4.27x), and 0.29x
  `torch.compile`'s time (geomean, 0.13x to 0.51x).

At 16k and 64k tokens with H = 16 to 64, the forward reaches 72% of the DRAM
roofline and the backward 57% (bytes-weighted). A token-minor `x_THV`'s
backward includes its transposing copy, which the roofline doesn't count.
With a contiguous `x_THV` at 2M rows (T * H) the forward takes 246.8 us (82%
of the roofline) and the backward 425.1 us (80%). The backward's time
includes the weight gradient's final sum.

Right after ~30 ms of GEMMs (lower clocks), at 2M contiguous rows the
forward takes 287 to 295 us (`torch.compile` 317 to 322 us) and the backward
475 to 484 us (621 to 627 us); at the token-minor cases above the forward
takes 0.16x to 0.56x `torch.compile`'s time and the backward 0.23x to 0.43x.
At RL sizes (16 to 1024 tokens) the forward's kernel time (CUPTI) is
2.5 to 21.9 us, 0.43x to 0.69x `torch.compile`'s.

`torch.compile` doesn't match native's bits: it uses approximate `exp` and
division, and adds each row in its own order.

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

- Forward: a program takes a few rows (one per token and head). It sums each
  row's squares, writes `out` and the per-row `rstd`, which the custom op
  saves with `x`, the gate and the weight for the backward. It issues all its
  loads (`x`, the gate, the weight) before it uses any of them.
- Backward: native's persistent grid of blocks, two blocks per program side by
  side (16 consecutive rows per step). Each program computes `grad_x` and
  `grad_gate` for its rows and accumulates the weight gradient over them as
  native's kernel does, each block in its own slots. A second kernel adds the
  blocks' partial sums in native's order.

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
[`exact_div.py`](../exact_div.py) issues that `expf` and the division's
fast path itself, packed two elements per instruction, and the full
division only when an element is outside the fast path's exact range
(one check per call of 4 to 16 elements). The backward gets the SiLU and
the sigmoid of each gate from one `expf` and one reciprocal, with the same
fast path and check.

## Inputs

bf16 `x_THV` and `gate_THV` of one shape `[T, H, 128]` (T, H >= 1), and a
bf16 or fp32 `weight_V` `[128]` (the models keep it in fp32). `x_THV` is
contiguous or token-minor (storage `[H, V, T]`, as the packed GatedDeltaNet
kernel returns it). The forward reads a token-minor `x_THV` in place (a
program takes a block of tokens of one head); the backward starts with one
transposing copy of it. A non-contiguous gate is copied to contiguous. `eps`
is a runtime argument. `kernels.covers` checks these; the interface runs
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
every model at 4096 tokens.

## Performance

`python benchmarks/bench.py silu_gated_rmsnorm --tokens 4096 16384 65536` on
GB300 (token-minor `x_THV`), microseconds at 16k tokens:

| Models | H | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3.6 27B (TP4), Qwen3.8 27B (TP4) | 12 | 207.0 / 283.4 | 54.0 / 164.8 | 37.6 / 74.7 |
| Qwen3.5 0.8B and 2B, Qwen3.6 35B-A3B (TP2) | 16 | 273.7 / 373.2 | 66.3 / 226.0 | 47.9 / 94.1 |
| Qwen3.5 4B, 9B and 35B-A3B, Qwen3.6 35B-A3B, Qwen3.8 2.4T-A95B (TP4) | 32 | 529.0 / 726.4 | 106.4 / 518.6 | 82.7 / 164.6 |
| Qwen3.5 27B, Qwen3.6 27B, Qwen3.8 27B | 48 | 779.6 / 1072.9 | 163.2 / 785.1 | 119.5 / 237.5 |
| Qwen3.5 122B-A10B and 397B-A17B | 64 | 1043.4 / 1428.3 | 196.5 / 1034.4 | 156.3 / 307.1 |
| Qwen3.8 2.4T-A95B | 128 | 2048.5 / 2814.0 | 375.5 / 3810.5 | 299.7 / 602.7 |

Over every model at 4k to 64k tokens:
- forward: 3.4x to 6.9x native's speed (geomean 5.86x), and 0.74x
  `torch.compile`'s time (geomean, 0.65x to 0.80x);
- backward: 2.4x to 4.8x native's speed (geomean 4.07x), and 0.30x
  `torch.compile`'s time (geomean, 0.13x to 0.58x).

At 16k and 64k tokens with H = 16 to 64, the forward reaches 67% of the DRAM
roofline and the backward 56% (bytes-weighted). A token-minor `x_THV`'s
backward includes its transposing copy, which the roofline doesn't count.
With a contiguous `x_THV` the forward reaches 78% and the backward 77% (61%
to 80% and 59% to 79% per case; at 2M rows, T * H, 258.5 us and 436.6 us).
The backward's time includes the weight gradient's final sum
(`reduce_rows_kernel`, 8 to 13 us).

`torch.compile` doesn't match native's bits: it uses approximate `exp` and
division, and adds each row in its own order.

# kernels/triton/ple_gate

The `triton` backend of [`interfaces.ple_gate`](../../../interfaces/ple_gate.py):
hand-written Triton kernels (`kernels.py`) for the PLE layer's gate, run as
custom ops by a `TritonOp` (`__init__.py`).

Native runs three grouped offset RMSNorms as separate eager ops, each of which
copies its input to fp32, runs torch's fused RMSNorm over each group of D
channels (on sm_90 and newer, `torch._native`'s CuTe-DSL kernel), multiplies
by `1 + weight` and casts to bf16. They normalize the key and x; then the
gated value. Between them it runs `(key * query).sum(-1)` (ATen's sum of the
bf16 product), the bf16 ops on the [T, S] scores (scale, `abs`, `clamp_min`,
`sqrt`, times `sign`, `sigmoid`), and `gated = sigmoid(score) * value`. Its
backward sums bf16 gradient products over D (for the score) and over S (for
the value), and each weight's fp32 gradient product over T. These kernels do
it in one forward and two backward passes, plus the weight gradients' sums:

- Forward: one program per group row (or a few rows), T * S rows of D. It
  normalizes the key and x rows, sums their bf16 product, runs the score ops,
  gates the value row and normalizes it. It writes `gated`, `out`, the bf16
  score sums and the three per-row `rstd`s, which the custom op saves with the
  inputs and `gated` for the backward. Up to 2^15 rows with D <= 3072 (every
  RL size at the uses' dims) it stages each row's loads; see Performance.
- Backward:
  - One program per token. For each stream, it computes the third norm's
    input gradient plus `gated`'s own gradient. It sums that times `value`
    over D, and runs the score ops' gradients to get the score sum's
    gradient. It sums that times `sigmoid(score)` over the streams for the
    value's gradient.
  - One program per group row, for the key and x norms' input gradients.
  - The three weight gradients: their fp32 products summed over T,
    recomputed instead of stored.

Every sum adds in the order of the native kernel that does it. `kernels.py`'s
docstring spells each one out:
- The norms run in the CuTe-DSL kernel's order, which the fused-norm kernels
  share from `kernels/triton/rmsnorm_order.py`, with 4 fp32 per vector.
- ATen's sums over D: 8-element vectors, ATen's lanes per row for the number
  of rows, 8 accumulators per lane added in order, then a halving tree over
  the lanes.
- ATen's sum over S: the S products in order.
- ATen's sums over T: its threads, warps and CTAs per T and SM count, each
  thread's 4 accumulators, and the trees that combine them.
- The score ops round to bf16 after each op, with `sqrt.rn`, `div.rn` and
  libdevice's `expf`. Their gradients follow eager autograd's formulas op by
  op.

The launch shape (rows per program, warps) and the forward's staging (which
loads run first) never change the bits.

## Inputs

Contiguous bf16 `key_TC` and `x_TC` `[T, C]` (any T >= 1), `value_TD`
`[T, D]` and the three weights `[C]`, where `C = S * D`. S must be at most 4,
and D a multiple of 8 from 128 up to (not including) 12288. `eps` is a
runtime argument. `kernels.covers` checks these; the interface runs native on
other inputs (no model's): native is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | the order of native's fused RMSNorm and of each ATen reduction native runs |
| Batch invariant | as native's | each row is computed alone. One exception is shared with native: below 16 group rows (T * S), the lanes per row of ATen's sum over D change with the row count. The bf16 score sum almost always rounds that away. The weight gradients sum over rows, as native's do |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132,
nvidia-cutlass-dsl 4.8.1 and Triton 3.9.0. Native's norm order belongs to
torch's fused RMSNorm and the compiler it is built with. The other orders
belong to ATen's reductions and the SM count. Other torch builds, cutlass-dsl
versions or GPUs can change them. Nothing checks the target at run time.

Verified bitwise against native on that target:
- Forward and backward at the uses' dims (S = 4, D in {2048, 2560},
  `eps=1e-6`):
  - T in {1, 2, 17, 129, 256, 4096}, 14 seeds each, including wide-range,
    outlier and zero inputs;
  - T = 65536 with 10 of those seeds;
  - T = 131072.
- (S, D) in {(2, 128), (3, 1024), (1, 4096), (4, 136), (2, 2880), (4, 1000)}
  at T in {1, 2, 3, 17, 4096}, 4 seeds each.
- The forward's staged path and its loop path, each forced, against main
  0e7b2f36's forward (every output and saved tensor) and native at the uses'
  dims: T in {1, 2, 3, 5, 16, 17, 64, 129, 256, 1000, 1024, 2048, 4096,
  8191, 8192, 8193} with random, wide-range, outlier, zero, aligned (large
  score) and tiny inputs.
- The score ops' forward and backward against eager autograd at every finite
  bf16 score sum, with 6 gradient seeds, for D in {64, 128, 1024, 2048, 2560,
  4096}.

`tests/test_ple_gate.py` checks each claim at the test cases and every use at
4096 tokens, and both forward paths at the uses' dims and at D with a partial
last vector or fewer lanes.

## Performance

`python benchmarks/bench.py ple_gate --compile-tries 3` on GB300, microseconds
at 16k tokens (S = 4):

| Model | D | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3.8 Flash Next 125B-A6B-text | 2560 | 3305.8 / 6221.6 | 367.2 / 2190.1 | 320.1 / 861.5 |
| Qwen4 35B-A3B | 2048 | 2652.5 / 4969.1 | 248.5 / 1053.3 | 240.7 / 693.1 |

Over both dims at 4k to 256k tokens:
- forward: 10.3x to 12.6x native's speed (geomean 11.5x), and 0.87x
  `torch.compile`'s time (geomean, up to 1.03x at D = 2048 and 256k tokens);
- backward: 6.2x to 7.8x native's speed (geomean 7.17x), and 0.52x
  `torch.compile`'s time (geomean, up to 0.83x at 4k tokens).

RL forward kernel time (CUPTI, inference mode) at 16 to 8192 tokens: 0.50x
to 1.00x `torch.compile`'s at D = 2560 and 0.69x to 0.91x at D = 2048.

Up to 2^15 rows (8k tokens) the forward runs one row per warp, latency bound:
- Its last two passes load `value` and store `gated` or `out` step by step. A
  load can't move above a store that may alias it, so each step waited for
  DRAM. With D <= 3072 the kernel instead prefetches the row's lines into L1,
  issues all of its value and conv weight loads first, holds them in
  registers, and stores `gated` and `out` in one last pass. That took 16
  tokens from 21 to 5.3 us at D = 2560.
- Each loop is unrolled twice (the score loop in two halves when staged).
- It reads the key and x rows with L2's evict_last priority for the score's
  second read (then evict_first) and stores its outputs evict_first.

Above 2^15 rows the staged rows' 223 registers would cap the warps per SM, so
the forward keeps its loop shape there. `torch.compile`'s forward at D = 2048
varies by up to 10% from one compile to the next (its autotuned config), so
the ratio at 64k and 256k tokens there moves between about 0.95x and 1.05x
with the same Triton time.

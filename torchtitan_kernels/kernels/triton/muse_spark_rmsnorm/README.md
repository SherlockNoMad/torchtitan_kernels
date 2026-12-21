# kernels/triton/muse_spark_rmsnorm

The `triton` backend of
[`interfaces.muse_spark_rmsnorm`](../../../interfaces/muse_spark_rmsnorm.py):
hand-written Triton kernels (`kernels.py`) for `rms_norm(x, (weight +
gain_center).to(x.dtype))`, or `rms_norm(x)` for the norms without a weight,
run as custom ops by two `TritonOp`s (`__init__.py`).

Native rounds `weight + gain_center` and casts it to x's dtype (one or two
ATen elementwise kernels), then runs torch's fused RMSNorm: on sm_90 and newer,
`torch._native`'s CuTe-DSL kernel, already close to the DRAM roofline. Its
backward runs that kernel's input and weight gradients (a persistent grid
plus a final sum of its partials), and casts the weight gradient to the
weight's dtype. These kernels:

- Forward: a program per row. It sums the row's squares, writes `out` and
  the row's `rstd`, and folds the weight's roundings into the output
  multiply. Program 0 also writes the effective weight in x's dtype, which
  the custom op saves with `rstd` for the backward.
- Backward without a weight: a program per row writes `grad_x`.
- Backward with a weight: native's persistent grid. Program `b` takes rows
  `b, b + programs, ...`, writes their `grad_x` and adds the weight's
  products into its partial in native's order; `reduce_rows_kernel` sums the
  partials as native's final kernel does. Where the row fits in registers
  (D = 4096 bf16, D = 8192 fp32), the next row is loaded into registers while
  the current one is computed, and the weight stays in registers; at
  D = 8192 bf16 the next row is prefetched into L2 and the weight is read
  from cache.

A program spreads its row over groups of warps, group `h` holding a
contiguous run of each lane's vectors: at the models' D, two groups (bf16) or
four (fp32) in the one-row kernels, and two in the weighted backward where
the row fits in registers.

The norm adds in the CuTe-DSL kernel's order, which
[`rmsnorm_order.py`](../rmsnorm_order.py) spells out:
- Each row is split into 16-byte vectors, with the kernel's lanes per row.
- Each lane runs a sequential fp32 fma chain over its vectors. With `H`
  groups of warps the chain runs in `H` passes, pass `p` continuing from
  where group `p - 1` left it (every group runs every pass and keeps only its
  own), so the order doesn't change.
- The lanes combine by halving trees.
- `rstd = rsqrt.approx.ftz(div.rn(sum, D) + eps)`, and the input gradient's
  multiply is contracted as the fused kernel's compiler contracts it:
  `fma(dy, w, -((x * rstd) * mean)) * rstd` with a weight,
  `fma(-(x * rstd), mean, dy) * rstd` without one.
- The weight gradient takes native's grid of `weight_grad_programs` programs,
  one row per step, and its final sum's layout.

Kernels compile with fp fusion off (nothing else is contracted) and without
flushing denormals; indexing is int64. The launch shapes (warps, the group
split, prefetching) never change the bits.

## Inputs

Contiguous bf16 or fp32 `x_TD` `[T, D]` with T >= 1, 16-byte aligned (native's
RMSNorm takes another path otherwise), and no weight or a contiguous bf16 or
fp32 `weight_D` `[D]` (the models pass bf16, or fp32 where FSDP doesn't cast
the norm's weight). D is a multiple of the 16-byte vector from 4096 bf16 or
2048 fp32 elements up to 32 KiB rows: from there native's backward holds at
least 64 bytes of a row per thread, so it reloads `dy * w` from shared
memory, which sets the input gradient's contraction (below it the compiler
contracts the other multiply), and up to there neither direction splits a
row across a CTA cluster. `gain_center` and `eps` are runtime arguments.
`kernels.covers` checks these; the backend raises `ValueError` on other
inputs (native runs them).

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | the order of native's weight roundings, its fused RMSNorm forward and backward, and its final sum of the weight gradient |
| Batch invariant | yes | each row is computed alone; only the weight gradient sums over rows, in native's order |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1 and Triton 3.9.0. Native's order belongs to torch's fused RMSNorm and
the compiler it is built with; the weight gradient's grid also depends on the
GPU's SM count. Other torch builds, cutlass-dsl versions or GPUs can change
it. Nothing checks the target at run time.

Verified bitwise against native on that target (outputs, `grad_x` and
`grad_weight`):
- every use in `MODEL_DIMS` with its dtypes, `gain_center` and `eps`, and the
  weighted uses also with an fp32 weight (bf16 and fp32 x), at T in {1, 2, 3,
  17, 129, 256, 303, 304, 305, 1000, 4096, 9999} with 3 seeds, and at
  T in {4096, 65536} with 14 seeds;
- D in {4096, 4104, 5120, 6144, 8200, 12288, 16384} (bf16) and {2048, 2056,
  3072, 4096, 6144, 8192} (fp32), without a weight and with a bf16 or fp32
  one (other `gain_center` and `eps`), at T in {1, 17, 305, 4096}, 2 seeds;
- inputs scaled by 1e-20, 1e-6, 1e3 and 1e15 (and `eps = 0`) at the models'
  D;
- T = 262144 and 300001 at D = 8192 (2^31 elements and more: int64 offsets),
  bf16 without and with a weight and fp32 with a bf16 weight.

`tests/test_muse_spark_rmsnorm.py` checks each claim at the test cases and
every use at 4096 tokens.

## Performance

`python benchmarks/bench.py muse_spark_rmsnorm` on GB300, microseconds at 16k
tokens:

| Use | x, weight | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| tok_embeddings.norm | bf16 [T, 8192], none | 82.7 / 133.7 | 82.4 / 119.2 | 82.5 / 121.4 |
| attention_norm/ffn_norm | fp32 [T, 8192], bf16 | 160.5 / 245.5 | 162.3 / 298.0 | 158.0 / 243.6 |
| post_attention_norm | bf16 [T, 8192], none | 82.9 / 133.7 | 82.4 / 119.3 | 82.9 / 121.5 |
| pre_expert_norm | bf16 [T, 4096], bf16 | 48.9 / 101.3 | 45.6 / 93.0 | 47.1 / 82.4 |
| norm | bf16 [T, 8192], bf16 | 85.5 / 135.0 | 84.0 / 169.8 | 84.6 / 132.2 |

Over every use at 4k to 256k tokens (20 cases):
- forward: 1.000x to 1.108x native's speed (geomean 1.014x), and 1.016x
  `torch.compile`'s time (geomean; 0.974x to 1.123x, worst for
  pre_expert_norm at 4k tokens);
- backward: 0.984x to 1.241x native's speed (geomean 1.091x), and 0.692x
  `torch.compile`'s time (geomean; 0.041x to 1.098x, worst for
  pre_expert_norm at 256k tokens).

Native's forward already reaches 88% to 91% of the bench's DRAM roofline
from 64k tokens, so these kernels tie it there; they gain most at 4k tokens
and in the backward. The one case under native's speed, attention_norm's
backward at 4k tokens (0.984x), is within run-to-run noise: two reruns
measured 1.004x and 1.006x, and its launch shape was the fastest of four
tried (one or two groups of warps, the next row in registers or prefetched
into L2).

`torch.compile` doesn't add in native's order, and is faster in a few
cases. The forward takes 1.02x to 1.12x its time for pre_expert_norm (1.12x
at 4k tokens) and 1.06x to 1.07x for the bf16 D = 8192 uses at 4k tokens,
and is within 1% of it or faster elsewhere. The backward takes 1.10x its
time for pre_expert_norm at 256k tokens, and 1.06x for the norms without a
weight at 4k tokens (1.02x at 16k). Native's order makes each lane's sum a
sequential chain of fmas (64 per lane in pre_expert_norm's forward) where
`torch.compile` sums a tree, which is the likely cost at 4k tokens, where
the kernels don't fill the GPU. The weighted backward takes native's
persistent grid (304 programs on GB300), which the weight gradient's order
fixes; each program walks its rows one at a time, so at D = 4096 two
programs per SM keep fewer bytes in flight than `torch.compile`'s split of
the rows. `torch.compile`'s backward for attention_norm/ffn_norm and norm
at 256k tokens takes 63 ms and 44 ms.

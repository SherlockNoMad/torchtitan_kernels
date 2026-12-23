# kernels/triton/sparse_indexer_teacher

The `triton` backend of
[`interfaces.sparse_indexer_teacher`](../../../interfaces/sparse_indexer_teacher.py):
a hand-written Triton kernel (`kernels.py`) for the sparse indexer's
distillation target,
`sum_h exp(where(valid, logits * softmax_scale - lse, -inf)) / num_heads`,
run as a custom op by a `TritonOp` (`__init__.py`). It is forward only (the
op takes no gradient).

Native runs 7 kernels and a copy over the fp32 `[T, H, K]` logits: the
scale, the LSE subtraction, the mask's inversion, `masked_fill` (a copy, then
the fill), `exp`, the sum over heads and the division. This kernel reads the
logits once: each program takes one token and a block of
slots, computes each head's term with native's roundings (the scale rounded
to fp32, CUDA's accurate `expf`, the division as a multiply by the fp32
reciprocal of `num_heads`) and adds the heads in the order of ATen's
strided sum:

- H < 64: one thread per output adds head h into accumulator h % 4, then
  `((a0 + a1) + a2) + a3`;
- H >= 64: 4 warps split the heads, warp y adds heads `y + 4 (4 j + i)`
  into accumulator i and chains them, and the warps fold as
  `(y0 + y2) + (y1 + y3)`.

ATen lays this sum out as the column sum of an `[H, T * K]` (its outputs are
the (token, slot) pairs), so the kernel takes the layout from
`kernels/triton/column_sum_order.py`'s `column_sum_config` and folds the
warps with its `warp_tree`.

A block of 128 slots with no valid slot reads none of its logits and stores
+0, which is what native's sum of `exp(-inf)` terms gives. Only H >= 64 (4
warps) with at most one of the head and slot masks skips blocks; with fewer
heads, the wait for the valid slots before the logits load costs more than
it saves. The indexer pads a token's top-k with -1 after its candidates. A
token at document position p has min(p + 1, K) candidates in Kimi K3.1
(compress ratio 1), so short documents leave most blocks empty. When H is a
multiple of the heads a step reads (4 x the warps), or K a multiple of 128,
the loads drop that mask.

## Inputs

Contiguous fp32 `logits_THK` with T >= 1, 1 <= H <= 256, K % 4 == 0 and
T x K >= 128; fp32 `attn_lse_TH` (any strides, as the model's transposed
`[H, N]` slice); contiguous bool `valid_TK`; 1 <= `num_heads` < 2^24; and no
input that requires grad (the kernel has no backward). ATen's layout depends on K % 4 (4 outputs per
thread) and T x K (32 threads along the outputs). `kernels.covers` checks
these; the interface runs native for other inputs.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shape, no atomics |
| Bitwise with native | on the target below | native's elementwise roundings and ATen's order for the sum over heads |
| Batch invariant | yes | each (token, slot) sums its own heads, in an order fixed by H and K |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The order belongs to ATen's reduction, and the roundings to the
compiler ATen is built with. Other torch builds or GPUs can change them.
Nothing checks the target at run time.

Verified on that target, every bit of the output compared (NaN payloads
and signed zeros included), against native:
- every flavor (H = 64, 128, 96 with its softmax scale) at T in
  {1, 2, 3, 17, 37, 64, 128} and K in {8, 40, 64, 300, 302, 512, 1024,
  2048}, 8 seeds each, with each of 8 valid-slot patterns: a random prefix
  per token, a random suffix, half the slots scattered, 0.3% scattered
  (most blocks empty), all, none, only the last slot, and min(p + 1, K)
  for a random document position p (K = 302 and T x K < 128 check the
  fallback);
- tensor-parallel head counts (H = heads / 2, / 4, / 8 with `num_heads` all
  heads) and H in {1, 3, 4, 5, 16, 60, 63, 65, 67, 100, 192, 255, 256},
  around ATen's 4-warp split at H = 64, at T in {3, 37, 128} and K in
  {512, 1000, 2048} (every mask combination), 4 valid-slot patterns, 4
  seeds;
- at every flavor, at its K and K = 1000, 8 seeds: logits scaled by 2^100
  (`exp` overflows to inf), an LSE that puts `exp` in fp32's denormals, NaN
  logits and infinite LSEs with a token that has no valid slot, tie-heavy
  logits, logits and LSEs drawn from every fp32 bit pattern, and a
  contiguous LSE;
- every flavor at its K with T in {1, 15, 16, 17, 4096}, and
  deepseek_v4_flash at T = 65535 (`logits_THK.numel()` just under 2^31, the
  kernel's limit) and T = 65536 (native).

All 2189 groups (14240 runs, 11551 through the kernel) were bitwise.

`tests/test_sparse_indexer_teacher.py` checks each claim at the test cases
and every model's chunk, and that uncovered inputs run native.

## Performance

`python benchmarks/bench.py sparse_indexer_teacher` on GB300, microseconds
for one 128-query chunk (the same case at every token count; the median
over 4k, 16k and 64k tokens):

| Model | Dims | native | torch.compile | triton | vs native |
|---|---|---|---|---|---|
| DeepSeek-V4 deepseek_v4_flash | H=64 K=512 | 49.9 | 15.1 | 10.9 | 4.58x |
| DeepSeek-V4 deepseek_v4_pro | H=128 K=1024 | 162.0 | 23.3 | 17.1 | 9.47x |
| Kimi K3.1 Kimi-K3.1-Pro | H=96 K=2048 | 256.2 | 29.6 | 19.9 | 12.87x |

Geomean 8.24x native, and 0.71x `torch.compile`'s time (0.72x to 0.73x for
deepseek_v4_flash and deepseek_v4_pro, 0.67x for Kimi-K3.1-Pro).

The time depends on the valid slots: the benchmark's case gives each token
a uniform number of them (about half the slots), and blocks without one are
skipped. With every slot valid, the same timer gives 12.0 (flash), 21.2
(pro) and 26.9 (Kimi) us.

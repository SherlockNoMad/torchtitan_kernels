# kernels/triton/sparse_indexer_topk_scores

The `triton` backend of
[`interfaces.sparse_indexer_topk_scores`](../../../interfaces/sparse_indexer_topk_scores.py):
hand-written Triton kernels (`kernels.py`) for the key gather around native's
GEMM and its backward, run as custom ops by a `TritonOp` (`__init__.py`).

Native gathers each slot's key row with `F.embedding` (a padding slot reads
row `t % S`), takes the q . k logits with one bf16 einsum, and runs the
`sparse_indexer_scores` region. Its backward runs the region's, the einsum's
(two batched GEMMs) and `F.embedding`'s, ATen's `embedding_dense_backward`:
a copy of the slot gradients out of the einsum backward's `[T, D, K]`
layout, a radix sort of the slots by row, a float32 sum per run of 10 slots
and a sum of each row's runs. The backend:

- Forward: one kernel computes each slot's row and validity and gathers the
  key rows; then native's einsum, the same call (the same cuBLAS kernel and
  bits; autograd runs native's einsum backward), then the
  `sparse_indexer_scores` interface's triton kernels.
- Backward of the gather: the same copy to `[T, K, D]`, a stable
  `torch.sort` of the slots by row (16-bit keys for a pool of at most 65536
  rows), and one kernel that sums each row's slots in ATen's order: one
  program per row, which loads 8 runs of 10 slots at a time (independent
  loads), sums each run from +0.0, and adds the run sums to the row's total
  in order. ATen writes the run sums to memory and reads them back in a
  second kernel.
- Under deterministic algorithms ATen sums the key gradient another way,
  and so does the backend (`_segment_sum_det_kernel`): each run's sum and
  the row's sum of runs are float-float pairs (ATen's `two_sum`/`det_add`);
  a row of at most 32 runs adds them in order, a longer one in 32 lanes
  (lane j adds runs j, j + 32, ...) folded by a halving tree; the pair
  rounds to bf16 once (`det_round`). The kernel checks
  `torch.are_deterministic_algorithms_enabled()` when the backward runs, as
  ATen does.

## Inputs

Contiguous CUDA bf16 `idx_q [T, H, D]`, `idx_k [S, D]` and `idx_w [T, H]`,
contiguous int32 `topk_indices` and `gather_indices [T, K]`, S >= 1, D a
power of 2 in [16, 256], and more than 3072 slots (T * K): ATen sums at most
3072 slots with another kernel (`embedding_backward_feature_kernel`, bf16
accumulation per 32 slots), which this backend doesn't model; it raises
`ValueError` there and for other inputs (`kernels.covers`). The gather takes
any H and K. The `sparse_indexer_scores` interface runs its triton kernels
for the models' (H, K) and its native ops for others, such as the smaller K
of a microbatch whose longest document is shorter than `index_topk *
compress_ratio`.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, a stable sort, no atomics |
| Bitwise with native | on the target below, with or without deterministic algorithms | native's GEMMs; the gather copies; the key gradient adds as ATen's does; the region's kernels are bitwise |
| Batch invariant | no | as native: the logits and the query gradient are cuBLAS batched GEMMs, which don't promise a batch's bits across batch counts |

Without deterministic algorithms, ATen adds the run sums with float32
atomics when the pool has fewer than 4 rows per SM (608 on GB300) and more
than 30 slots per row (`compute_grad_weight_atomic_accumulate`), so native
isn't deterministic there; this backend gives ATen's two-pass result there.

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Native's order belongs to torch's kernels and the compiler they are built
with. Other torch builds or GPUs can change it. Nothing checks the target at
run time.

Verified bitwise against native on that target (scores and the gradients of
`idx_q`, `idx_k` and `idx_w`, byte for byte), by
`tests/test_sparse_indexer_topk_scores.py`:
- every model at 7, 129, 256 and 4096 tokens, with or without deterministic
  algorithms (queries spread over 2^-12 to 2^12 per token in deterministic
  mode, where float32 and float-float sums round differently);
- K = 256 (H = 64) and K = 300 (H = 32), where the region runs native's ops;
- infinite and NaN queries, keys, weights and tangents, NaN payloads
  included;
- each input also used outside the op: one gradient per input, as native's;
- torchtitan's `_sparse_indexer_topk_scores` under `override_kernels`.

## Performance

`python benchmarks/bench.py sparse_indexer_topk_scores` on GB300 (no other
process on the GPU), microseconds at 16k tokens:

| Model | H, K, R | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| DeepSeek-V4 deepseek_v4_flash | 64, 512, 4 | 2627.3 / 6067.7 | 1202.4 / 12263.7 | 986.0 / 2469.1 |
| DeepSeek-V4 deepseek_v4_pro | 64, 1024, 4 | 5235.9 / 11776.7 | 2358.0 / 46239.5 | 1925.1 / 4719.8 |
| Kimi K3.1 Kimi-K3.1-Pro | 32, 2048, 1 | 6666.5 / 16806.8 | 3368.7 / 37443.1 | 3125.3 / 8137.4 |

Over every model at 4k to 64k tokens (9 cases):
- forward: 2.10x to 2.77x native's speed (geomean 2.49x), and 1.17x
  `torch.compile`'s speed (geomean; 1.08x to 1.24x);
- backward: 2.03x to 2.52x native's speed (geomean 2.31x), and 6.18x
  `torch.compile`'s speed (geomean; 3.26x to 9.80x).

The RL generator's forward (`--regime rl`: inference mode, few tokens),
kernel time (bench's `fwd_kernel_us`, CUPTI), microseconds, Kimi K3.1:

| tokens | native | torch.compile | triton |
|---|---|---|---|
| 16 | 30.1 | 11.0 | 10.1 |
| 32 | 36.0 | 16.5 | 13.2 |
| 64 | 46.3 | 17.4 | 17.5 |
| 256 | 120.4 | 60.7 | 56.8 |
| 1k | 455.5 | 226.7 | 211.6 |

The forward is the gather, native's GEMM and the region's kernel; only the
gather is this package's. It takes 32 slots per program in one warp (4
warps up to 16k slots, where they are faster): against 4 warps everywhere,
0.80x to 0.94x the gather's kernel time from 32k slots (16 Kimi K3.1
tokens) on, and the whole forward 0.91x to 0.99x the kernel time at RL
token counts and 0.95x to 0.97x the time at 4k to 64k tokens (0.83x to
0.93x the gather's time right after GEMMs).

At 16k tokens for pro (profiled separately, about): native's three GEMMs
take 0.95 ms each and the backward's copy of the slot gradients to
`[T, K, D]` 1.2 ms; the sort 0.4 ms; the gather wrote the selected keys at
about 6 TB/s (with 4 warps per program) and the segment sum reads the slot
gradients at about 6.3 TB/s.

# kernels/triton/sparse_indexer_topk_teacher

The `triton` backend of
[`interfaces.sparse_indexer_topk_teacher`](../../../interfaces/sparse_indexer_topk_teacher.py):
the sparse indexer's whole distillation target,
`p[t, k] = sum_h exp(softmax_scale * q[t, h] . cmp_k[gather[t, k]] - lse[t, h]) / num_heads`
for valid slots, 0 elsewhere. It takes no gradient.

Native runs, per 128-token chunk: ATen's `index` to gather the selected keys
into a contiguous `[128, K, D]` bf16 (134 MB at deepseek_v4_pro's dims), one
`torch.bmm(q, keys^T, out_dtype=float32)` for the `[128, H, K]` logits, the
`sparse_indexer_teacher` chunk (7 kernels over the fp32 logits), and a
`torch.cat` of the chunk targets. The backend keeps native's GEMMs and
replaces the rest; it runs as one custom op (`TritonOp`, `__init__.py`):

- the gather is a Triton copy (`kernels.py`): it moves the same rows as
  16-bit words into the same contiguous layout, so each bmm reads native's
  operands. On one chunk at the models' dims ATen's `index` writes 1.5 to
  3.6 TB/s, the copy 4.2 to 6.4 TB/s;
- each chunk's bmm is native's call: the same tokens per call, arguments,
  dtypes and layouts, so the same cuBLAS GEMM. The calls keep native's
  chunks because cuBLAS's bits for a token can depend on the number of
  tokens per call (on GB300, e.g. K = 33 at 16 heads, or a 1-token call at
  K = 129);
- the chunk's scale, exp and head sum are the `sparse_indexer_teacher` op's
  triton kernel (`kernels/triton/sparse_indexer_teacher`), which adds the
  heads in ATen's order for the chunk; for a chunk it doesn't take (K % 4 !=
  0 or fewer than 128 (token, slot) pairs: short documents, a short last
  chunk), that op's native, so the same bits either way;
- the backend works in steps of whole chunks, up to 1 GiB of keys and logits
  per step (`STEP_BYTES`; 5 chunks at deepseek_v4_pro, 12 at
  deepseek_v4_flash, 2 at Kimi-K3.1-Pro): one gather launch and one launch of
  the chunk op's kernel per step (a token's head-sum order is the same in any
  run of whole chunks the kernel takes), into buffers reused across steps,
  and the targets written in place. Native's 12 or so launches per chunk
  become a bmm per chunk and 2 launches per step, so the host stays ahead of
  the GPU; the transient memory is up to 1 GiB, against native's chunk
  (keys and about three logit tensors: 0.1 to 0.6 GiB);
- the valid mask (`topk >= 0`, and not padding) is computed once for all
  tokens, with native's ops.

## Inputs

On CUDA outside batch-invariant mode (native's fp32-output bmm; in
batch-invariant mode native takes an fp32 einsum, and the backend raises):
`q_THD [T, H, D]` (T >= 1) and `cmp_k_SD [S, D]` in bf16 or fp16 (one dtype,
the pool's rows contiguous), int32 or int64 `topk_indices_TK` and contiguous
`gather_TK [T, K]`, fp32 `attn_lse_TH [T, H]` (any strides, as the model's
transposed `[H, T]`), 1 <= H <= 256, a bool `[T]` `padding_mask_T` or None,
`chunk_size >= 1`, 1 <= `num_heads` < 2^24, all on one device, and no input
that requires grad.
`kernels.covers` checks these; the interface raises `ValueError` for other
inputs.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | a copy, cuBLAS's GEMMs, and a fixed-order head sum |
| Bitwise with native | on the target below | the same keys, native's GEMM calls, native's head-sum order per chunk |
| Batch invariant | no | as native: a token's GEMM and head sum can change with its chunk's length (a short last chunk) |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0 (and that build's cuBLAS). The head-sum order belongs to ATen's
reduction; other builds or GPUs can change it. Nothing checks the target at
run time.

Verified on that target, every bit of the output compared against native:
every `MODEL_DIMS` entry (DeepSeek-V4 flash and pro, Kimi K3.1 Pro, and their
TP shards) at 4096 tokens (documents of 4096 tokens: the full K) and at 520
and 129 tokens (K = tokens / R: K % 4 != 0 for DeepSeek-V4, K = 129 and a
1-token last chunk for Kimi); packed documents with padding at each flavor;
steps of 1, 2 and 3 chunks at every entry (700 tokens); 1 to 5 tokens (no
pool row, K = 0, for DeepSeek-V4); infinite and NaN queries and keys,
infinite LSEs, a token with no valid slot, repeated and negative pool rows;
and under `override_kernels`, torchtitan's function and
`SparseIndexerLoss._teacher` against their un-overridden selves.
`tests/test_sparse_indexer_topk_teacher.py` checks each.

## Performance

`python benchmarks/bench.py sparse_indexer_topk_teacher --tokens 4096 16384`
on GB300 (GPU time, CUDA graphs, L2 flushed), microseconds at 16384 tokens:

| Model | native | torch.compile | triton | vs native | vs compile |
|---|---|---|---|---|---|
| DeepSeek-V4 deepseek_v4_flash | 11653 | 4481 | 3712 | 3.14x | 0.83x |
| DeepSeek-V4 deepseek_v4_flash (TP2) | 9921 | 3768 | 3311 | 3.00x | 0.88x |
| DeepSeek-V4 deepseek_v4_flash (TP4) | 8881 | 3390 | 2985 | 2.98x | 0.88x |
| DeepSeek-V4 deepseek_v4_pro | 33602 | 8675 | 8147 | 4.12x | 0.94x |
| DeepSeek-V4 deepseek_v4_pro (TP2) | 21617 | 8094 | 6680 | 3.24x | 0.83x |
| DeepSeek-V4 deepseek_v4_pro (TP4) | 18130 | 6676 | 6068 | 2.99x | 0.91x |
| DeepSeek-V4 deepseek_v4_pro (TP8) | 16211 | 6022 | 5695 | 2.85x | 0.95x |
| Kimi K3.1 Kimi-K3.1-Pro | 49971 | 17050 | 15984 | 3.13x | 0.94x |
| Kimi K3.1 Kimi-K3.1-Pro (TP2) | 31321 | 21225 | 14031 | 2.23x | 0.66x |
| Kimi K3.1 Kimi-K3.1-Pro (TP4) | 24372 | 16493 | 13010 | 1.87x | 0.79x |

Over every case at 4096 and 16384 tokens: geomean 2.89x native (at least
1.87x), 0.86x `torch.compile`'s time (at most 0.95x). Native's bmm calls
take most of it (one pro chunk's bmm alone: about 41 of the 64 us per chunk).
Host time per call at 16384 tokens (bench.py's `host_fwd_us`, on a shared
host) was 5.5 to 16 ms against native's 28 to 53 ms: a bmm per chunk and 2
launches per step instead of 12 or so launches per chunk. At deepseek_v4_flash
and its shards it was above the GPU time (3.0 to 3.7 ms) on that host.

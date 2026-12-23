# kernels/triton/mask_padded_routes

The `triton` backend of
[`interfaces.mask_padded_routes`](../../../interfaces/mask_padded_routes.py):
hand-written Triton kernels (`kernels.py`) that give padding tokens' routes
expert id -1 and score 0, with the scores' gradient.

Native runs `masked_fill` twice, once per output. Each out-of-place
`masked_fill` is a device-to-device copy and an in-place fill kernel, so
the forward is four GPU operations and the backward (the tangent's
`masked_fill`) two.

These kernels run one launch each way:
- Forward: each program takes 512 consecutive routes of the flattened
  `[T, K]` tensors (4 warps, 4 routes a thread), reads each route's token
  from the padding mask, and writes both outputs: id -1 and score +0 for a
  padding token's route, the input's bits otherwise. 512 routes, not 2048,
  give 4x the programs: 320 at 16k tokens and K = 10, where 2048 left 80 of
  152 SMs busy, and less latency per program at RL token counts. Up to
  2048 routes (128 tokens at K = 16, 256 at K = 8) programs take 128
  routes, one a thread: 0.07 to 0.23 us less kernel time than 512 at 16
  and 64 tokens (of 1.6 to 1.9 us).
- Backward: the same walk over the tangent, writing +0 where the token is
  padding, 512 routes a program up to 2^17 routes and 2048 past that
  (where 512 measures up to 6% slower).

Full blocks load and store without masks; only the last block masks its
routes. The route count isn't a specialization (Triton's default
specializes integers on their divisibility by 16), so one compiled kernel
runs every T at a given K, dtype and index width.

At these sizes (0.1 to 100 MB) the GPU time is mostly launch and memory
latency, and host time is a large part of a call. A `JITFunction` launch
re-specializes its arguments on every call: about 10 us more host time than
launching the compiled kernel. `kernels._launch` keys compiled kernels on
what can change between calls (device, K, score dtype, index width) and
launches the compiled kernel directly when the inputs are 16-byte aligned.
Inputs that aren't (views that start off a 16-byte boundary) take the
`JITFunction` launch, and so does a call with a Triton launch hook set (a
profiler's).

A `TritonOp` (`__init__.py`) runs the forward and backward as custom ops.
It saves only the padding mask for the backward (`saved_primals`,
`saved_results`), as native's `masked_fill` backward does. The ids output
takes no gradient (`tangents`).

## Inputs

Contiguous CUDA tensors on one device: int64 `topk_expert_ids_TK` `[T, K]`,
bf16 or fp32 `topk_scores_TK` of the same shape, and a bool `padding_mask_T`
`[T]`. `kernels.covers` checks them; the interface raises `ValueError` for
other inputs. Indexing is int64: the kernels run past 2^31 routes.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | each output element is a copy or a constant |
| Bitwise with native | yes | the same copies and fills: -1 in int64, +0 in the score dtype; NaN payloads, infinities and -0 pass through unchanged |
| Batch invariant | yes | each route depends only on its own token |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. Nothing checks the target at run time.

Verified on that target against native, every bit compared, all bitwise
(the 128-route blocks: 288 more runs, K in {1, 6, 8, 10, 16, 22}, T from 1
to 65536 around the block edges, fp32 and bf16 scores of every bit pattern,
ids from -5 to 999, 30% padding tokens, forward and backward):
every model's K (6, 8, 10, 16) plus K = 1 and 22, with fp32 and bf16 scores,
at 0, 1, 2, 129, 4096 and 262144 tokens, with NaN, inf, -inf and -0 scores
and gradients; inputs that start off a 16-byte boundary (the ids, the
scores, the mask, the gradient); and 2^31 + 8000 routes (K = 8, bf16
scores), past the int32 range.

`tests/test_mask_padded_routes.py` checks each claim at the test cases and
every model at 4096 tokens, inputs that aren't 16-byte aligned (the
`JITFunction` launch) alternating with aligned ones, and that the backward
saves only the padding mask.

## Performance

`python benchmarks/bench.py mask_padded_routes` on GB300 (fp32 scores, as
the routers make them), microseconds at 16k tokens, every backend from one
run on one GPU:

| Models | Dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| DeepSeek V3 16B (+3) | K=6 | 15.1 / 10.3 | 8.9 / 6.9 | 8.2 / 7.2 |
| DeepSeek V3 671B (+9) | K=8 | 13.1 / 8.9 | 6.9 / 6.9 | 6.9 / 6.9 |
| Kimi K3 Kimi-K3 (+1) | K=16 | 15.1 / 10.9 | 8.9 / 8.0 | 8.9 / 6.9 |
| Qwen3.5 397B-A17B (+2) | K=10 | 15.1 / 10.6 | 7.8 / 6.9 | 7.9 / 6.9 |

These sit on the bench's 2 us steps (below), where a run moves a case by a
step: the forward's 512-route blocks measured 6.9 us at 16k tokens and
K = 6, 8 and 10 in an A/B/A run against the 2048-route blocks' 7.5 to 8.9.
Each call's kernel time from the CUDA profiler (CUPTI: median of 20 calls,
L2 flushed before each) resolves them. Microseconds, 2048-route blocks (the
mean of runs before and after on the same GPU) -> these (torch.compile),
forward:

| Models | Dims | 16 tokens | 256 tokens | 2048 tokens | 8192 tokens | 16384 tokens | 65536 tokens |
|---|---|---|---|---|---|---|---|
| DeepSeek V3 16B | K=6 | 2.66 -> 2.11 (1.98) | 2.82 -> 2.18 (2.50) | 2.65 -> 2.10 (2.67) | 2.72 -> 2.18 (2.72) | 2.78 -> 2.27 (2.75) | 3.94 -> 3.49 (3.87) |
| DeepSeek V3 671B | K=8 | 2.61 -> 2.02 (2.00) | 2.54 -> 1.92 (1.82) | 2.54 -> 2.08 (2.56) | 2.63 -> 2.22 (2.59) | 2.78 -> 2.35 (2.45) | 4.26 -> 3.87 (4.21) |
| Kimi K3 Kimi-K3 | K=16 | 2.50 -> 2.10 (1.98) | 2.57 -> 2.13 (2.56) | 2.58 -> 2.10 (2.56) | 2.78 -> 2.40 (2.46) | 3.17 -> 2.88 (3.14) | 6.24 -> 5.84 (6.13) |
| Qwen3.5 397B-A17B | K=10 | 2.70 -> 2.18 (1.98) | 2.65 -> 2.14 (2.78) | 2.69 -> 2.16 (2.66) | 2.77 -> 2.26 (2.75) | 3.03 -> 2.50 (2.62) | 4.79 -> 4.32 (4.62) |

backward (512-route blocks up to 2^17 routes, 2048 past them):

| Models | Dims | 16 tokens | 2048 tokens | 8192 tokens | 16384 tokens | 65536 tokens |
|---|---|---|---|---|---|---|
| DeepSeek V3 16B | K=6 | 2.12 -> 1.86 (1.89) | 2.08 -> 1.89 (1.86) | 2.18 -> 2.05 (2.00) | 2.21 -> 2.10 (2.06) | 2.44 -> 2.40 (2.46) |
| DeepSeek V3 671B | K=8 | 2.10 -> 2.06 (1.81) | 2.05 -> 2.02 (1.94) | 2.06 -> 2.02 (2.03) | 2.11 -> 2.02 (2.05) | 2.57 -> 2.53 (2.56) |
| Kimi K3 Kimi-K3 | K=16 | 2.00 -> 1.76 (1.68) | 2.06 -> 1.98 (1.98) | 2.12 -> 2.06 (2.05) | 2.23 -> 2.22 (2.14) | 3.34 -> 3.38 (3.18) |
| Qwen3.5 397B-A17B | K=10 | 2.01 -> 1.82 (1.70) | 2.14 -> 1.89 (2.14) | 2.22 -> 2.02 (2.05) | 2.28 -> 2.27 (2.14) | 2.85 -> 2.80 (3.01) |

At the RL generator's token counts (16 to 8192, 24 cases) the forward takes
0.80x the 2048-route blocks' kernel time (0.75x to 0.86x) and 0.89x
torch.compile's (the 2048-route blocks 1.11x); at 4k, 16k and 64k tokens,
0.85x (0.76x to 0.94x) and 0.88x torch.compile's (previously 1.03x). The
backward takes 0.91x at 16 to 8192 tokens and 0.96x at 4k to 64k.

The bench times CUDA-graph replays after an L2 flush, and on GB300 the
times fall on steps about 2 us apart (6.7, 8.7, 10.8 us, ...). An empty
kernel measures 4.9 us, and any kernel that writes memory 6.7 us: a
kernel that only stores zeros measures the same as these kernels'
backward. Up to 16k tokens the backward is at that floor, where native's
two operations measure 8.7 us, which caps it at 1.3x native's speed.
`torch.compile`'s backward, one kernel too, measures the same.

Host time per forward call (bench's `host_fwd_us`, no autograd): 18 to 21
us, against 43 to 47 us for native and 32 to 34 us for `torch.compile`.
With scores that require grad (the `TritonOp`'s autograd function), 31 to
33 us against native's 43 to 45 us.

### 128-route blocks at few routes

Main's 512-route blocks, these, main's again, on one GPU; torch.compile
from the same job. Forward kernel time (`bench.py --regime rl`'s
`fwd_kernel_us`: CUPTI over a CUDA-graph replay, L2 flushed), microseconds,
main -> these (torch.compile):

| Models | Dims | 16 tokens | 64 tokens |
|---|---|---|---|
| Qwen3.5 397B-A17B | K=10 | 1.63 -> 1.49 (1.49) | 1.82 -> 1.71 (2.26) |
| Kimi K3.1 Kimi-K3.1-Pro | K=16 | 1.64 -> 1.51 (1.48) | 1.82 -> 1.70 (2.38) |

At 16 tokens this ties torch.compile's one pointwise kernel (1.00x to
1.02x), where main's blocks took 1.10x. Every model at 16 and 64 tokens (8
cases): 0.88x to 0.95x main's kernel time; past 2048 routes the launch is
main's (16 cases at 256 to 8192 tokens, 0.99x to 1.01x once a one-off
1.14x re-measured 1.00x in an A/B/A/B run). The backward is unchanged.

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
- Forward: each program takes 2048 consecutive routes of the flattened
  `[T, K]` tensors, reads each route's token from the padding mask, and
  writes both outputs: id -1 and score +0 for a padding token's route, the
  input's bits otherwise.
- Backward: the same walk over the tangent, writing +0 where the token is
  padding.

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

Verified on that target against native, every bit compared, all bitwise:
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
the routers make them), microseconds at 16k tokens:

| Models | Dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| DeepSeek V3 16B (+3) | K=6 | 14.9 / 8.9 | 6.7 / 6.7 | 7.7 / 6.7 |
| DeepSeek V3 671B (+9) | K=8 | 12.8 / 8.7 | 6.7 / 6.7 | 6.7 / 6.7 |
| Qwen3.5 397B-A17B (+2) | K=10 | 14.9 / 8.7 | 8.7 / 6.7 | 8.7 / 6.7 |
| Kimi K3 Kimi-K3 (+1) | K=16 | 14.9 / 10.8 | 8.7 / 6.7 | 8.7 / 6.7 |

Over every model at 4k to 256k tokens (three runs):
- forward: 1.70x to 2.12x native's speed (geomean 1.90x), and 1.02x to
  1.03x `torch.compile`'s time (geomean; 0.98x to 1.18x per case);
- backward: 1.24x to 2.07x native's speed (geomean 1.46x to 1.47x), and
  0.99x to 1.01x `torch.compile`'s time (geomean; 0.91x to 1.09x per case).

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

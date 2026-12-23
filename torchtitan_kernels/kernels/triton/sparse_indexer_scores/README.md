# kernels/triton/sparse_indexer_scores

The `triton` backend of
[`interfaces.sparse_indexer_scores`](../../../interfaces/sparse_indexer_scores.py):
hand-written Triton kernels (`kernels.py`) for the head-weighted sum of the
ReLU'd indexer logits, run as custom ops by a `TritonOp` (`__init__.py`).

Native runs relu, the broadcast multiply (rounded to bf16), ATen's sum over
the heads and the masked fill; its backward runs the masked fill's, the
multiply's and relu's gradients and ATen's sum over the slots for the
weights. These kernels do each direction in one pass:

- Forward: one program per token and block of slots. It accumulates
  `bf16(relu(logits) * idx_w)` over the heads and writes the sum, rounded to
  bf16, or -inf in invalid slots.
- Backward: one program per few groups of heads of one token (the launch
  shape per (H, K) is in `kernels.py`), in one software-pipelined loop over
  512 slots of a group at a time, so the next step's loads are in flight
  while a step computes. It zeroes the tangent in invalid slots, writes the
  logits' gradient `bf16(g * idx_w)` (0 where `relu(logits) <= 0`) and
  accumulates `bf16(g * relu(logits))` for the weights' gradient.

Both sums add in the order of native's ATen reduction (`Reduce.cuh`), which
`kernels.py`'s docstring spells out:
- Over the heads (a strided dim): at H = 64, 4 warps split the heads, warp y
  adding heads y, y + 4, y + 8, ... into 4 accumulators in turn; each warp
  chains its accumulators, and the warps fold as `(y0 + y2) + (y1 + y3)`.
  At H = 32, one thread adds all heads into 4 accumulators and chains them.
- Over the slots (a contiguous bf16 row): one warp per row, lane l adding
  its 8-vectors l, l + 32, ... into 8 accumulators, chained, then a halving
  tree over the 32 lanes.

## Inputs

Contiguous bf16 `logits_THK` and `idx_w_TH` and a contiguous bool
`valid_TK`, any T >= 1, with (H, K) a model's: (64, 512), (64, 1024) or
(32, 2048) (`kernels.covers`). ATen's order over the heads depends on H and
on K % 4, over the slots on K. The interface runs native on other inputs,
such as the smaller K of a microbatch whose longest document is shorter than
`index_topk * compress_ratio`: native is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | each product rounded to bf16 as native's, and both sums in native's order |
| Batch invariant | yes | each token is computed alone, in an order fixed by H and K, as native's |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Native's order belongs to torch's reduction kernels and the compiler they are
built with. Other torch builds or GPUs can change it. Nothing checks the
target at run time.

Verified bitwise against native on that target (scores and both gradients,
byte for byte):
- every model's (H, K) and K in {300, 302} (native), at T in {1, 2, 17, 129,
  1000, 4096}, 3 seeds each;
- every model's (H, K) at T in {1, 2, 3, 17, 129, 256, 1000, 4096} with
  +inf, -inf, NaN and -0.0 logits, a zero weight against an infinite logit,
  +inf and NaN tangents and a token whose every ReLU is 0, NaN payloads
  included;
- (64, 512) at 65539 tokens, with the logits past 2^31 elements.

`tests/test_sparse_indexer_scores.py` checks each claim at the test cases
and every model at 4096 tokens, the non-finite inputs and the fallback to
native.

## Performance

`python benchmarks/bench.py sparse_indexer_scores` on GB300, microseconds at
16k tokens:

| Model | H, K | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| DeepSeek-V4 deepseek_v4_flash | 64, 512 | 1688.5 / 3048.0 | 351.7 / 342.7 | 176.0 / 312.1 |
| DeepSeek-V4 deepseek_v4_pro | 64, 1024 | 3348.2 / 5929.5 | 693.1 / 766.4 | 337.4 / 617.2 |
| Kimi K3.1 Kimi-K3.1-Pro | 32, 2048 | 3314.5 / 5851.7 | 487.2 / 740.5 | 330.5 / 627.8 |

Over every model at 4k to 64k tokens:
- forward: 7.66x to 10.59x native's speed (geomean 9.51x), and 1.77x
  `torch.compile`'s speed (geomean; 1.30x to 2.20x);
- backward: 9.01x to 10.29x native's speed (geomean 9.51x), and 1.16x
  `torch.compile`'s speed (geomean; 1.08x to 1.27x, slowest at
  deepseek_v4_flash).

The RL generator's forward (`--regime rl`: inference mode, few tokens),
kernel time (bench's `fwd_kernel_us`, CUPTI), microseconds, Kimi K3.1:

| tokens | native | torch.compile | triton |
|---|---|---|---|
| 16 | 17.0 | 3.3 | 2.7 |
| 32 | 19.4 | 3.7 | 3.5 |
| 64 | 24.6 | 4.5 | 4.5 |
| 128 | 34.7 | 13.4 | 6.6 |
| 256 | 54.2 | 11.4 | 9.1 |
| 1k | 232.0 | 34.8 | 29.7 |

At H = 32 the forward takes 64 slots per program up to 32 tokens and 128
up to 128 tokens (256 above), for more programs in flight. Every forward
loads the mask before the heads' loop (after it, its load waits for the
loop), and at H = 32 a token's blocks run in consecutive programs. Against
256 slots at every token count with neither: 0.55x / 0.69x / 0.79x / 0.95x
the kernel time at 16 / 32 / 64 / 128 Kimi K3.1 tokens, 0.92x to 0.99x on
DeepSeek-V4 at RL token counts, and 0.93x to 1.00x the time at 4k to 64k
tokens (geomean 0.96x; Kimi K3.1 0.93x to 0.96x). At H = 64 consecutive
blocks are slower (deepseek_v4_flash at 64k: 709 us against 642 with the
2D grid), so H = 64 keeps the 2D grid.

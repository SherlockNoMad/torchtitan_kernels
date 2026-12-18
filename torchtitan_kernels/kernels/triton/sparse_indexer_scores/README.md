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
- Backward: one program per token and 8 heads, 256 slots at a time. It
  zeroes the tangent in invalid slots, writes the logits' gradient
  `bf16(g * idx_w)` (0 where `relu(logits) <= 0`) and accumulates
  `bf16(g * relu(logits))` for the weights' gradient.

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
| DeepSeek-V4 deepseek_v4_flash | 64, 512 | 1687.6 / 3047.2 | 337.0 / 341.1 | 179.3 / 433.2 |
| DeepSeek-V4 deepseek_v4_pro | 64, 1024 | 3344.7 / 5924.4 | 670.9 / 767.1 | 345.2 / 801.1 |
| Kimi K3.1 Kimi-K3.1-Pro | 32, 2048 | 3311.7 / 5848.5 | 438.4 / 738.5 | 353.4 / 797.3 |

Over every model at 4k to 256k tokens:
- forward: 7.80x to 10.25x native's speed (geomean 9.43x), and 1.66x
  `torch.compile`'s speed (geomean; 1.11x to 2.09x);
- backward: 6.84x to 7.53x native's speed (geomean 7.28x), and 0.88x
  `torch.compile`'s speed (geomean; 0.75x to 0.96x, slowest at
  deepseek_v4_flash).

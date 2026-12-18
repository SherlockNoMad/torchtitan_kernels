# kernels/triton/qsa_selected_block_scores

The `triton` backend of
[`interfaces.qsa_selected_block_scores`](../../../interfaces/qsa_selected_block_scores.py):
native's einsum, then hand-written Triton kernels (`kernels.py`) for
everything after it, run as custom ops by a `TritonOp` (`__init__.py`).

Native runs one dense fp32 GEMM for the `[Q, H, G]` scores (cuBLAS), then
writes the ReLU of all of them, sums the heads, scales, gathers the selected
blocks and masks the unused slots: nine kernels, two of them over all of
`[Q, H, G]`. Its backward runs their gradients (mask, a scatter-add into
zeros, the scale, the ReLU's backward over `[Q, H, G]`) and then the
einsum's backward, two more GEMMs.

The GEMMs' accumulation order belongs to cuBLAS, so the backend calls
native's einsum itself: the same call, the same kernel, the same bits, and
autograd runs native's einsum backward. The kernels replace the rest:

- Forward: one pass over the selected slots. Each reads its block's H
  scores, adds their ReLUs in the order of ATen's sum over the heads, scales,
  and writes -inf in unused slots. It also writes `keep_QHB`, one byte per
  (head, slot): whether the score passes the ReLU's backward.
- Backward: one program per query writes +0 over its row of the `[Q, H, G]`
  gradient, then, after a barrier, `keep ? (0 + g) * scale : 0` at its used
  slots' blocks. It reads the tangent, blocks and `keep_QHB`, never the
  scores. Autograd then feeds that gradient to native's einsum backward.

The orders, which `kernels.py`'s docstring spells out:

- The head sum, as ATen's sum over dim 1 of a contiguous `[Q, H, G]` runs it
  for H < 64: one thread per output, 4 accumulators from +0, accumulator i
  adding heads i, i + 4, ... in order, then `((a0 + a1) + a2) + a3`. Every
  model has H = 4: `(((0 + r0) + r1) + r2) + r3`.
- The gradient at a block is native's scatter-add, `+0 + g` (unused slots
  add exact zeros into block 0), times the scale, zeroed where
  `score <= 0` as native's ReLU backward does (NaN scores pass).

## Inputs

Contiguous fp32 `query_QHK` and `key_GK` and int64 `blocks_QB`, with Q, B
>= 1, G >= 2 and H <= 63 (from 64 heads ATen splits the sum across warps, and
with G = 1 it sums contiguous rows, both in other orders), and a scale in
(0, fp32 max], so that `+0 * scale` is +0 (`kernels.covers`). Every model's
input fits: H = 4, K = 128, B <= 512, scale `1 / sqrt(128)`. The blocks must
be distinct per query, as the interface requires: native's scatter-add of a
repeated block would add in an order atomics pick. The interface runs native
on other inputs.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | the einsum and its backward are native's; fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's GEMMs, ATen's head-sum order, the scatter-add's and ReLU backward's values |
| Batch invariant | no | native's fp32 GEMMs pick their kernel by the query count |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Native's order belongs to torch's reduction kernel and the compiler it is
built with, and the GEMMs to cuBLAS. Other torch builds or GPUs can change
it. Nothing checks the target at run time.

Verified bitwise against native on that target (output and both gradients,
byte for byte):

- the models' dims (H = 4, K = 128, B = 512) at Q in {1, 2, 15, 16, 17,
  129, 1023, 1024, 4096} with G in {1024, 1280}, 6 seeds each; Q = 65536,
  2 seeds each; Q = 262144 at G = 1280;
- H in {1, 2, 3, 5, 6, 7, 8, 9, 16, 31, 32, 33, 63}, K in {1, 3, 64, 129,
  256}, (G, B) from (2, 1) to (4096, 1024) with odd G, and scales 1, 1e30
  and a denormal;
- fp32 inputs with inf, NaN, +-0 and tiny scores, zero, NaN and huge key
  rows, tangents with +-inf, NaN, +-0, 1e38 and denormals, queries with no
  used slot and with every slot used, stride-0 and transposed tangents;
- deterministic mode (where native's scatter-add takes another path).

`tests/test_qsa_selected_block_scores.py` checks each claim at the test
cases and every model's case at 4096 tokens, the non-finite inputs and the
fallback to native.

## Performance

`python benchmarks/bench.py qsa_selected_block_scores` on GB300,
microseconds. The model calls the op once per chunk of 1024 queries, so
every token count runs Q = 1024 per call (the test's `model_case`), with
G = 1024 candidate blocks at 4k tokens and 1280 (the window at 4K context)
from 16k:

| Tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|
| 4096 | 60.5 / 93.3 | 38.0 / 74.8 | 38.0 / 68.7 |
| 16384 | 68.7 / 107.4 | 44.1 / 85.7 | 44.2 / 80.3 |
| 65536 | 68.7 / 106.0 | 44.1 / 87.2 | 44.3 / 79.3 |
| 262144 | 67.2 / 107.5 | 44.5 / 87.7 | 44.1 / 79.2 |

(Both models, H = 4, K = 128, B = 512.)
- forward: 1.52x to 1.59x native's speed (geomean 1.55x), at
  `torch.compile`'s time (1.00x);
- backward: 1.34x to 1.36x native's speed (geomean 1.35x), 0.92x
  `torch.compile`'s time (geomean).

The GEMMs bound both. Native's einsum alone takes 39 us of the forward's
68 and its backward 71 us of the backward's 106 (Q = 1024, G = 1280), so
even free kernels would reach only about 1.7x forward and 1.5x backward.
The kernels add about 5 us forward and 9 us backward. Most of that is the
backward's write of the 21 MB `[Q, H, G]` gradient, which native's einsum
backward then reads.

At a short last chunk the GEMMs shrink and native's nine small kernels
dominate: forward 2.3x and backward 1.6x at Q = 2, forward 2.0x and
backward 1.5x at Q = 129 (G = 1280).

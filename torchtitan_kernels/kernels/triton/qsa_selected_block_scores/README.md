# kernels/triton/qsa_selected_block_scores

The `triton` backend of
[`interfaces.qsa_selected_block_scores`](../../../interfaces/qsa_selected_block_scores.py):
hand-written Triton and Gluon kernels (`kernels.py`), run as custom ops by
two `TritonOp`s (`__init__.py`).

Native runs one dense fp32 GEMM for the `[Q, H, G]` scores (cuBLAS), then
writes the ReLU of all of them, sums the heads, scales, gathers the selected
blocks and masks the unused slots: nine kernels, two of them over all of
`[Q, H, G]`. Its backward runs their gradients (mask, a scatter-add into
zeros, the scale, the ReLU's backward over `[Q, H, G]`) and then the
einsum's backward, two more GEMMs.

The backend has two paths:

- **Fused forward** (the models' inputs, `kernels.covers_fused`): one Gluon
  kernel computes only the B selected blocks' scores, from the query and the
  selected key rows, in the order native's SGEMM computes every score (below),
  then the ReLU, head sum, scale, mask and `keep_QHB`. It never writes the
  `[Q, H, G]` scores. At G = 1280 and B = 512 that is 2.5x fewer FMAs than the
  GEMM. Its backward is the backward kernel below, then native's einsum
  backward as native's autograd runs it: the same two `mm` calls, so the same
  cuBLAS kernels, bits and gradient strides (the key's is `[K, G]`
  transposed).
- **Einsum path** (other inputs `kernels.covers` takes): the backend calls
  native's einsum itself, the same call, kernel and bits, and autograd runs
  native's einsum backward. The kernels replace the rest.

The kernels:

- Fused forward: one program per 64 slots of a query, one warp, each thread
  holding 2 slots (32 apart) x 4 heads accumulators. The slots' key rows are
  gathered 32 columns at a time by `cp.async` into a double-buffered shared
  tile (16-byte chunks XOR-swizzled by row, so a thread's load of its row
  segment hits distinct banks), chunk c + 1 loading while chunk c computes;
  the query's row is staged once as `[K, H]`, so each step reads its 4 heads
  as one broadcast. A query's unused slots (-1) trail its used ones, so a
  program whose first slot is unused writes -inf and computes nothing.
- Forward after the einsum: one pass over the selected slots. Each reads its
  block's H scores, adds their ReLUs in the order of ATen's sum over the
  heads, scales, and writes -inf in unused slots. It also writes `keep_QHB`,
  one byte per (head, slot): whether the score passes the ReLU's backward.
- Backward: one program per query writes +0 over its row of the `[Q, H, G]`
  gradient, then, after a barrier, `keep ? (0 + g) * scale : 0` at its used
  slots' blocks. It reads the tangent, blocks and `keep_QHB`, never the
  scores. The einsum's backward (native's `mm` calls) takes it from there.

The orders, which `kernels.py`'s docstring spells out:

- Each score, as native's cuBLAS SGEMM computes it for `Q * H >= 17`: a
  sequential FMA chain over k from +0, `s = fma(query[q, h, k], key[g, k],
  s)` for k = 0, 1, ..., K - 1. From `Q * H <= 16` cuBLAS runs another kernel
  with another order, so those inputs take the einsum path.
- The head sum, as ATen's sum over dim 1 of a contiguous `[Q, H, G]` runs it
  for H < 64: one thread per output, 4 accumulators from +0, accumulator i
  adding heads i, i + 4, ... in order, then `((a0 + a1) + a2) + a3`. Every
  model has H = 4: `(((0 + r0) + r1) + r2) + r3`.
- The gradient at a block is native's scatter-add, `+0 + g` (unused slots
  add exact zeros into block 0), times the scale, zeroed where
  `score <= 0` as native's ReLU backward does (NaN scores pass). Outside
  deterministic mode native's scatter-add uses fp32 atomics, which flush a
  subnormal g to zero (`red.add.f32`), so the kernel adds +0 for it there;
  in deterministic mode native adds without atomics and keeps it.

## Inputs

Contiguous fp32 `query_QHK` and `key_GK` and int64 `blocks_QB`, with Q, B
>= 1, G >= 2 and H <= 63 (from 64 heads ATen splits the sum across warps, and
with G = 1 it sums contiguous rows, both in other orders), and a scale in
(0, fp32 max], so that `+0 * scale` is +0 (`kernels.covers`). The fused
forward takes those with H = 4, K in {32, 64, 128, 256} (powers of two, at
least one key tile, and the head dims where native's SGEMM was verified a
sequential FMA chain) and `Q * H >= 17` (`kernels.covers_fused`). Every
model's input fits: H = 4, K = 128, B <= 512, scale `1 / sqrt(128)`, and
Q = 1024 per chunk. The blocks must be distinct per query and ascending,
followed by -1, as the interface requires: native's scatter-add of a
repeated block would add in an order atomics pick. The interface runs native
on other inputs.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | native's GEMMs and their order; fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's SGEMM order (or native's GEMM itself), ATen's head-sum order, the scatter-add's and ReLU backward's values, native's backward GEMMs |
| Batch invariant | no | native's fp32 GEMMs pick their kernel by the query count |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Native's order belongs to torch's reduction kernel and the compiler it is
built with, and the GEMMs to cuBLAS (and its choice of kernel by shape).
Other torch builds or GPUs can change it. Nothing checks the target at run
time.

Verified bitwise against native on that target (output and both gradients,
byte for byte, and the gradients' strides):

- the fused forward at 449 shapes, in default and deterministic mode
  (`CUBLAS_WORKSPACE_CONFIG=:4096:8`): the models' dims at Q from 5 to 4096
  and G from 2 to 4096 (B = min(512, G)), every slot used and the test's
  random unused slots, fp32 and bf16-valued inputs; K in {32, 64, 256} with
  B from 1 to 1024 and inputs spread over 2^-20 to 2^20; Q = 8192 and 65536
  at G = 1280, and G = 8192 and 16384 at Q = 1024; the einsum path at the
  same sweep's other 73 shapes (Q * H <= 16, other K);
- the models' dims (H = 4, K = 128, B = 512) at Q in {1, 2, 15, 16, 17,
  129, 1023, 1024, 4096} with G in {1024, 1280}, 6 seeds each; Q = 65536,
  2 seeds each; Q = 262144 at G = 1280;
- H in {1, 2, 3, 5, 6, 7, 8, 9, 16, 31, 32, 33, 63}, K in {1, 3, 64, 129,
  256}, (G, B) from (2, 1) to (4096, 1024) with odd G, and scales 1, 1e30
  and a denormal;
- fp32 inputs with inf, NaN, +-0 and tiny scores, zero, NaN and huge key
  rows, tangents with +-inf, NaN, +-0, 1e38 and subnormals (default and
  deterministic mode), subnormal scores and products, queries with no used
  slot and with every slot used, stride-0 and transposed tangents;
- deterministic mode (where native's scatter-add takes another path).

`tests/test_qsa_selected_block_scores.py` checks each claim at the test
cases and every model's case at 4096 tokens, the non-finite inputs, which
path runs (fused from `Q * H = 20`, the einsum path at 16 and at 2 heads,
native for 64 heads or a strided key), and the gradients' strides.

## Performance

`python benchmarks/bench.py qsa_selected_block_scores` on GB300,
microseconds. The model calls the op once per chunk of 1024 queries, so
every token count runs Q = 1024 per call (the test's `model_case`), with
G = 1024 candidate blocks at 4k tokens and 1280 (the window at 4K context)
from 16k, and the test's blocks (a random number of used slots per query):

| Tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|
| 4096 | 59.8 / 92.7 | 37.4 / 74.3 | 23.0 / 70.2 |
| 16384 | 66.8 / 105.7 | 43.5 / 86.5 | 23.1 / 80.4 |
| 65536 | 66.1 / 107.0 | 43.5 / 84.6 | 23.4 / 80.4 |
| 262144 | 67.0 / 107.0 | 43.5 / 85.8 | 23.2 / 80.4 |

(Both models, H = 4, K = 128, B = 512.)
- forward: 2.6x to 2.9x native's speed (geomean 2.8x), 0.53x to 0.62x
  `torch.compile`'s time (geomean 0.55x);
- backward: 1.31x to 1.33x native's speed (geomean 1.32x), 0.94x
  `torch.compile`'s time (geomean).

The fused forward's work depends on B, not G, and on how many slots are
used: with every slot used (a query with at least 2048 tokens of its own
document before it), it takes 23.5 us at both G = 1024 and 1280, against
31.3 and 38.3 us for the einsum path. The model selects document-local
blocks, so with packed documents many slots are unused: in qwen4_35b_a3b it
takes 16.6 us per call, against 37.7 us. It
runs Q * B * H * K FMAs (268M per chunk), bound by shared memory: each key
row passes through it twice (the `cp.async` store, then each thread's load of
its rows), and each step's query values once more.

The backward is native's einsum backward, which takes 66 of its 80 us
(Q = 1024, G = 1280); the kernel adds 8 us, the write of the 21 MB
`[Q, H, G]` gradient those GEMMs read.

The forward at an RL generator's sizes (`--regime rl`, inference mode),
microseconds:

| tokens | native | torch.compile | triton |
|---|---|---|---|
| 16 | 27.1 | 12.8 | 8.7 |
| 64 | 29.2 | 12.8 | 8.7 |
| 256 | 29.2 | 14.9 | 8.7 |
| 1k | 35.8 | 19.0 | 16.9 |
| 2k | 42.0 | 25.1 | 23.1 |
| 8k | 67.0 | 43.6 | 23.1 |

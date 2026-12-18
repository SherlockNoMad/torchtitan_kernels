# kernels/triton/mse_loss

The `triton` backend of
[`interfaces.mse_loss`](../../../interfaces/mse_loss.py): hand-written Triton
kernels (`kernels.py`) for Flux's summed squared error,
`sum((pred.float() - labels.float()) ** 2)`, run as custom ops by a
`TritonOp` (`__init__.py`).

Native upcasts both inputs to fp32, writes the fp32 squared errors and sums
all N of them to one value with ATen's full reduction (`Reduce.cuh`). Its
backward is `mse_loss_backward`, `(2 * (a - b)) * grad`, cast to bf16. These
kernels:

- Forward: one program per CTA of ATen's reduction computes the squared
  errors from the bf16 inputs as it sums them, in that CTA's order; with
  several CTAs, a second kernel adds their sums as ATen's last CTA does.
- Backward: one pointwise pass, `bf16(((a - b) * 2) * grad)`.

Both passes read the inputs with `evict_first` (each value is read once).

ATen's order for a contiguous fp32 vector of N >= 2048 values (`kernels.py`'s
docstring spells it out): 512-thread CTAs, each thread adding the 16-byte
vectors `z * 512 + x + k * 512 * ctas` into 4 accumulators, then
`((a0 + a1) + a2) + a3` and a halving tree over the CTA's 512 threads. Once
a thread would hold 256 values or more, ATen splits the vector over
`full_sum_ctas(N)` CTAs (from N and the SM count: up to 4 CTAs per SM, and
more once a thread would still hold over 256 values, up to 4096 at N =
2^29), and its last CTA adds the CTAs' sums: thread x adds CTAs x, x + 512,
x + 1024, ... in order, then the same tree. The order reuses `row_sum_order.lane_chain` and
`column_sum_order.warp_tree`; the CTA count stays in this op until a second
op needs ATen's full reduction. No fma contraction; the launch shapes don't
change the bits.

## Inputs

Contiguous bf16 `pred_BLC` and `labels_BLC` of one shape whose N elements are
a multiple of 4 from 2048 to 2^29. `kernels.covers` checks these; the
interface runs native on other inputs: native is bitwise with itself. Below
2048 values ATen's CTA has fewer threads, another order.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding, and the order of ATen's full reduction for the loss |
| Batch invariant | no | the loss sums every element, as native's does |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The loss takes the order of ATen's reduction and the SM count.
Other torch builds or GPUs can change it. Nothing checks the target at run
time.

Verified bitwise against native on that target (the loss and the gradient):
`[B, L, 64]` with (B, L) in {(1, 32), (3, 129), (7, 291), (8, 256),
(16, 256), (32, 256), (64, 256), (256, 256), (300, 256), (1024, 256)}, plus
`[5, 1000, 68]` and `[2, 3, 1364]`: 1 to 608 CTAs, with normal, wide-range
(scaled by 2^-20 to 2^19) and mostly-zero squared errors, 1 seed each; and
`[1, L, 64]` with L in {2^21, 2^21 + 32, 3 x 2^20, 2^23}: 1024, 1025, 1536 and
4096 CTAs (N = 2^29, the kernels' limit), normal and wide-range.

`tests/test_mse_loss.py` checks each claim at the test cases and every model
at 4096 tokens.

## Performance

`python benchmarks/bench.py mse_loss` on GB300, microseconds, median of 7
runs (Flux flux-dev and flux-schnell share C = 64):

| tokens | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| 4096 | 21.5 / 11.7 | 10.2 / 6.7 | 9.0 / 6.5 | 8.7 / 6.4 |
| 16384 | 22.8 / 15.1 | 10.9 / 8.3 | 9.2 / 6.7 | 8.8 / 6.6 |
| 65536 | 28.9 / 26.3 | 12.9 / 10.8 | 11.2 / 8.7 | 11.1 / 8.6 |
| 262144 | 82.2 / 75.9 | 22.1 / 22.1 | 25.8 / 18.7 | 18.5 / 18.7 |

At 4k to 256k tokens:
- forward: 2.5x to 4.4x native's speed (geomean 2.93x), and 0.84x
  `torch.compile`'s time (geomean, up to 0.87x);
- backward: 1.8x to 4.1x native's speed (geomean 2.68x), and 0.85x
  `torch.compile`'s time (geomean, up to 0.95x).

With `--backends torch.compile triton`, triton's times are higher: the
forward at 64k tokens takes 1.03x `torch.compile`'s time and the backward
at 4k 1.03x (means of 8 runs). Under this bench's L2 flush, triton's times
depend on which backends run with it. Per kernel (torch profiler, L2 flushed
before each call), the forward at 64k takes 8.0 us to compile's 7.9 (the
512-thread tree that ATen's order needs costs 0.3 to 0.4 us), and the
backward at 4k 2.4 us, as compile's.

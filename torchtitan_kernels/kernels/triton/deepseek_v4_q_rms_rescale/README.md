# kernels/triton/deepseek_v4_q_rms_rescale

The `triton` backend of
[`interfaces.deepseek_v4_q_rms_rescale`](../../../interfaces/deepseek_v4_q_rms_rescale.py):
hand-written Triton kernels (`kernels.py`) for
`q * rsqrt(mean(q * q, -1) + eps)` on bf16 `q`, run as custom ops by a
`TritonOp` (`__init__.py`).

Native runs five ATen kernels forward, each rounding to bf16: `pow(q, 2)`,
the mean over D (fp32 accumulators, the sum times ATen's mean factor, rounded
once), `+ eps`, `rsqrt` and the product. Autograd's backward, with `r` the
saved rsqrt and `g` the output gradient, rounds each op to bf16 too:

- `g * q`, then its sum over D (`sum_to_size`, ATen's reduction), `r`'s
  gradient `gr`;
- `rsqrt`'s backward, `(-0.5 * gr) * pow(r, 3)`, with `pow(r, 3)` rounding
  after each multiply, `bf16(bf16(r * r) * r)`;
- `mean`'s backward, `/ D` (a multiply by the fp32 reciprocal);
- `pow`'s backward, `that * (2 * q)`;
- `g * r`, and the sum of the two contributions to `q`'s gradient.

These kernels run one pass each way over blocks of rows (a row is one head's
D values), with the rows held in registers between the sum and the writes:

- Forward: sums `bf16(q * q)` over each row, then writes `q * r` and the bf16
  `r`, which the backward reads instead of recomputing.
- Backward: sums `bf16(g * q)` over each row, then writes `q`'s gradient.

The sum over D follows ATen's reduction over the last dim of a contiguous
bf16 `[T * H, D]`: `row_sum_order`'s 16-bit `config` gives each row's threads
(32 lanes of 8-element vectors for D = 512 from 16 rows up; fewer rows widen
the row), and `lane_chain` and `lane_tree` add in that order. `rsqrt` is the
same instruction as ATen's: Triton's matches `torch.rsqrt` on every bf16 input
with denormals kept. Every launch turns off fp fusion and denormal flushing.

A gradient that isn't contiguous runs native's backward ops instead: native's
product `g * q` takes its layout from `g`, which can change the sum's order.

## Inputs

`covers` takes a contiguous bf16 `[T, H, D]` with T, H >= 1 and D a multiple
of 8 from 128 to 2048 (ATen's vectorized sum, and the rows a program holds).
Other inputs raise `ValueError`.

## Numerics

| Backend | Deterministic | Bitwise | Batch invariant |
|---|---|---|---|
| `triton` | yes | yes | yes |

Bitwise with native on the validated target: GB300 (sm_103), torch
2.17.0.dev20261215+cu132, Triton 3.9.0. Checked at every model's dims from 2
to 16k tokens, at one row (another reduction layout), with a non-contiguous
gradient, and past 2^31 elements (32,769 tokens of deepseek_v4_pro, 65,537 of
deepseek_v4_flash), forward and backward. Batch invariant as native is: ATen's
row layout changes with the row count only below 16 rows, and T x H is at
least 64 at the models' heads.

## Performance

`benchmarks/bench.py deepseek_v4_q_rms_rescale` on GB300, 4k to 256k tokens,
both flavors (8 cases): the time ratio of the `triton` kernels to the other
backend.

| | fwd geomean | fwd worst | bwd geomean | bwd worst |
|---|---:|---:|---:|---:|
| vs `torch.compile` | 0.999 | 1.000 | 0.990 | 1.000 |
| vs native | 0.175 | 0.187 | 0.103 | 0.117 |

Both directions run at 81-92% of DRAM bandwidth (the bench's elementwise
reference reaches 88%), as `torch.compile`'s fused kernels do: neither can
read and write the rows faster.

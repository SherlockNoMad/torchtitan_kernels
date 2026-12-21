# kernels/triton/deepseek_v4_hc_pre_mixes

The `triton` backend of
[`interfaces.deepseek_v4_hc_pre_mixes`](../../../interfaces/deepseek_v4_hc_pre_mixes.py):
DeepSeek-V4's HC mixing logits,
`F.linear(x, hc_fn) * rsqrt(mean(x * x, -1) + eps)` with fp32 `x` `[T, F]` and
`hc_fn` `[C, F]`. The GEMM stays native's own call; hand-written Triton kernels
(`kernels.py`), run as custom ops by a `TritonOp` (`__init__.py`), compute the
rest: the RMS factor `r`, the product, and their backward.

Native runs one ATen kernel per op forward: `fl(x * x)`, the mean over F (ATen's
row sum of that contiguous `[T, F]` times its mean factor), `+ eps`, `rsqrt`
(`r`), the GEMM `L` and the product `fl(L * r)`. Autograd's backward, with `g`
the output gradient:

- the product's: `fl(g * r)` into the GEMM's backward (two GEMMs, `x`'s first
  gradient term and `hc_fn`'s gradient), and `r`'s gradient `gr`, the sum over
  C of `fl(g * L)`;
- rsqrt's `fl(fl(-0.5 * gr) * fl(fl(r * r) * r))`, then the mean's
  `c = fl(. * fl(1 / F))` (ATen divides by a scalar with its reciprocal),
  broadcast over the row; `+ eps` passes the gradient on;
- the square's, `x`'s second gradient term `fl(c * fl(2 * x))`, which autograd
  adds after the GEMM's (and after any gradient from `x`'s other uses that
  arrived first: `HcPre` also reads `x` in `deepseek_v4_hc_pre_reduce`).

The backend runs native's GEMM (`F.linear`, same arguments), so cuBLAS computes
the same bits whatever precision it runs in, and autograd runs its backward as
native's. Around it, one kernel per direction, each one pass over `x`:

- Forward, after the GEMM: each row's `fl(x * x)` added in the order of ATen's
  row sum, `r = rsqrt(sum * factor + eps)`, then the row's product `fl(L * r)`.
  It replaces native's square (a `[T, F]` write and read), mean, `+ eps`,
  `rsqrt` and product. Its loads stream past L2 (`evict_first`, as Inductor's
  reduction loads), which measures faster right after the GEMM.
- Backward: native's `fl(g * r)` and `gr` (ops on `[T, C]`, C = 24, whose sum
  over C keeps ATen's order), then `x`'s square term from `gr` and `r`,
  elementwise. It replaces native's `[T, F]` kernels for the mean's and the
  square's backward.

`x`'s two gradient terms reach autograd in native's order: the GEMM's from the
GEMM's node, then the square's from this op through a view of `x` taken before
the GEMM (autograd runs the later-created GEMM node first, as it runs native's
GEMM before its square). So autograd adds them to `x`'s other gradients exactly
as it adds native's; that add stays autograd's.

The row sums follow `kernels/triton/row_sum_order.py`: up to F = 16384 its
`config`; past it (the module stops there), ATen keeps the layout it has at
16384, a block of 16 warps of 32 lanes splitting each row (512 lanes), which
these kernels take up to F = 32768 (`kernels.row_layout`; checked bitwise
against `torch.mean`, below). Lane l adds the 16-byte
vectors l, l + 512, ... into 4 accumulators from +0, then
`((a0 + a1) + a2) + a3`, a halving tree over each warp's 32 lanes and one over
the 16 warps. Every op rounds as native's does: no fma contraction, libdevice's
`rsqrt` compiled without flushing denormals, the mean as a multiply by ATen's
fp32 mean factor (`fp32(T) / fp32(T * F)`). The launch shapes never change the
bits.

## Inputs

A contiguous fp32 CUDA `x` `[T, F]` whose rows start 16-byte aligned (ATen's
vectorized row sum reads them so), T >= 16 (fewer rows change ATen's layout;
`row_sum_order` doesn't model them), F a multiple of 4 from 128 to 32768, and an
fp32 `hc_fn` `[C, F]` on the same device (any C, any layout: only the GEMM reads
it). `kernels.covers` checks these, and other inputs raise `ValueError`.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics; native's GEMMs |
| Bitwise with native | on the target below | native's GEMM calls, native's rounding op by op, ATen's row-sum order, native's gradient terms |
| Batch invariant | no | as native: cuBLAS picks its GEMM kernels by the token count |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
The sum's order belongs to ATen's reduction; other torch builds or GPUs can
change it. Nothing checks the target at run time.

Verified bitwise (byte for byte) against native on that target:
- the kernels alone (`r`, the product and the square term, against eager's
  ops): F in {128, 132, 1000, 2048, 4096, 7168, 8192, 16384, 16388, 20000,
  24576, 28672, 32768} at T in {16, 17, 31, 32, 33, 64, 100, 129, 256, 511,
  512, 513, 1000, 4096}, values scaled by 1, 1e-20, 1e15 and 1e20, with a zero
  row (728 cases);
- through the interface (output and both gradients), both flavors at T in
  {16, 17, 129, 256, 1000, 4096, 16384, 20000}, two seeds each, and at
  T = 40000, where `x` passes 2^31 bytes and ATen reduces it in parts.

`tests/test_deepseek_v4_hc_pre_mixes.py` checks each claim at the test cases
(T = 16, 129, 256 and 4096, both flavors), the gradients when both inputs also
have uses outside the op (a backend that hands autograd `x`'s terms in another
order differs there in 15% of `x`'s gradient while bitwise per call), TF32 on,
and torchtitan's function and `HcPre` module under `override_kernels`.

## Performance

`python benchmarks/bench.py deepseek_v4_hc_pre_mixes` on an otherwise idle
GB300, microseconds:

| model | tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---:|---:|---:|---:|
| deepseek_v4_flash | 4096 | 412 / 668 | 298 / 422 | 298 / 421 |
| deepseek_v4_pro | 4096 | 685 / 1098 | 513 / 681 | 512 / 679 |
| deepseek_v4_flash | 16384 | 992 / 2894 | 643 / 1974 | 640 / 1579 |
| deepseek_v4_pro | 16384 | 1691 / 4309 | 1110 / 2709 | 1107 / 2664 |
| deepseek_v4_flash | 65536 | 3509 / 11464 | 2166 / 7869 | 2163 / 6215 |
| deepseek_v4_pro | 65536 | 6119 / 19713 | 3803 / 13411 | 3796 / 10578 |
| deepseek_v4_flash | 262144 | 13258 / 45952 | 7889 / 31588 | 7894 / 24948 |
| deepseek_v4_pro | 262144 | 23085 / 78806 | 13911 / 53598 | 13899 / 42263 |

The time ratio of the `triton` backend to the other backends, over the 8
cases:

| | fwd geomean | fwd worst | bwd geomean | bwd worst |
|---|---:|---:|---:|---:|
| vs `torch.compile` | 0.998 | 1.001 | 0.862 | 0.998 |
| vs native | 0.649 | 0.747 | 0.570 | 0.629 |

The cuBLAS GEMMs, the same in every column, take most of the time (in a
`torch.profiler` trace, the forward GEMM is about 260 of the 298 us at flash
4k). The forward kernel reads `x` once, after the GEMM, as `torch.compile`'s
reduction does; the two cases where it is slower than `torch.compile` (flash
4k, 298.5 vs 298.2 us; flash 256k, 7894 vs 7889 us) are within 0.11%.

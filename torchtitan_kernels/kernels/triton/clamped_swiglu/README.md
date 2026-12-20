# kernels/triton/clamped_swiglu

The `triton` backend of
[`interfaces.clamped_swiglu`](../../../interfaces/clamped_swiglu.py):
hand-written Triton kernels (`kernels.py`) for gpt-oss's clamped SwiGLU of
`w13`'s output `gate_up_T2F` `[T, 2, F]`, forward and backward, bitwise with
native.

Native runs seven bf16 ops (two clamps, the scaled sigmoid's mul and
sigmoid, two muls, `addcmul`), each reading and writing `[T, F]`, and its
autograd backward about as many again. These kernels make one pass each:

- Forward: each program takes a block of consecutive elements of the
  flattened `[T, F]` output, loads their gate and up values from
  `gate_up_T2F`, and recomputes native's intermediates with the same bf16
  roundings: `g = gate.clamp(max=limit)`, `t = alpha * g` (fp32 product with
  `float(alpha)`), `sig = 1 / (1 + exp(-t))` (libdevice's `expf` and
  correctly rounded reciprocal), `s = g * sig`,
  `u = up.clamp(-limit, limit)`, then `fma(s, u, s)` (`addcmul`).
- Backward: from `gate_up_T2F` and the output gradient alone (the forward
  saves no intermediate), it recomputes them and writes both halves of the
  `[T, 2, F]` gradient, each rounded where eager autograd rounds: `s`'s
  gradient is `d + bf16(d * u)` (`addcmul`'s `self` and `tensor1` are both
  `s`), the sigmoid's backward is `ds * (sig * (1 - sig))` in fp32, and the
  clamps pass a gradient only strictly inside their bf16-rounded bounds.

F, `alpha` and `limit` are compile-time constants (one compile per model
config). The forward finds a block's first row with one int64 division and
does the rest of its index math in int32 (division by the constant F); the
backward divides each element's int64 index by F, which measured 1% faster
for its larger body. No fma contraction (`enable_fp_fusion=False`), no flush
to zero.

A `TritonOp` (`__init__.py`) runs them as custom ops and saves only
`gate_up_T2F` for the backward (`saved_primals`, `saved_results`).

## Inputs

A contiguous bf16 CUDA `gate_up_T2F` `[T, 2, F]` with T >= 1 and F >= 1, and
any float `alpha` and `limit`. `kernels.covers` checks the tensor; the
interface raises `ValueError` for other inputs. `offsets` is never read, as in
native and torchtitan's region: every row is computed.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | elementwise, fixed launch shapes |
| Bitwise with native | yes, output and gradient | each intermediate rounded to bf16 where eager rounds it, the same libdevice `expf` and reciprocal, fma only where `addcmul` uses one |
| Batch invariant | yes | elementwise: each token is computed alone |

Validated on torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103), Triton
3.9.0; `tests/test_clamped_swiglu.py` checks each property, and other
`alpha`, `limit`, T and F bitwise against native.

## Performance

`python benchmarks/bench.py clamped_swiglu` on GB300, microseconds, mean of
two runs (gpt-oss 20b and 120b share F = 2880):

| tokens | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| 4096 | 96.0 / 237.9 | 19.7 / 45.0 | 21.4 / 28.6 | 21.4 / 28.3 |
| 16384 | 361.7 / 968.8 | 54.1 / 154.8 | 62.8 / 86.7 | 58.2 / 85.8 |
| 65536 | 1380.9 / 3724.6 | 187.0 / 580.4 | 223.9 / 316.1 | 204.7 / 315.0 |
| 262144 | 5472.9 / 14779.8 | 718.6 / 2290.1 | 869.9 / 1234.6 | 788.1 / 1230.5 |

- forward: 4.5x to 6.9x native's speed, 1.08x to 1.10x `torch.compile`'s
  time, and 0.91x to 1.00x `inductor_triton`'s;
- backward: 8.4x to 12.0x native's speed, 0.54x to 0.63x `torch.compile`'s
  time, and 0.99x to 1.00x `inductor_triton`'s.

`torch.compile` with `strict_pointwise` rounds `alpha` to bf16 (1.703125),
so it isn't bitwise with native, and that alone makes its forward faster:
compiled with generate's fp32-scalar decompositions instead (bitwise with
native), its forward takes 21.0 / 57.0 / 199.2 / 768.5 us and this backend
1.00x to 1.03x that time (one run). Its backward is slower than these kernels
either way.

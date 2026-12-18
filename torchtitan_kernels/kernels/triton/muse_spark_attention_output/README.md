# kernels/triton/muse_spark_attention_output

The `triton` backend of
[`interfaces.muse_spark_attention_output`](../../../interfaces/muse_spark_attention_output.py):
hand-written Triton kernels (`kernels.py`) for
`rms_norm(output_TNH).reshape(T, N * H) * sigmoid(output_gate_TO)`, run as
custom ops by a `TritonOp` (`__init__.py`). There is one op for the gated call
and one for the ungated call.

Native runs these kernels:
- forward: a copy for a head-major input, torch's fused RMSNorm without a
  weight (on sm_90 and newer, `torch._native`'s CuTe-DSL kernel, each head a
  row of H), `sigmoid(gate)`, and the gating multiply;
- backward: autograd's multiply backward (`grad * sig`, `grad * normed`),
  `sigmoid_backward`, and the RMSNorm's input gradient.

These kernels do it in one pass per direction, reading the input in either
layout:
- Forward: per head, the norm in the CuTe-DSL kernel's order, from
  `kernels/triton/rmsnorm_order.py` (16-byte vectors, 8 lanes per 64-wide
  head, a per-lane fma chain, a halving tree,
  `rsqrt.approx.ftz(div.rn(sum, H) + eps)`), then the sigmoid and the gating
  multiply, rounding to bf16 where native's kernels do. It saves the per-head
  `rstd`.
- Backward: per head, it recomputes the normed head and the sigmoid (the same
  bits) and writes the input's and the gate's gradients. `sigmoid_backward`
  rounds once, as ATen's does.

`kernels.py`'s docstring spells out each rounding.

The sigmoid uses Triton's fast `exp` and division in place of CUDA's `expf`
and IEEE division. On the target, both give the same bf16 for every one of
the 65536 bf16 gate values; `test_triton_every_bf16_gate` checks them all. The
launch shape never changes the bits.

## Inputs

bf16 `output_TNH` `[T, N, H]` (T, N >= 1) with each head contiguous (token-
or head-major), and either a contiguous bf16 `output_gate_TO` `[T, N * H]` or
None. H must be a multiple of 8 up to 16384. A contiguous `output_TNH` must be
16-byte aligned, since native's RMSNorm takes another path for unaligned
inputs. `norm_eps` is a runtime argument. `kernels.covers` checks these; the
interface runs native on other inputs, which is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | the order of native's fused RMSNorm and the rounding of its elementwise kernels |
| Batch invariant | yes | each head is computed alone |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1 and Triton 3.9.0. Native's order belongs to torch's fused RMSNorm and
the compiler it is built with, and the sigmoid shortcut to Triton's lowering
of `exp` and division. Other builds or GPUs can change either. Nothing checks
the target at run time.

The ungated backward matches native for an output gradient that is 16-byte
aligned, as autograd allocates it. Native's RMSNorm backward takes another
path for an unaligned gradient under 2^24 elements.

Verified bitwise against native on that target, forward and backward (the
output, and the input's and gate's gradients):
- every model's dims (N in {128, 32, 16}, H = 64) at T in {1, 17, 4096,
  65536};
- both input layouts, gated and ungated, 8 seeds each, with normal, large,
  denormal and tie-heavy values;
- inputs drawn from every bf16 bit pattern at T <= 4096.

`tests/test_muse_spark_attention_output.py` checks each claim at the test
cases and every model at 4096 tokens.

## Performance

`python benchmarks/bench.py muse_spark_attention_output` on GB300,
microseconds at 16k tokens:

| Model | Dims | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|---|
| Muse Spark 816B-A42B | N=128 H=64 | 303.9 / 476.1 | 140.1 / 211.8 | 146.2 / 199.1 | 131.9 / 199.5 |
| Muse Spark 816B-A42B (TP4) | N=32 H=64 | 87.2 / 133.1 | 47.4 / 60.2 | 43.8 / 56.9 | 39.7 / 57.4 |
| Muse Spark 816B-A42B (TP8) | N=16 H=64 | 47.9 / 76.2 | 25.4 / 34.4 | 25.5 / 33.4 | 23.7 / 33.4 |

Over every model at 4k to 256k tokens:
- forward: 1.58x to 2.35x native's speed (geomean 2.13x), 0.92x
  `torch.compile`'s time (geomean; 0.84x to 0.99x);
- backward: 1.68x to 2.47x native's speed (geomean 2.26x), 0.95x
  `torch.compile`'s time (geomean; 0.94x to 1.00x).

Both kernels issue every load of a row block (the input, the gate, the
gradient) before its row sum, with `evict_first` (each is read once), and
index a token-major input without dividing by N. The forward runs 16 rows
in two warps, the backward 8 rows in two.

# kernels/triton/flux_qkv_split_qk_norm

The `triton` backend of
[`interfaces.flux_qkv_split_qk_norm`](../../../interfaces/flux_qkv_split_qk_norm.py):
hand-written Triton kernels (`kernels.py`) that split Flux's fused qkv into
the query, key and value heads and RMS-normalize the query and key with their
weights, run as custom ops by a `TritonOp` (`__init__.py`).

Native runs these kernels:
- forward: a copy of the query heads and one of the key heads out of the qkv
  (the norm takes contiguous rows), and torch's fused RMSNorm with a weight on
  each (on sm_90 and newer, `torch._native`'s CuTe-DSL kernel, each head a
  row of 128). The value is a view of the qkv;
- backward: the RMSNorm's backward for the query and the key (the input
  gradient, the weight gradient's per-program partial sums, then their final
  sum), and the stack of the three gradients into the contiguous qkv
  gradient.

These kernels do it in one launch forward and one pass backward, plus the
weight gradients' final sums:
- Forward: each program takes a block of heads of one output (the query, the
  key or the value) and reads them in place from the qkv. Per head, the norm
  in the CuTe-DSL kernel's order, from
  [`rmsnorm_order.py`](../rmsnorm_order.py) (16 lanes of one 16-byte vector
  each, a per-lane fma chain, a halving tree,
  `rsqrt.approx.ftz(div.rn(sum, K) + eps)`), then `(x * rstd) * w` rounded
  to bf16. The value is a copy.
- Backward: native's persistent grid of `min(M, 16 * SMs)` programs over the
  M = B * L * H rows, two of them per program here. Each step takes a tile of
  8 rows per native program, recomputes `rstd` in the forward's order, and
  writes the query's and the key's input gradients and the value's gradient
  into the qkv gradient. It accumulates both weights' products in each row
  slot as native's kernel does. Native's final reduction kernel
  (`reduce_rows_kernel`) then adds each weight's partials, rounded once to
  bf16.

`kernels.py`'s docstring spells out each rounding. The launch shapes never
change the bits.

## Inputs

bf16 `qkv` `[B, L, 3 * H * 128]` with unit channel stride (any B and L
strides: the double blocks pass a contiguous projection, the single blocks a
view of `linear1`'s output) and 1 to 2^31 - 1 tokens, and contiguous bf16
weights `[128]`; the epsilons are runtime arguments (None is fp32's machine
epsilon, as native). The kernels compile once per head count. The backward
reads output gradients at any strides with unit channel stride (the double
blocks pass slices of the text-image concat's gradient); others are copied
first. `kernels.covers` checks the inputs, and the interface raises
`ValueError` for others. Native runs ATen's RMSNorm instead of the fused one
for a weight of another dtype or layout.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | the order of native's fused RMSNorm, its weight gradient's blocking included |
| Batch invariant | yes | each head is computed alone; only the weight gradients sum over rows, in native's order |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132,
nvidia-cutlass-dsl 4.8.1 and Triton 3.9.0. Native's order belongs to torch's
fused RMSNorm and the compiler it is built with, and its weight gradient's
blocking to the GPU's SM count. Other torch builds, cutlass-dsl versions or
GPUs can change them. Nothing checks the target at run time.

Native's RMSNorm backward takes another path for a contiguous output gradient
that isn't 16-byte aligned, under 2^24 elements; the kernels match native for
an aligned one, as autograd allocates it.

Verified bitwise against native on that target, for q, k, v and the qkv's and
both weights' gradients:
- H in {24, 12}, both qkv layouts, at (B, L) in {(1, 1), (1, 2), (2, 17),
  (3, 129), (4, 256), (2, 768), (32, 768), (64, 512), (5, 4096)}, plus three
  shapes with H in {1, 3}; 6 seeds each, with the Flux epsilons and with
  (1e-6, None);
- the same shapes with rows scaled from 1e-6 to 1e6, with signed zeros, zero
  rows and zero weights, and with inputs drawn from every bf16 bit pattern;
- output gradients sliced from a longer gradient along L;
- 262144 tokens in both layouts (the qkv past 2^31 elements).

`tests/test_flux_qkv_split_qk_norm.py` checks each claim at the test cases
and every call site at 4096 tokens.

## Performance

`python benchmarks/bench.py flux_qkv_split_qk_norm --compile-tries 3` on
GB300, microseconds at 16k tokens:

| Call sites | Dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| flux-dev double block image, flux-schnell double block image and text | L=256 H=24, contiguous | 135.9 / 369.7 | 70.4 / 504.1 | 93.9 / 148.6 |
| flux-dev double block text | L=512 H=24, contiguous | 135.9 / 369.1 | 69.3 / 508.1 | 93.8 / 148.2 |
| flux-dev single block | L=768 H=24, linear1 view | 134.0 / 362.3 | 68.2 / 493.3 | 93.6 / 146.8 |
| flux-schnell single block | L=512 H=24, linear1 view | 135.9 / 369.8 | 69.5 / 503.3 | 95.0 / 148.3 |
| flux-debug double block image and text | L=256 H=12, contiguous | 72.2 / 196.3 | 39.6 / 272.7 | 52.0 / 90.9 |
| flux-debug single block | L=512 H=12, linear1 view | 71.5 / 194.8 | 40.2 / 271.7 | 51.9 / 90.8 |
| flux-debug CP2 double block image and text | L=128 H=12, contiguous | 72.4 / 195.3 | 39.9 / 272.3 | 51.9 / 90.8 |
| flux-debug CP2 single block | L=256 H=12, linear1 view | 71.8 / 195.4 | 40.4 / 273.5 | 51.9 / 90.6 |

Over every call site at 4k to 256k tokens:
- forward: 1.36x to 1.54x native's speed (geomean 1.41x), and 1.34x
  `torch.compile`'s time (geomean, 1.02x to 1.51x);
- backward: 1.53x to 3.76x native's speed (geomean 2.41x), and 0.31x
  `torch.compile`'s time (geomean, 0.25x to 0.44x);
- forward and backward together: geomean 2.02x native's speed and 0.44x
  `torch.compile`'s time (0.38x to 0.54x).

The forward is slower than `torch.compile`'s because it copies the value:
a custom op can't return a view of its input, while compiled native returns
the value as a view of the qkv and moves two thirds of the bytes. At 64k
tokens and more the forward moves its bytes (the qkv in, q, k and v out) at
86% to 89% of the DRAM roofline, and the backward at 76% to 86% (the
benchmark's 86% to 97% also counts the qkv's value channels, which the
backward doesn't read).

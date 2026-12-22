# kernels/triton/cos_sin_vision_rope

The `triton` backend of
[`interfaces.cos_sin_vision_rope`](../../../interfaces/cos_sin_vision_rope.py):
a hand-written Triton kernel (`kernels.py`) that rotates the Qwen3.5-family
ViT's query and key by each patch's 2D cos/sin RoPE row (rotate-half
convention), forward, and rotates their gradients back, backward.

Native upcasts each tensor to fp32 and runs the rotation as separate eager
ops (two slices, a negation, a cat, two products, an add, a cast): 7 GPU
kernels per tensor forward, more backward, through fp32 intermediates.

This kernel runs one launch each way. Its lanes are the `T * H * D / 2`
`(row, i)` pairs of a (patch, head) row's two halves, `x1[i] = x[i]` and
`x2[i] = x[D/2 + i]`, in order:
- a program takes a contiguous block of pairs, so each element is loaded and
  stored once, and no lane idles when `D / 2` isn't a power of two (36 at
  the 72-wide heads, where a `[rows, next_power_of_2(D / 2)]` tile leaves
  44% of its lanes masked: 1.5x to 2x this layout's time at 256k patches);
- one program rotates the query and the key with the same cos/sin values,
  loaded once; a patch's `rope_cache` row is shared by its H heads (from
  L1).

The backward is the same kernel with the backward's formulas (below). A
`TritonOp` (`__init__.py`) runs it as custom ops and saves only `rope_cache`
for the backward (`saved_primals`, `saved_results`), as native's products'
backward does.

## Inputs

CUDA tensors on one device: a bf16 query and key of one shape `[T, H, D]`
with D even, and a contiguous fp32 `rope_cache` `[T, 1, 2D]` that takes no
gradient; `inverse=False`. That is what every caller passes (the q and k
projections split into heads, and `CosSinVisionRoPE._reshape_cache`'s
`cat(cos, sin).unsqueeze(1)`). `kernels.covers` checks them; the interface
raises `ValueError` for other inputs (no key, other dtypes or shapes, a
non-contiguous cache) and `NotImplementedError` for `inverse=True`, as
native does. The query, key and output gradients are read in place when
each head is a contiguous row (head stride D, any patch stride: q, k split
from one packed projection, dq, dk from a packed gradient) and copied to
that layout first otherwise. Any T (1 included), H and even D; indexing is
int64.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | each output element is computed alone, no atomics |
| Bitwise with native | yes, both outputs and both gradients | eager's fp32 ops: `out1 = x1 * cos1 + (-x2) * sin1`, `out2 = x2 * cos2 + x1 * sin2`, each product rounded to fp32 before the add (no FMA), cast once to bf16 (round to nearest even); backward `grad1 = g1 * cos1 + g2 * sin2 + 0`, `grad2 = g2 * cos2 + -(g1 * sin1) + 0` (below) |
| Batch invariant | yes | elementwise: each patch is computed alone |

The backward is eager autograd's: the add passes the output gradient `g`
(upcast to fp32) to both products; `x * cos` gives `g * cos`, and the
rotate-half product gives `g * sin` back through the cat, the negation and
the two slices. These three terms accumulate into the fp32 upcast's
gradient, and each slice's term is a zero-padded tensor, so the sum gets a
`+ 0` that turns a `-0` into `+0`. The kernel adds that `+ 0`; without it,
53 of the 55 checked cases below differ from native in the signs of zero
gradients.

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. Nothing checks the target at run time.

Verified on that target against native, every bit compared, forward and
backward, query and key, with exact zeros of both signs in the inputs and
gradients and `rope_cache` gathered as `CosSinVisionRoPE` gathers it (patch
`(0, 0)` gives `cos = 1`, `sin = 0`): every model's dims and (3, 4), (5, 40),
(1, 72) at T = 1, 2, 129, 4096 and 65536. Also 2148532992 elements per
tensor (T = 1865046, 16 heads of 72), past the int32 range, forward and
backward, against native on chunks of patches.

`tests/test_cos_sin_vision_rope.py` checks each claim at the test cases and
every model at 4096 patches, strided layouts (a packed projection's q and
k, head-major gradients), that the backward saves only `rope_cache`, and
that torchtitan's override point routes to this kernel.

## Performance

`python benchmarks/bench.py cos_sin_vision_rope` on GB300, microseconds at
16k patches:

| Models | Dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3.5 debugmodel_mm (+5) | H=4 D=64 | 123.4 / 129.1 | 14.9 / 14.9 | 12.9 / 13.8 |
| Qwen3.5 debugmodel_mm (TP2) (+3) | H=2 D=64 | 76.3 / 86.5 | 11.9 / 10.9 | 10.7 / 11.3 |
| Qwen3.5 0.8B_mm | H=12 D=64 | 350.6 / 350.5 | 27.2 / 27.2 | 23.3 / 25.1 |
| Qwen3.5 2B_mm (+1) | H=16 D=64 | 481.4 / 473.6 | 33.3 / 33.3 | 29.2 / 31.0 |
| Qwen3.5 9B_mm (+8) | H=16 D=72 | 544.2 / 570.5 | 35.3 / 36.9 | 33.3 / 35.3 |
| Qwen3.6 27B (TP4) (+1) | H=4 D=72 | 134.8 / 144.1 | 14.8 / 14.8 | 14.8 / 14.8 |
| Qwen3.6 35B-A3B (TP2) | H=8 D=72 | 256.3 / 273.2 | 23.0 / 23.0 | 21.0 / 22.2 |
| Qwen3.8 Flash-Next debugmodel_mm | H=4 D=32 | 76.2 / 86.8 | 10.8 / 10.8 | 10.8 / 10.7 |

Over every model's dims at 4k to 256k patches (32 cases per direction):
- forward: 4.76x to 21.9x native's speed (geomean 12.3x), and 0.86x to
  1.01x torch.compile's time (geomean 0.94x);
- backward: 5.93x to 21.5x native's speed (geomean 12.7x), and 0.90x to
  1.23x torch.compile's time (geomean 0.97x).

Only three cases take more than 1.01x torch.compile's time, all launch
bound at 1 MB per tensor or less: the backward at 4 heads of 32 and 4k
patches (8.7 us against 7.1 us), the backward at 2 heads of 64 and 16k
(1.04x) and the forward at 4 heads of 72 and 4k (1.01x). At 256k patches
the forward moves 83% to 88% of the DRAM roofline at the non-debug models'
dims. Native is what runs in production: no `local_compile` region covers
the point.

Host time per forward call (bench's `host_fwd_us`, no autograd): 38 to 41
us, against 31 to 34 us for torch.compile and 161 to 166 us for native at
4k patches.

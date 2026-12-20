# kernels/triton/complex_vision_rope

The `triton` backend of
[`interfaces.complex_vision_rope`](../../../interfaces/complex_vision_rope.py):
a hand-written Triton kernel (`kernels.py`) that rotates the ViT's query and
key by each patch's 2D RoPE rotation, forward, and their gradients by the
conjugate rotation, backward.

Native upcasts each tensor to fp32, multiplies it as complex64, and casts
the product back: 6 GPU kernels forward and 8 backward, through fp32
intermediates. The `inductor_triton` backend fuses each direction into one
kernel but loads and stores each bf16 element of a pair on its own.

This kernel runs one launch each way, over a `[patches, pairs]` tile:
- each bf16 pair `(x[2j], x[2j + 1])` is loaded as one int32 and each
  complex64 rotation as one int64, so loads and stores are whole pairs (16
  bytes per thread);
- a bf16 widens to fp32 exactly by moving its bits to the high half, so
  the pair's two fp32 values are a shift and a mask of the int32;
- the rotation is eager's fp32 arithmetic (below), and the two bf16 results
  are packed back into one int32;
- one program rotates the query and the key with the same rotations,
  loaded once; a patch's rotation row is shared by its H heads (from L1).

The backward is the same kernel with the rotation's sine negated, as
eager's `grad * rope_cache.conj()`. A `TritonOp` (`__init__.py`) runs it as
custom ops and saves only `rope_cache` for the backward (`saved_primals`,
`saved_results`), as native's complex multiply backward does.

## Inputs

Contiguous CUDA tensors on one device: a bf16 query and key of one shape
`[T, H, D]` with D even, 4-byte aligned (whole pairs), and a complex64
`rope_cache` `[T, 1, D / 2]` that takes no gradient; `inverse=False`. That
is what every caller passes. `kernels.covers` checks them; the interface
raises `ValueError` for other inputs (no key, `inverse=True`, other dtypes
or layouts). Any T, H and D, including 1; indexing is int64.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | each output element is computed alone, no atomics |
| Bitwise with native | yes, both outputs and both gradients | eager CUDA's complex multiply: `out[2j] = fma(x[2j], c, -(x[2j + 1] * s))`, `out[2j + 1] = fma(x[2j + 1], c, x[2j] * s)` in fp32, cast once to bf16 (round to nearest even), and the backward the same with `-s` |
| Batch invariant | yes | elementwise: each patch is computed alone |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. Nothing checks the target at run time.

Verified on that target against native, every bit compared, all bitwise,
forward and backward, query and key: 90 runs over 5 shapes (T x H x D =
129 x 16 x 96, 257 x 12 x 128, 64 x 16 x 72, 33 x 5 x 40, 7 x 3 x 4), 6
kinds of values (normal; exact zeros of both signs; near bf16's largest,
whose rotations can overflow; bf16 denormals; magnitudes spread over the whole
bf16 range; inf, -inf and NaN) and 3 kinds of rotations (gathered as
`ComplexVisionRoPE` gathers them, random angles, and exact quarter turns
with signed-zero parts). In the same runs, the other FMA placements (fusing
an `s` product instead of the `c` product, or no FMA) differ from native in
23 to 27 runs each. Also 2^31 + 512000 elements per tensor (T = 2^22 +
1000, 4 heads of 128), past the int32 range, forward and backward.

`tests/test_complex_vision_rope.py` checks each claim at the test cases and
every model at 4096 patches (with signed zeros), inputs that start off a
4-byte boundary (copied to whole pairs first), that the backward saves only
`rope_cache`, and that torchtitan's override point routes to this kernel.

## Performance

`python benchmarks/bench.py complex_vision_rope` on GB300, microseconds at
16k patches:

| Models | Dims | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|---|
| Muse Spark 816B-A42B_mm (+2) | H=16 D=96 | 174.3 / 178.7 | 172.5 / 176.2 | 62.2 / 70.1 | 37.4 / 37.4 |
| Kimi K2.7 Kimi-VL-A3B (+1) | H=16 D=72 | 131.6 / 135.9 | 129.9 / 132.7 | 58.4 / 62.0 | 31.2 / 31.1 |
| Kimi K3 Kimi-K3_mm (+1) | H=12 D=128 | 172.5 / 180.7 | 173.6 / 176.3 | 64.0 / 66.0 | 37.4 / 37.5 |
| Muse Glimmer 1.5 30B_mm (TP2) | H=8 D=96 | 80.4 / 86.5 | 81.1 / 83.0 | 37.1 / 38.2 | 23.5 / 23.6 |
| Muse Spark 816B-A42B_mm (TP4) | H=4 D=96 | 45.5 / 51.7 | 45.5 / 47.6 | 22.3 / 23.0 | 15.9 / 15.7 |
| Kimi K3 debugmodel_mm (+1) | H=4 D=128 | 56.3 / 64.7 | 55.8 / 59.9 | 27.1 / 29.2 | 18.9 / 18.9 |
| Kimi K2.7 debugmodel | H=4 D=64 | 37.4 / 39.4 | 36.1 / 37.4 | 16.9 / 17.1 | 12.8 / 12.8 |
| Muse Spark debugmodel_mm (+2) | H=4 D=16 | 21.0 / 25.1 | 21.0 / 22.7 | 12.8 / 12.8 | 8.7 / 8.7 |
| Muse Spark debugmodel_mm (TP2) (+1) | H=2 D=16 | 18.9 / 21.0 | 18.9 / 21.0 | 9.1 / 10.8 | 8.7 / 8.7 |

Over every model's dims at 4k to 256k patches (two runs):
- forward: 1.95x to 5.52x native's speed (geomean 3.58x), and 1.01x to
  2.57x `inductor_triton`'s (geomean 1.58x; 1.19x to 2.26x at the
  non-debug models' dims);
- backward: 2.39x to 5.65x native's speed (geomean 3.89x), and 1.00x to
  2.68x `inductor_triton`'s (geomean 1.66x; 1.20x to 2.41x at the
  non-debug models' dims).

At 256k patches the forward moves 85% to 90% of the DRAM roofline at the
non-debug models' dims (`inductor_triton`: 39% to 50%): 467.5 us at 16
heads of 96, where torchtitan's compiled rotation, which isn't bitwise,
takes about 470 us (see the `inductor_triton` README). The smallest wins
are at the debug models' 16-wide heads at 4k and 16k patches (0.06 to 0.5
MB per tensor), where both kernels are launch and latency bound at about
8.7 us.

Host time per forward call (bench's `host_fwd_us`, no autograd): 44 us,
against 55 to 56 us for `inductor_triton` and 108 to 112 us for native.

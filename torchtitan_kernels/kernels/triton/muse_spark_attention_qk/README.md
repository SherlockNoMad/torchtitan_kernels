# kernels/triton/muse_spark_attention_qk

The `triton` backend of
[`interfaces.muse_spark_attention_qk`](../../../interfaces/muse_spark_attention_qk.py):
hand-written Triton kernels (`kernels.py`) that split Muse Spark's fused qkv
projection into the query, key and value heads, norm the query and key,
scale the query (and multiply it by the position temperature) and rotate
both with RoPE. A `TritonOp` (`__init__.py`) runs them as custom ops. There is
one op per set of tensor inputs: the qkv alone (global layers), with
positions (position temperature), and with positions and the RoPE cache
(sliding-window layers).

Native runs these kernels:
- forward: three copies (query, key, value), torch's fused RMSNorm without a
  weight on the query and on the key (on sm_90 and newer, `torch._native`'s
  CuTe-DSL kernel, each head a row of H), the query scale, the position
  temperature's fp32 kernels and its multiply, and RoPE's gather, fp32
  casts, complex multiplies and bf16 casts;
- backward: the same elementwise kernels' backwards, the RMSNorm's input
  gradient for the query and the key, and the concatenation into the qkv
  layout.

These kernels do it in one launch per direction. Each program takes a block
of heads of one output (the query, the key or the value):
- Forward: per head, the norm in the CuTe-DSL kernel's order, from
  `kernels/triton/rmsnorm_order.py` (16-byte vectors, 8 lanes per 64-wide
  head, a per-lane fma chain, a halving tree,
  `rsqrt.approx.ftz(div.rn(sum, H) + eps)`), then the scale, the temperature
  and RoPE, rounding to bf16 where native's kernels do. The value is a copy.
- Backward: per head, RoPE's, the temperature's and the scale's backwards,
  then the norm's input gradient, with `rstd` recomputed from the qkv in the
  forward's order. It writes the qkv's gradient in place of the concatenation.

`kernels.py`'s docstring spells out each rounding. Two of them are worth
knowing: RoPE's complex multiply is contracted as ATen's compiled
`c10::complex` multiply (`(fma(a, c, -(b * d)), fma(b, c, a * d))`), and
ATen divides by the floor scale as a multiply by its fp32 reciprocal. The
launch shape never changes the bits.

## Inputs

bf16 `qkv_TC` `[T, C]` (T >= 1) with contiguous rows (any row stride), and
`head_dim` a multiple of 8 up to 256, so that the backward's lanes are the
forward's. `positions_T` is contiguous int64 `[T]`; without positions, RoPE
rotates token t by the cache's row t, as native does. `cache_PF` is a contiguous
complex64 `[P, H / 2]` that takes no gradient. The kernels compile once per
`heads_per_kv`, KV head count and `head_dim`; the epsilon and the scales are
runtime arguments. `kernels.covers` checks these; the interface runs native
on other inputs, which is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | the order of native's fused RMSNorm and the rounding of its elementwise kernels |
| Batch invariant | yes | each head is computed alone |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1 and Triton 3.9.0. Native's order belongs to torch's fused RMSNorm and
the compiler it is built with, and RoPE's contraction to the compiler ATen is
built with. Other builds or GPUs can change either. Nothing checks the target
at run time.

On a global layer the key's output gradient goes straight into native's
RMSNorm backward, which takes another path for an unaligned gradient under
2^24 elements; the kernels match native for a 16-byte aligned gradient, as
autograd allocates it.

Verified bitwise against native on that target, forward and backward (the
query, key and value, and the qkv's gradient):
- every model's dims (N in {128, 32, 16}, K = N / 8, H = 64) and the debug
  flavor's (N = 8, K = 4, H = 32), at T in {1, 17, 4096, 65536};
- sliding-window, global and global-with-temperature layers, and RoPE with
  temperature, 8 seeds each, on a contiguous and a row-strided qkv, with
  normal, large, denormal and tie-heavy values;
- inputs drawn from every bf16 bit pattern at T <= 4096;
- the global-with-temperature layer at positions drawn anywhere below 2^21,
  at three sets of floor and query scales, T in {4096, 65536}, 4 seeds each.

`tests/test_muse_spark_attention_qk.py` checks each claim at the test cases
and every model at 4096 tokens.

## Performance

`python benchmarks/bench.py muse_spark_attention_qk` on GB300 (the
sliding-window layer, the models' RoPE case), microseconds at 16k tokens:

| Model | Dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Muse Spark 816B-A42B | N=128 K=16 H=64 | 767.3 / 821.0 | 503.9 / 553.1 | 127.5 / 167.5 |
| Muse Spark 816B-A42B (TP4) | N=32 K=4 H=64 | 217.3 / 221.8 | 139.5 / 150.0 | 39.0 / 53.3 |
| Muse Spark 816B-A42B (TP8) | N=16 K=2 H=64 | 117.0 / 116.5 | 77.2 / 85.6 | 24.4 / 30.8 |

Over every model at 4k to 256k tokens:
- forward and backward together: 3.85x to 5.56x native's speed (geomean
  4.91x; 5.37x to 5.56x at 256k tokens), 0.30x `torch.compile`'s time
  (geomean);
- forward: geomean 5.52x native (4.00x to 6.30x), 0.27x `torch.compile`'s
  time (at most 0.37x), up to 71% of the DRAM roofline;
- backward: geomean 4.44x native (3.59x to 5.07x), 0.33x `torch.compile`'s
  time (at most 0.39x), up to 80% of the DRAM roofline.

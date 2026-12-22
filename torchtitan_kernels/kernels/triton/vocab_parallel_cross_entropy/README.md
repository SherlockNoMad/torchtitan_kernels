# kernels/triton/vocab_parallel_cross_entropy (prototype)

A prototype for a future kernel override point: Triton stages of the
per-rank local math of torchtitan's vocab-parallel cross-entropy
(`_LossParallelCrossEntropy` in `torchtitan/components/loss.py`, which runs
when TP > 1). There is no interface, `TritonOp` or torchtitan change yet;
torchtitan's three TP all-reduces stay in torch, between the stages
(`__init__.py` shows the sequence).

Each rank holds bf16 or fp32 logits `[T, V / TP]`. Eager runs about ten fp32
ops over that chunk in the forward and eight in the backward. In Qwen3.6
35B-A3B at TP2 that is 52 launches over `[16384, 124160]` per loss call,
about 56 ms of GPU time, 8 calls per step. Muse Spark (TP4) calls it on fp32
`[3072, 50512]`. The stages read the logits twice in the forward and once in
the backward:

- `local_max`: the rows' `amax` (in the logits' dtype, upcast).
- `local_target_and_sumexp`, after the max all-reduce: the target's shifted
  logit, the target lanes, and the non-target sum of `exp(x - max)` in ATen's
  reduction order.
- `finalize`, after the two SUM all-reduces: torchtitan's `[T]`-sized forward
  tail, the same torch ops.
- `backward`: one elementwise pass from the saved statistics.

`kernels.py`'s docstring gives the orders and the division. The backward's
`exp(x - max) / sum` is `div.rn`: ptxas's own fast path on
`exp(x - max) * 2**64` with the reciprocal computed once per row, scaled back,
and a residual check that rounds the quotients that land exactly halfway
between two denormals. That makes it exact for every `e` in [0, 1] (checked
against `div.rn` for all 1.07e9 of them) at one cost for any logit spread.

## Numerics

Every output and saved tensor is bit for bit the eager code's: loss
(`reduction` `"sum"` and `"none"`), lse, max, the target and non-target
partials before and after their all-reduces, `sum_exp`, `target_grad`,
`target_lane`, and each rank's gradient (with and without lse, scalar,
per-token and stride-0 loss gradients), for bf16 and fp32 logits. That holds
on GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
ATen's reduction order belongs to that torch build and GPU; nothing checks it
at run time.

`tests/test_vocab_parallel_cross_entropy_proto.py` checks it against
`reference.py`, a copy of torchtitan's forward and backward split at its
all-reduces, with an identity all-reduce (a TP group of 1) and simulated TP
groups (the partials combined in rank order): TP2 and TP8 over Qwen's 248320
vocab with bf16 logits, and TP1 (at 609 tokens), TP2 and TP4 over Muse
Spark's 202048 vocab with fp32 logits. The cases cover 16 to 16384 tokens,
ignored labels, labels on and off each shard and at shard edges, target
probabilities around and above the 1/4 branch point, and random, wide and
heavy-tailed (denormal exps and quotients), tied and non-finite logits. A
test also checks `reference.py` against torchtitan's class on bf16 and fp32
logits when torchtitan is installed, and the division against `div.rn` for
every fp32 `e` in [0, 1].

## Coverage limits

`covers()` takes contiguous bf16 or fp32 logits `[T, V_local]` with:

- `V_local % 4 == 0`: eager's row sum then starts each row 16-byte aligned.
  ATen's unaligned head isn't modeled here (`cross_entropy_and_logsumexp`
  models it);
- T >= 16, and no row split across CTAs (`row_sum_layout`). That always holds
  for `V_local <= 130560`, or T >= 609 on GB300;
- int64 labels `[T]`.

fp16 logits aren't covered. A row with a NaN or an infinity (its sum is NaN)
runs `div.rn` itself in the backward.

## Performance

`python benchmarks/proto_vocab_parallel_ce.py` on GB300, `reduction="sum"`,
us of GPU kernel time per call. The fused forward includes `finalize`'s small
ops. The roofline is the bytes the stages must move (the logits read twice
forward, read once and the gradient written backward) at 7928 GB/s.

| per-rank shape | eager fwd | fused fwd (max + sumexp) | eager bwd | fused bwd | % roofline max / sumexp / bwd | bytes-weighted |
|---|---|---|---|---|---|---|
| Qwen TP2 T=4096 V=124160 bf16 | 5635.1 | 355.3 (139.0 + 190.1) | 8143.5 | 495.2 | 92 / 67 / 52 | 62% |
| Qwen TP2 T=16384 V=124160 bf16 | 22308.9 | 1284.9 (539.8 + 711.3) | 32534.6 | 1966.9 | 95 / 72 / 52 | 64% |
| Qwen TP8 T=4096 V=31040 bf16 | 1501.5 | 129.8 (37.5 + 66.2) | 2056.7 | 131.5 | 86 / 48 / 49 | 55% |
| Qwen TP8 T=16384 V=31040 bf16 | 5701.2 | 416.7 (138.1 + 244.7) | 8143.1 | 511.6 | 93 / 52 / 50 | 57% |
| Muse Spark TP4 T=3072 V=50512 fp32 | 1698.1 | 216.2 (88.8 + 99.8) | 2241.7 | 185.9 | 88 / 78 / 84 | 84% |
| Qwen TP2 T=4096 V=124160 bf16, lse | 5643.3 | 362.9 (139.3 + 190.6) | 10278.3 | 515.6 | 92 / 67 / 50 | 61% |

The backward costs the same at any logit spread. Synthetic logits (1% of the
values N(15, 5) or N(20, 5) over a bulk of N(-20, 10) or N(-30, 12)) give
0.03% and 4.7% denormal quotients:

| Qwen TP2 bwd, V=124160 | narrow (randn * 2) | tail, 0.03% denormal | tail, 4.7% denormal | eager (narrow / 4.7%) |
|---|---|---|---|---|
| T=8192 | 985.8 | 985.7 | 985.7 | 16275.9 / 18955.7 |
| T=16384 | 1968.5 | 1967.4 | 1968.6 | 32542.9 / 37915.4 |

Before this division, a block with any `x - max < -69.3` ran `div.rn` itself
(ptxas's slow path for denormal quotients). On the same logits the backward
then took 977.8 / 2428.5 / 5352.4 us at T=8192 and 1951.6 / 4858.7 / 10704.0
us at T=16384.

At Qwen3.6 TP2's call (T=16384), eager takes 54.8 ms and the stages take
3.3 ms. Over 8 calls per step that saves about 413 ms of the 2746 ms step.
The non-target sum and the backward are bound by instructions, not DRAM:
libdevice's `expf` (eager's) costs about 8 instructions per element, and
`div.rn` about 10 after hoisting its reciprocal.

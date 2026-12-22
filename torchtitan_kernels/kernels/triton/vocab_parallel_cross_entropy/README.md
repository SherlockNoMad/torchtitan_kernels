# kernels/triton/vocab_parallel_cross_entropy (prototype)

A prototype for a future kernel override point: Triton stages of the
per-rank local math of torchtitan's vocab-parallel cross-entropy
(`_LossParallelCrossEntropy` in `torchtitan/components/loss.py`, which runs
when TP > 1). There is no interface, `TritonOp` or torchtitan change yet;
torchtitan's three TP all-reduces stay in torch, between the stages
(`__init__.py` shows the sequence).

Each rank holds bf16 logits `[T, V / TP]`. Eager runs about ten fp32 ops over
that chunk in the forward and eight in the backward. In Qwen3.6 35B-A3B at TP2
that is 52 launches over `[16384, 124160]` per loss call, about 56 ms of GPU
time, 8 calls per step. The stages read the logits twice in the forward and
once in the backward:

- `local_max`: the rows' `amax` (bf16, upcast).
- `local_target_and_sumexp`, after the max all-reduce: the target's shifted
  logit, the target lanes, and the non-target sum of `exp(x - max)` in ATen's
  reduction order.
- `finalize`, after the two SUM all-reduces: torchtitan's `[T]`-sized forward
  tail, the same torch ops.
- `backward`: one elementwise pass from the saved statistics.

`kernels.py`'s docstring gives the orders and the division's fast path.

## Numerics

Every output and saved tensor is bit for bit the eager code's: loss
(`reduction` `"sum"` and `"none"`), lse, max, the target and non-target
partials before and after their all-reduces, `sum_exp`, `target_grad`,
`target_lane`, and each rank's gradient (with and without lse, scalar,
per-token and stride-0 loss gradients). That holds on GB300 (sm_103) with
torch 2.17.0.dev20261215+cu132 and Triton 3.9.0. ATen's reduction order
belongs to that torch build and GPU; nothing checks it at run time.

`tests/test_vocab_parallel_cross_entropy_proto.py` checks it against
`reference.py`, a copy of torchtitan's forward and backward split at its
all-reduces, with an identity all-reduce (a TP group of 1) and simulated
TP2 and TP8 groups over Qwen's 248320 vocab (the partials combined in rank
order). The cases cover 16 to 16384 tokens, ignored labels, labels on and off
each shard and at shard edges, target probabilities around and above the
1/4 branch point, and random, wide (denormal exps), tied and non-finite
logits. A test also checks `reference.py` against torchtitan's class when
torchtitan is installed, and the division fast path against `div.rn`.

## Coverage limits

`covers()` takes contiguous bf16 logits `[T, V_local]` with:

- `V_local % 4 == 0`: eager's row sum then starts each row 16-byte aligned.
  ATen's unaligned head isn't modeled here (`cross_entropy_and_logsumexp`
  models it);
- T >= 16, and no row split across CTAs (`row_sum_layout`). That always holds
  for `V_local <= 130560`, or T >= 609 on GB300;
- int64 labels `[T]`.

fp32 logits aren't covered. The backward runs `div.rn` itself (ptxas's slow
path for denormal quotients) on any 4096-element block with `x - max < -69.3`.
The result stays bitwise, but that block costs several times more. On
`randn * 16` logits the backward at T=4096, V=124160 takes about 3.0 ms
instead of 0.49 ms (eager: 9.7 ms instead of 8.1 ms).

## Performance

`python benchmarks/proto_vocab_parallel_ce.py` on GB300, `reduction="sum"`,
us of GPU kernel time per call. The fused forward includes `finalize`'s small
ops. The roofline is the bytes the stages must move (the bf16 logits read
twice forward, read once and the gradient written backward) at 7928 GB/s.

| per-rank shape | eager fwd | fused fwd (max + sumexp) | eager bwd | fused bwd | % roofline max / sumexp / bwd | bytes-weighted |
|---|---|---|---|---|---|---|
| TP2 T=4096 V=124160 | 5636.9 | 358.2 (138.7 + 189.6) | 8130.6 | 490.6 | 93 / 68 / 52 | 63% |
| TP2 T=16384 V=124160 | 22297.2 | 1288.7 (540.7 + 711.5) | 32510.1 | 1950.6 | 95 / 72 / 53 | 64% |
| TP8 T=4096 V=31040 | 1507.9 | 133.9 (37.8 + 65.7) | 2056.0 | 130.4 | 85 / 49 / 49 | 55% |
| TP8 T=16384 V=31040 | 5702.6 | 419.7 (138.7 + 244.9) | 8136.7 | 507.3 | 93 / 52 / 51 | 58% |
| TP2 T=4096 V=124160, lse | 5647.3 | 366.5 (138.7 + 189.9) | 10271.7 | 492.2 | 93 / 68 / 52 | 63% |

At Qwen3.6 TP2's call (T=16384), eager takes 54.8 ms and the stages take
3.2 ms. Over 8 calls per step that saves about 413 ms of the 2746 ms step.
The non-target sum and the backward are bound by instructions, not DRAM:
libdevice's `expf` (eager's) costs about 8 instructions per element, and
`div.rn` 3 FMAs after hoisting its reciprocal.

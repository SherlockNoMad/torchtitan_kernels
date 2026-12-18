# kernels/triton/cross_entropy_loss

The `triton` backend of
[`interfaces.cross_entropy_loss`](../../../interfaces/cross_entropy_loss.py):
hand-written Triton kernels (`kernels.py`) for the summed cross-entropy of
the fp32-upcast logits, run as custom ops by a `TritonOp` (`__init__.py`).

Native upcasts the logits to fp32 (a copy for bf16 logits), runs log_softmax
over each row into a `[T, V]` fp32 tensor, and nll_loss sums the labeled
tokens' negated log-probs. Its backward writes nll_loss's `[T, V]` gradient,
then log_softmax's backward, then (bf16 logits) a cast. These kernels read
the logits once per direction and write only what's needed:

- Forward: one program (1024 lanes) per row. It finds the row's max, sums
  `exp(x - max)` in the order of native's log_softmax, and writes the max,
  `log(sum)` and the label's log-prob, which nll_loss sums over tokens (the
  same ATen call, so in native's order at every T).
- Backward: elementwise, `fma(-exp((x - max) - log(sum)), s, g_label)` from
  the saved max and `log(sum)`, as native's log_softmax backward rounds it.

The row sum adds in native's log_softmax order, which `kernels.py`'s
docstring spells out:
- 1024 lanes per row; a row whose start in the fp32 logits isn't 16-byte
  aligned (V % 4 != 0, or a chunk view of fp32 logits) first gives one
  element to each lane past its offset.
- Each lane chains `exp(x - max)` over its 4-vectors at stride 1024 vectors,
  then the leftover elements at stride 1024.
- Lanes combine by a halving tree within each warp, then over the 32 warps.

The max is the largest non-NaN logit, starting from the lowest finite fp32,
as native's. Each label is device-asserted to be in [0, V) or the ignore
index before the forward reads it, as native's nll_loss asserts (and as
Inductor compiles indirect indexing): an out-of-range label stops the program
with a device-side assert instead of reading another row.

## Inputs

Contiguous bf16 or fp32 `pred_TV` `[T, V]` (any T >= 1, V >= 16384: native's
log_softmax takes other kernels for shorter rows) and int64 `labels_T` `[T]`.
fp32 logits may start anywhere (a chunk view of a larger tensor).
`kernels.covers` checks these; the interface runs native on other inputs (no
model's): native is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics; the sum over tokens is ATen's reduction |
| Bitwise with native | on the target below | native log_softmax's order, its backward's fma, and the same nll_loss sum over tokens |
| Batch invariant | no | the loss sums over tokens, as native's does |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Native's order belongs to torch's softmax kernels and the compiler they are
built with. Other torch builds or GPUs can change it. Nothing checks the
target at run time.

Verified bitwise against native on that target (loss and gradient, byte for
byte):
- every model's V (bf16, or fp32 for the models with fp32 logits) at T in
  {1, 17, 608, 609, 4096}, 8 seeds each, and at T in {2, 3, 4, 5, 8, 15, 16,
  31, 33, 600, 616}, 2 seeds each;
- fp32 chunk views starting mid-vector (V = 200058, 202048, 16387), and
  V = 16384 and 16387;
- rows with +inf, -inf or NaN logits and rows of all -inf, labeled (NaN
  loss) and ignored, NaN payloads included.

`tests/test_cross_entropy_loss.py` checks each claim at the test cases and
every model at 4096 tokens, the non-finite rows, and the label assert.

## Performance

`python benchmarks/bench.py cross_entropy_loss` on GB300, microseconds at
16k tokens:

| Model | V | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Llama 3 8B | 128256 | 6811.6 / 8550.9 | 1099.1 / 1633.2 | 1109.2 / 1516.6 |
| Qwen3 32B | 151936 | 7994.2 / 10033.1 | 1221.7 / 2081.5 | 1343.2 / 1803.4 |
| Qwen3.5 397B-A17B | 248320 | 13056.1 / 16295.3 | 1941.9 / 3145.2 | 2338.5 / 2877.0 |
| DeepSeek-V3 16B | 102400 | 5420.8 / 6786.5 | 744.5 / 1210.0 | 900.9 / 1174.6 |
| DeepSeek-V3 671B | 129280 | 6894.5 / 8560.0 | 1013.0 / 1725.6 | 1122.9 / 1520.8 |
| GPT-OSS 120b | 201088 | 10549.8 / 13214.6 | 1596.8 / 2744.4 | 1869.0 / 2373.6 |
| Kimi K3.1 Kimi-K3.1-Pro | 163840 | 8609.0 / 10775.1 | 1157.8 / 2015.0 | 1444.2 / 1885.0 |
| Muse Glimmer 30B (+1), fp32 | 202048 | 7881.2 / 10683.1 | 1878.6 / 3958.7 | 3696.1 / 3840.8 |
| Inkling2 2-small, fp32 | 200058 | 7919.4 / 10726.2 | 1867.2 / 4686.4 | 4161.7 / 4017.3 |

Over every model at 4k to 64k tokens (native runs out of memory at 256k):
- forward: 1.8x to 6.3x native's speed (geomean 4.57x), and 1.34x
  `torch.compile`'s time (geomean; 1.01x to 2.30x, worst for the fp32
  logits): native's order needs each row's max before its sum, so the
  forward reads each row twice;
- backward: 2.7x to 5.8x native's speed (geomean 4.83x), and 0.90x
  `torch.compile`'s time (geomean; 0.83x to 0.98x).

The label assert costs nothing measurable: the forward with and without it
runs within 0.4% at 16k tokens (V = 128256, 248320, 202048 and 200058).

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
  same ATen call, so in native's order at every T). Both passes load 4-vectors
  from 16-byte boundaries, also on fp32 rows that start mid-vector: the max
  (any order) reads such a row's whole vectors and its < 4 elements at each
  end, and the sum's vectors start at a boundary by native's order.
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
  {1, 2, 3, 5, 17, 129, 256, 608, 609, 4096, 16384}, 2 seeds each, and the
  loss at T = 65536 for V = 128256 and 248320 (bf16), 202048 and 200058
  (fp32);
- fp32 logits starting 1, 2 or 3 elements past a 16-byte boundary, and
  `[1:]` row views, at V = 202048, 200058, 16385, 16386 and 16387 and T in
  {1, 2, 17, 609, 4096};
- rows with +inf, -inf or NaN logits and rows of all -inf, labeled (NaN
  loss) and ignored, NaN payloads included.

`tests/test_cross_entropy_loss.py` checks each claim at the test cases and
every model at 4096 tokens, the non-finite rows, and the label assert.

## Performance

`python benchmarks/bench.py cross_entropy_loss` on GB300, microseconds at
16k tokens:

| Model | V | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Llama 3 8B | 128256 | 6804.7 / 8549.2 | 1098.9 / 1634.1 | 1075.7 / 1517.7 |
| Qwen3 32B | 151936 | 7997.5 / 10026.8 | 1222.4 / 2085.0 | 1304.8 / 1805.1 |
| Qwen3.5 397B-A17B | 248320 | 13048.5 / 16304.3 | 1943.7 / 3148.1 | 2336.0 / 2875.8 |
| DeepSeek-V3 16B | 102400 | 5418.8 / 6783.7 | 745.0 / 1211.4 | 881.0 / 1175.4 |
| DeepSeek-V3 671B | 129280 | 6894.8 / 8549.0 | 1013.5 / 1727.6 | 1087.5 / 1521.9 |
| GPT-OSS 120b | 201088 | 10556.1 / 13213.7 | 1598.1 / 2749.3 | 1870.8 / 2375.7 |
| Kimi K3.1 Kimi-K3.1-Pro | 163840 | 8611.0 / 10790.0 | 1158.7 / 2016.4 | 1398.2 / 1887.3 |
| Muse Glimmer 30B (+1), fp32 | 202048 | 7888.0 / 10677.5 | 1878.6 / 3957.2 | 3566.0 / 3816.0 |
| Inkling2 2-small, fp32 | 200058 | 7914.2 / 10724.8 | 1865.0 / 4714.5 | 3539.2 / 4019.5 |

Over every model at 4k to 64k tokens (native runs out of memory at 256k):
- forward: 2.2x to 6.5x native's speed (geomean 4.75x), and 1.29x
  `torch.compile`'s time (geomean; 0.98x to 1.98x, worst for the fp32
  logits);
- backward: 2.7x to 5.8x native's speed (geomean 4.82x), and 0.90x
  `torch.compile`'s time (geomean; 0.83x to 0.98x).

The forward trails `torch.compile`'s because native's order needs each row's
max before its first `exp`, so it reads each row twice, while
`torch.compile`'s online softmax reads it once (and takes a cheaper,
approximate exp; native's `expf` costs about 9 instructions per element). At
16k tokens the sum pass alone, without the max pass, takes 1317 us at
V = 248320 (bf16) and 1978 us at V = 202048 (fp32), against
`torch.compile`'s 1936 us and 1873 us for the whole forward. Reading each row
once means keeping it on chip between its two passes. A row (0.5 to 0.8 MB)
is larger than an SM's shared memory, and keeping rows in L2 instead caps
the rows in flight (L2 holds about 120 bf16 rows at V = 248320) below what
the 1024-lane order needs to fill the GPU. Bitwise prototypes of both, rows
in shared memory split over 8 to 16 CTAs that exchange their maxes and L2
re-reads pipelined across rows, ran slower than this kernel.

The label assert costs nothing measurable: the forward with and without it
runs within 0.4% at 16k tokens (V = 128256, 248320, 202048 and 200058).

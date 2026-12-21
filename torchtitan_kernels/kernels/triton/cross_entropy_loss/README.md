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
  same ATen call, so in native's order at every T). Both passes load
  4-vectors from 16-byte boundaries, also on fp32 rows that start mid-vector:
  the max (any order) reads such a row's whole vectors and its < 4 elements
  at each end, and the sum's vectors start at a boundary by native's order.
  The max compares the logits in their own dtype (a bf16 orders as its fp32
  value) with L2's evict_last priority, and the sum reads them with
  evict_first, so it finds each row in L2 while the rows in flight fit there
  (bf16 logits; not 200k fp32 logits per row). The sum loads bf16 logits as
  int32 pairs, one shift or mask per element to fp32.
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
| Llama 3 8B | 128256 | 6809.4 / 8555.7 | 1100.7 / 1632.5 | 955.1 / 1516.2 |
| Qwen3 32B | 151936 | 7993.3 / 10029.9 | 1224.0 / 2081.5 | 1037.3 / 1805.0 |
| Qwen3.5 397B-A17B | 248320 | 13045.3 / 16291.2 | 1942.9 / 3144.3 | 1644.3 / 2874.4 |
| DeepSeek-V3 16B | 102400 | 5421.3 / 6787.8 | 746.1 / 1209.5 | 740.2 / 1174.2 |
| DeepSeek-V3 671B | 129280 | 6895.6 / 8550.3 | 1014.5 / 1725.2 | 968.9 / 1520.6 |
| GPT-OSS 120b | 201088 | 10554.1 / 13217.0 | 1598.9 / 2744.8 | 1288.7 / 2374.5 |
| Kimi K3.1 Kimi-K3.1-Pro | 163840 | 8607.8 / 10771.2 | 1159.9 / 2015.0 | 1039.0 / 1884.8 |
| Muse Glimmer 30B (+1), fp32 | 202048 | 7880.8 / 10680.1 | 1885.1 / 3958.5 | 3203.4 / 3844.9 |
| Inkling2 2-small, fp32 | 200058 | 7919.7 / 10721.3 | 1870.6 / 4689.7 | 3232.0 / 4022.9 |

Over every model at 4k to 64k tokens (native runs out of memory at 256k):
- forward: 2.4x to 8.6x native's speed (geomean 5.80x), and 1.05x
  `torch.compile`'s time (geomean; 0.80x to 1.80x). bf16 logits: 0.80x to
  1.07x (worst DeepSeek-V3 16B at 4k tokens); fp32 logits: 1.66x to 1.80x;
- backward: 2.7x to 5.8x native's speed (geomean 4.82x), and 0.90x
  `torch.compile`'s time (geomean; 0.83x to 0.98x).

Native's order needs each row's max before its first `exp`, so the forward
reads each row twice, while `torch.compile`'s online softmax reads it once
(with a cheaper, approximate exp; native's `expf` costs about 8 instructions
per element). With bf16 logits the second read comes mostly from L2 and
the forward is bound by its instructions, which it trims (the max in bf16,
the sum's int32 loads), so it runs at about `torch.compile`'s time. The fp32
rows in flight (two programs per SM, 0.8 MB each at V = 200k) are about
twice L2, so most of their second read comes from DRAM: the forward reads
about 1.9 times the logits from DRAM, at the DRAM roofline. Bitwise
prototypes with fewer rows in flight ran slower: a persistent program per
SM that overlaps a row's sum with the next row's max (123 MB in flight)
still misses L2, and on 96 SMs it reads 1.2 times the logits but issues
too slowly; earlier ones kept rows in shared memory across 8 to 16 CTAs.

The label assert costs nothing measurable: the forward with and without it
runs within 0.4% at 16k tokens (V = 128256, 248320, 202048 and 200058).

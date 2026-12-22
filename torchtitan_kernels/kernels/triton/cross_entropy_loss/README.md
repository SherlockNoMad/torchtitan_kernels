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

- Forward: per row, it finds the max, sums `exp(x - max)` in the order of
  native's log_softmax, and writes the max, `log(sum)`, the label's log-prob
  and nll_loss's target, and nll_loss sums the log-probs over tokens (the
  same ATen call, so in native's order at every T). Both passes load
  4-vectors from 16-byte boundaries, also on fp32 rows that start mid-vector.
  The max compares the logits in their own dtype (a bf16 orders as its fp32
  value) with L2's evict_last priority, and the sum reads them with
  evict_first, so it finds them in L2 while the rows in flight fit there.
  The sum loads bf16 logits as int32 pairs, one shift or mask per element to
  fp32. Two kernels, the same values:
  - many bf16 rows: one program (1024 lanes) per row. The max reads a
    mid-vector row's whole vectors and its < 4 elements at each end.
  - fp32 rows, and few rows (fewer than a quarter of the SMs for bf16, a
    third for fp32): 8 programs per row, each holding 128 of native's
    lanes, in a persistent grid as large as fits on the GPU at once (so half
    as many rows in flight). A row's programs exchange their max through
    memory (a counter per row), then each adds its lanes' sums and stores its
    4 warp sums, and the row's last program adds the 32. Since a row's
    programs wait on each other, the kernel is a cooperative launch: the
    driver starts the whole grid at once (sized to its limit, the occupancy
    per SM times the SMs), also while other kernels, such as collectives on
    other streams, hold SMs. It captures in CUDA graphs.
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
| Deterministic | yes | fixed reduction orders (the split kernel's atomics only count arrivals); the sum over tokens is ATen's reduction |
| Bitwise with native | on the target below | native log_softmax's order, its backward's fma, and the same nll_loss sum over tokens |
| Batch invariant | no | the loss sums over tokens, as native's does |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Native's order belongs to torch's softmax kernels and the compiler they are
built with. Other torch builds or GPUs can change it. Nothing checks the
target at run time.

Verified bitwise against native on that target (byte for byte):
- the loss at every model's V (bf16, or fp32 for the models with fp32
  logits) at T in {1, 2, 3, 5, 17, 129, 256, 609, 4096, 16384}, and at
  T = 65536 for V = 128256 and 248320 (bf16), 202048 and 200058 (fp32);
  the loss and gradient at every model's V at T in {1, 17, 256, 609, 4096},
  and at T = 16384 for V = 248320 (bf16) and 202048 (fp32);
- fp32 logits starting 1, 2 or 3 elements past a 16-byte boundary at
  V = 202048, 200058, 16385, 16386 and 16387 and T in {1, 2, 17, 609} (the
  gradient too at offsets 1 and 3, V = 202048 and 16387, T in {2, 17, 609}),
  and bf16 rows of V = 16385, 16386, 16387 and 20001 at T in {1, 5, 300};
- an eighth of the labels ignored, and rows with +inf, -inf or NaN logits
  and rows of all -inf, labeled (NaN loss) and ignored.

`tests/test_cross_entropy_loss.py` checks each claim at the test cases and
every model at 4096 tokens, the non-finite rows (with both kernels: rows
split across programs at 17 and 609 tokens, a program per row at 256), and
the label assert.

## Performance

`python benchmarks/bench.py cross_entropy_loss` on GB300, microseconds at
16k tokens (native from a separate run on another GPU of the same host):

| Model | V | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Llama 3 8B | 128256 | 6801.0 / 8548.3 | 1100.4 / 1633.0 | 957.0 / 1516.6 |
| Qwen3 32B | 151936 | 7992.2 / 10021.1 | 1223.7 / 2083.5 | 1035.9 / 1803.2 |
| Qwen3.5 397B-A17B | 248320 | 13043.1 / 16277.8 | 1952.5 / 3146.0 | 1622.5 / 2871.4 |
| DeepSeek-V3 16B | 102400 | 5418.7 / 6773.4 | 746.4 / 1210.7 | 747.8 / 1174.2 |
| DeepSeek-V3 671B | 129280 | 6893.3 / 8552.1 | 1014.8 / 1725.9 | 971.0 / 1520.3 |
| GPT-OSS 120b | 201088 | 10549.5 / 13214.3 | 1598.7 / 2746.0 | 1287.0 / 2374.3 |
| Kimi K3.1 Kimi-K3.1-Pro | 163840 | 8603.9 / 10782.5 | 1160.3 / 2015.5 | 1039.5 / 1883.2 |
| Muse Glimmer 30B (+1), fp32 | 202048 | 7884.7 / 10671.6 | 1885.8 / 3959.7 | 2766.6 / 3838.4 |
| Inkling2 2-small, fp32 | 200058 | 7915.0 / 10714.5 | 1871.2 / 4663.5 | 2954.7 / 4015.2 |

Over every model at 4k to 64k tokens (native runs out of memory at 256k):
- forward: 2.6x to 8.6x native's speed (geomean 5.97x), and 1.02x
  `torch.compile`'s time (geomean; 0.80x to 1.65x). bf16 logits: 0.80x to
  1.05x (worst DeepSeek-V3 16B at 4k tokens); fp32 logits: 1.45x to 1.65x;
- backward: 2.7x to 5.8x native's speed (geomean 4.82x), and 0.90x
  `torch.compile`'s time (geomean; 0.83x to 0.98x).

At the RL counts (`--regime rl`, 16 to 8192 tokens) the forward takes 1.02x
`torch.compile`'s time (geomean; 0.63x to 1.56x): bf16 logits 0.63x to
1.37x, fp32 logits 0.95x to 1.56x. At 16 tokens it takes 1.0x to 1.4x:
the logits are 3 to 13 MB, so the time is latency (the kernel's two reads
with the max exchange between them, the counters' memset and nll_loss's
kernel), against `torch.compile`'s split online softmax.

Native's order needs each row's max before its first `exp`, so the forward
reads each row twice, while `torch.compile`'s online softmax reads it once
(with a cheaper, approximate exp; native's `expf` costs about 8 instructions
per element). With bf16 logits the second read comes mostly from L2 and
the forward is bound by its instructions, which it trims (the max in bf16,
the sum's int32 loads), so it runs at about `torch.compile`'s time. fp32
rows are 0.8 MB at V = 200k: with a program per row (two per SM) the rows
in flight are about twice L2, and the forward reads 1.7 times the logits
from DRAM (ncu, 4096 tokens, V = 202048). The split kernel keeps a row per
SM in flight (about L2's size) and reads 1.08 times the logits from DRAM,
in 0.86x to 0.92x a program per row's time at 4k to 64k tokens. It then moves about 12 TB/s through L2 (the
logits' fill and both reads), near what a read of L2-resident data reaches
on this GPU (about 15 TB/s), which bounds a forward that reads each row
twice; a single read of the logits runs at 85% of the DRAM roofline.
Bitwise prototypes that kept each program's slice of a row in shared memory
across the max exchange (one read) ran slower: a slice takes about 100 KB
at 8 programs per row, so few warps fit per SM and they wait on the row's
other programs at the exchange.

The cooperative launch places the grid's first 32 programs (its first 4
groups) on 4 SMs, the rest round robin (GB300). When the rows don't divide
evenly among the groups, the first groups take one row more, so those SMs
finish last: the fp32 forward at 512 to 2048 tokens takes 2% to 11% longer
than an ordinary launch of the same grid, which spreads them. It takes the
same time at multiples of the group count (456, 608, 1064 tokens) and from
4k tokens up.

The label assert costs nothing measurable: the forward with and without it
runs within 1.2% at 16k tokens (V = 128256, 248320, 202048 and 200058)
and at 16 tokens.

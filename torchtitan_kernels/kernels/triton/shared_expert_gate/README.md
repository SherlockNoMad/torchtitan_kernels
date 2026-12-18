# kernels/triton/shared_expert_gate

The `triton` backend of
[`interfaces.shared_expert_gate`](../../../interfaces/shared_expert_gate.py):
hand-written Triton kernels (`kernels.py`) for `sigmoid(gate_T1) * out_TD`,
run as custom ops by a `TritonOp` (`__init__.py`).

Native runs two ATen kernels forward (the gate's sigmoid, then the product)
and four backward:
- `out`'s gradient, `dy * s`;
- the product `dy * out`, in bf16;
- autograd's sum of that product over D (`sum_to_size`), with ATen's
  reduction, into a bf16 `[T, 1]`;
- `sigmoid_backward` of the sum.

These kernels do it in one pass each way:

- Forward: one pointwise pass computes each row's `s = sigmoid(gate)` and
  writes `s * out`. Consecutive programs take consecutive blocks of memory.
- Backward: a program takes a block of rows. It loads their `dy` and `out`
  (all of a model's row at once), writes their `out` gradient and sums their
  products in the order of ATen's reduction, then applies
  `sigmoid_backward`. It recomputes `s` from the gate rather than saving it.

The elementwise math is ATen's: fp32 opmath, CUDA's accurate `exp` and IEEE
division in the sigmoid, each product rounded to bf16 as native's tensors
are, and the sigmoid backward's `(g * (1 - s)) * s`. Kernels launch with fp
fusion off, so nothing is contracted that native doesn't contract.

The sum over D follows ATen's reduction over the last dim of a contiguous bf16
`[T, D]`, as `kernels/triton/row_sum_order.py` models it for 16-bit rows (its
docstring spells it out):
- Each row is split into 8-element (16-byte) vectors.
- `config` gives the threads that share a row: from 16 rows, 32 lanes, and
  16 warps from D = 8192; below 16 rows, more lanes (up to 512), since a
  block then holds fewer rows.
- Each thread keeps one accumulator per vector element and adds them in
  order at the end (`lane_chain`).
- A row's lanes, then its warps, combine by halving trees (`lane_tree`).

The launch shapes never change the bits.

## Inputs

Contiguous bf16 `gate_T1` `[T, 1]` and `out_TD` `[T, D]`, T >= 1, D a multiple
of 8 from 128 to 65536. `kernels.covers` checks these; the interface runs
native on other inputs (no model's), which is bitwise with itself:
- Other D take other paths through ATen's reduction: unvectorized rows, or
  rows split across CTAs.
- A gradient `dy` that isn't contiguous runs native's backward ops in the
  triton backend: native's product `dy * out` takes its layout from `dy`'s
  strides, which can change the sum's order.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | ATen's elementwise math, and the order of ATen's reduction for the gate's gradient |
| Batch invariant | yes, as native | each row is computed alone; the gate's gradient sums each row in the order native does |

Below 16 rows native's sum over D gives each row more lanes, so a row's fp32
sum can differ in its last bits from the same row in a larger batch. The bf16
rounding of that sum almost always hides the difference. These kernels follow
native exactly here, so they hold batch invariance exactly as far as native
does.

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
The gate's gradient takes the order of ATen's reduction, so other torch builds
can change it. Nothing checks the target at run time.

Verified bitwise against native on that target (the output and both
gradients), 2 seeds each (one with `out` spread over 2^-12 to 2^12, so most
of the gate's fp32 sums round):
- the models' D (2048, 2560, 3072, 4096, 8192) at T in {1, 2, 3, 4, 5, 7, 8,
  11, 13, 15, 16, 17, 31, 32, 97, 129, 256, 1000, 4096, 4099, 16384, 65536,
  65537, 131071}, and at 262144 tokens (300007 too at D 2048 and 8192), past
  2^31 elements;
- D in {128, 136, 256, 1000, 1024, 5120, 6144, 10240, 16384, 32768, 65536}
  at T in {1, 2, 5, 15, 16, 17, 300, 4099}.

The bf16 rounding of the gate's sum can hide an order mistake, so the fp32
row sums were also checked against ATen's sum of the same bf16 values into
fp32, which runs the same reduction. The check covered 17 D from 128 to
65536 and 21 T from 1 to 4097, with values spread over 2^-24 to 2^24. Half
the lanes mismatches at every shape probed.

`tests/test_shared_expert_gate.py` checks each claim at the test cases (2, 129
and 256 tokens: both row layouts at every model's D) and every model at 4096
tokens.

## Performance

`python benchmarks/bench.py shared_expert_gate` on GB300, microseconds at 64k
tokens:

| Models | D | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3.5 35B-A3B (+2) | 2048 | 291.7 / 460.9 | 83.0 / 122.0 | 82.6 / 121.0 |
| Qwen3.8 Flash Next 125B-A6B | 2560 | 362.4 / 568.7 | 101.5 / 154.6 | 101.4 / 147.8 |
| Qwen3.5 122B-A10B | 3072 | 431.4 / 676.4 | 120.3 / 175.2 | 120.4 / 176.2 |
| Qwen3.5 397B-A17B | 4096 | 570.8 / 885.8 | 158.0 / 229.7 | 157.0 / 231.7 |
| Qwen3.8 2.4T-A95B | 8192 | 1128.9 / 1876.8 | 307.4 / 475.5 | 306.4 / 457.8 |

Over every model at 4k to 256k tokens (two runs):
- forward: 2.4x to 3.7x native's speed (geomean 3.27x), and 0.99x to 1.00x
  `torch.compile`'s time (geomean; single cases up to 1.03x at 4k and 16k
  tokens, which compile's own time also varies by between runs);
- backward: 2.8x to 4.4x native's speed (geomean 3.64x), and 0.98x
  `torch.compile`'s time (geomean; single cases up to 1.04x at 16k tokens).

Native runs at about 23% of the DRAM roofline (bench.py's `%roofline`) in
either direction. Its forward product broadcasts `s` over D, and its backward
makes three passes over `[T, D]` where these kernels make one. These kernels
reach 81% to 91% of the roofline from 64k tokens.

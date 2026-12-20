# kernels/triton/moe_permute_and_pad

The `triton` backends of
[`interfaces.moe_permute_and_pad`](../../../interfaces/moe_permute_and_pad.py)
and its inverse,
[`interfaces.moe_unpermute_and_unpad`](../../../interfaces/moe_unpermute_and_unpad.py)
(whose package, [`../moe_unpermute_and_unpad`](../moe_unpermute_and_unpad),
holds only its `TritonOp`): hand-written Triton kernels (`kernels.py`) for the
TorchAO dispatcher's padded permute, run as custom ops by a `TritonOp` each.

Native's permute (torchao's `permute_and_pad`) appends a zero row to the
input (a full copy), builds the indices with a few small ops and a Triton
kernel, and gathers; its backward zero-fills `[R + 1, D]` and runs an
accumulating `index_put`, which sorts all P indices first. Native's
unpermute is an `index_put` into `R + 1` rows, and its backward zero-pads the
gradient (`slice_backward`, a copy) before gathering. Each kernel here moves
each row once:

- `_layout_kernel`, one program: the group sizes `m[j] = round_up(max(count_j,
  pad), pad)` and a table of the EP x e segments in expert-major order (first
  padded row, first input row, count), from the rank-major counts by prefix
  sums.
- `_index_kernel`: `perm[p]`, the input row of padded row p or -1: p's
  segment is the last whose first padded row is at or before p (a binary
  search of the table), and p is real if it falls within its count.
- `_gather_kernel`: `out[p] = src[perm[p]]`, a zero row where `perm[p] = -1`.
  The permute's forward and the unpermute's backward.
- `_scatter_kernel`: `out[perm[p]] = src[p]` where `perm[p] >= 0`, each
  output row written once (`perm` holds every input row once). The
  unpermute's forward copies; the permute's backward adds the row to +0.0
  in fp32 as `index_put` does, so a -0.0 gradient becomes +0.0 and a NaN
  comes out as the add makes it.

The row kernels run over the flattened rows, 2048 elements per program (D
is a compile-time constant). The permute is 3 launches forward (two of them
tiny) and 1 backward, and the unpermute 1 and 1, against native's copies,
zero-fills and sort.

## Inputs

Permute: CUDA rows `[R, D]` in bf16, fp16 or fp32 with contiguous rows (any
row stride); contiguous int32 or int64 counts `[EP * e]` on the same device,
at most 4096 segments; `ep_size >= 1` dividing them; `pad_multiple >= 1`. The
counts must sum to R (the interface's contract; a row past R reads as
padding). Unpermute: CUDA rows `[P, D]` with contiguous rows, contiguous
int32 indices `[P]` on the same device, and `input_shape` `(R, D)`.
`kernels.covers_permute` and `kernels.covers_unpermute` check these; other
inputs raise `ValueError`.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics, each output row written once |
| Bitwise with native | on the target below | copies, zero rows, and the permute's backward adds to +0.0 as `index_put` does |
| Batch invariant | yes | each row is moved alone |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. Only the permute's backward does arithmetic (the add to +0.0);
the rest is data movement. Nothing checks the target at run time.

Verified bitwise against native on that target, every byte of every output
and gradient (permute: padded rows, indices, group sizes, input gradient;
unpermute: rows, routed-output gradient):
- 5280 runs: (EP, e, pad) in {(64, 4, 128), (64, 4, 32), (2, 2, 4), (1, 8,
  16), (3, 5, 8), (1, 1, 1), (8, 3, 3), (256, 4, 128), (64, 64, 32), (1, 256,
  128), (16, 8, 1)}, D in {1, 7, 32, 33, 512, 7168}, bf16, fp16 and fp32, R in
  {0, 1, 5, 300, 4097}, random counts, half the experts empty and all rows on
  one segment, int64 and int32 counts; inputs and gradients with NaNs (with
  payloads), infinities and signed zeros;
- past 2^31 elements of the padded rows (int64 indexing): both layouts at R =
  300000 (37.5k tokens per rank), forward and backward of both ops.

`tests/test_moe_permute_and_pad.py` and `tests/test_moe_unpermute_and_unpad.py`
check each claim at the test cases and every layout at 4096 tokens, and that
uncovered inputs raise.

## Performance

`python benchmarks/bench.py moe_permute_and_pad` and `... moe_unpermute_and_unpad`
on GB300, bf16, DeepSeek V3 671B at EP 64 with NVFP4's padding (128; MXFP8's
32 is within 1%), microseconds, R = 8 x tokens:

| Op | Tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| permute | 4k | 348.1 / 1437.5 | 172.5 / 276.0 | 146.0 / 139.8 |
| permute | 16k | 1165.7 / 3353.0 | 567.8 / 1031.1 | 536.4 / 531.0 |
| permute | 64k | 6945.9 / 12067.6 | 2152.9 / 4076.7 | 2100.7 / 2090.5 |
| permute | 256k | 27585.8 / 45569.0 | 8481.3 / 16264.1 | 8355.6 / 8331.5 |
| unpermute | 4k | 997.9 / 351.2 | 143.9 / 139.8 | 139.8 / 139.8 |
| unpermute | 16k | 3921.0 / 1333.9 | 534.6 / 532.0 | 530.9 / 530.8 |
| unpermute | 64k | 15622.4 / 7838.4 | 2099.4 / 2108.8 | 2090.6 / 2093.0 |
| unpermute | 256k | 62420.7 / 31314.4 | 8358.4 / 8416.0 | 8329.6 / 8342.0 |

Over both layouts at 4k to 256k tokens (8 cases each), triton against
torch.compile: permute forward geomean 0.94x (worst 0.99x), backward 0.51x;
unpermute forward and backward 0.99x and 1.00x (worst 1.00x): the unpermute is
two copies, which torch.compile also runs at the roofline. Against native:
permute 0.36x forward, 0.16x backward; unpermute 0.14x and 0.33x. The forwards
reach 82 to 91% of the DRAM roofline; the backwards read 127 to 137% of
bench.py's estimate, which counts more traffic than they move.

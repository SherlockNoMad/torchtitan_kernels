# kernels/triton/fp32_to_bf16_split

The `triton` backend of
[`interfaces.fp32_to_bf16_split`](../../../interfaces/fp32_to_bf16_split.py):
a hand-written Triton kernel (`kernels.py`) that splits fp32 `x_TO` into 2 or 3
bf16 pieces that sum back to it and writes them concatenated along rows
(`dim = 0`, `[P T, O]`, an LM head's) or columns (`dim = 1`, `[T, P O]`, a
router's). Forward only: the op runs in `HiMidLoLinear`'s backward, on a
gradient that takes no gradient itself.

The `inductor_triton` backend already runs one kernel per call, at the memory
roofline for large inputs. What it costs is host time: its launch, through the
frozen region's dispatch, takes ~35 us per call, more than compile's ~32 and
ten times the kernel's 2-3 us at RL's token counts. This backend launches the
same work in ~15 us.

The kernel:
- one launch per call, in the configs Inductor tunes for each (pieces, dim)
  (`_CONFIGS`): a router's rows (3 pieces, up to O tokens) 256 elements per
  program with 2 warps, an LM head's rows 512 with 1 warp, a router's columns
  tiles of 2048 elements (32 rows by 64 columns) with 2 warps, an LM head's
  columns 32 by 128 with 8 warps. A router's columns take tiles of 512
  elements below 256k elements and 1024 below 768k (`_column_block`): at RL's
  token counts the 2048-element tiles left most SMs idle (O = 64 at 256
  tokens: 8 programs), 0.1-0.25 us more per launch;
- `dim = 0`: each piece has x's layout, so a program takes consecutive
  elements of x (flat); `dim = 1`: tiles of O rounded up to a power of 2
  columns (at most 64 or 128, the columns past O masked), the column tiles
  fastest in the grid;
- T O (`dim = 0`) or O (`dim = 1`) enters as a count of VEC-element vectors:
  VEC = 1 if the count is a multiple of 16, which Triton specializes on, else
  its largest power-of-2 factor up to 8. T itself isn't specialized (no
  recompile per token count), and with O a multiple of 8 (every model's)
  every load is a 16-byte vector at any T. Inductor's kernels specialize on T
  O: when it isn't a multiple of 16 (the TP8 LM head, O = 25256, at an odd
  token count) they run scalar, 3.4x this kernel's time at 255 tokens;
- the arithmetic is native's as written, bf16 -> fp32 by a 16-bit shift, with
  the widened pieces stored, each exactly a bf16, so the store's rounding
  keeps its bits. Written this way the compiler converts two values per
  instruction (`F2FP.BF16.F32.PACK_AB`); with direct casts to bf16 each launch
  took 0.1-0.25 us more (CUPTI);
- offsets are int64, so any size runs (int32 offsets measured no faster);
- after its first call with a given specialization (x's 16-byte alignment,
  the vector count's Triton flags and the constants) it launches as the
  compiled kernel, without `JITFunction.run`'s per-call specialization (about
  20 us less host time), and calls the kernel directly rather than through
  the custom op when nothing traces it (`plain_eager`).

## Inputs

A contiguous fp32 CUDA `x_TO` `[T, O]` of any T and O (an empty one included),
`num_pieces` 2 or 3 and `dim` 0 or 1. `kernels.covers` checks them; the
interface raises `ValueError` for other inputs (other dtypes, strides, piece
counts or dims) and for an `x_TO` that requires grad with grad enabled, whose
gradient would be lost. An x that isn't 16-byte aligned runs without vectors.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | each output element is computed alone, no atomics |
| Bitwise with native | yes | native's ops in its order, each subtraction rounded once in fp32 (no fma), each cast to bf16 rounding to nearest even |
| Batch invariant | yes | elementwise: each element is computed alone |

Per element, with `w(b)` the exact bf16 -> fp32 widening (native's 16-bit
shift):

    hi  = bf16(x)
    mid = bf16(x - w(hi))
    lo  = bf16((x - w(hi)) - w(mid))      (3 pieces)

NaN and Inf propagate as in native: every cast is `cvt.rn.bf16.f32`, as
ATen's CUDA cast.

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. Nothing checks the target at run time.

Verified on that target against native, every bit compared: 1128 runs, none
differing, over every model's O (32 to 896, 25256, 50512 and 202048) and O =
1, 3 and 4100 at 1, 2, 16, 129, 1000, 4096 and 65536 tokens (up to 2^28
elements), both dims and 2 and 3 pieces, each with the recipe's inputs,
random fp32 bit patterns (NaN payloads, Inf, subnormals) and +-0, +-Inf, NaN,
subnormals and +-3.4e38 alone; and misaligned x (4-byte aligned).
`tests/test_fp32_to_bf16_split.py` checks the claims at every model's dims,
and random bit patterns and special values at odd sizes, a misaligned x and
outputs past 2^31 elements (dim 0 and dim 1).

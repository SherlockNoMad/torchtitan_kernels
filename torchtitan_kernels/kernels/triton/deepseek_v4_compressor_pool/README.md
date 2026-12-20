# kernels/triton/deepseek_v4_compressor_pool

The `triton` backend of
[`interfaces.deepseek_v4_compressor_pool`](../../../interfaces/deepseek_v4_compressor_pool.py):
hand-written Triton kernels (`kernels.py`) for DeepSeek-V4's compressor
pooling (softmax-weighted sum of each group slot's candidates, RMSNorm,
complex RoPE), run as custom ops by a `TritonOp` (`__init__.py`).

## What native runs

Native is about 25 kernels forward and 50 backward. Per slot and channel,
the ones whose order matters:

- the softmax over the J candidates (J = 8 with overlap, R = 128 without):
  ATen's spatial softmax, one thread per channel walking the candidates: the
  max from `lowest`, the sum of `expf(x - m)` in candidate order from +0,
  then `expf(x - m) / s`;
- `sum_j kv_j * p_j` (each product rounded): ATen's sum over dim 1 of
  `[G, J, D]`. For J = 8 each thread keeps 4 accumulators (rows `i`,
  `i + 4`) and adds them `((a0 + a1) + a2) + a3`; for J = 128 the block's
  4 warps split the rows (warp `w`'s accumulator `i` takes rows
  `w + 4 i + 16 k`) and their sums combine `(w0 + w2) + (w1 + w3)`;
- torch's fused RMSNorm (`torch._native`'s CuTe-DSL kernel) on the bf16
  rows, forward and backward, weight gradient included, in the orders
  `rmsnorm_order` gives;
- the RoPE multiply, `(fma(a, c, -(b * d)), fma(b, c, a * d))`, and in
  backward the same by the conjugate;
- the softmax backward: `t = g * p`, `S` the sum of `t` in candidate order
  from +0, `g_x = fma(-p, S, t)`;
- `ape`'s gradient: ATen's sum over dim 0 of the gathered score gradient
  `[G, R * C]` (`column_sum_order`);
- the gather's backward (`index_put` with accumulate, sorted): each token's
  gradient is the sum from +0 of the gradients of the slot rows that read
  it, in slot order. The groups don't share tokens, but the unused slots
  past the last group start at 0 and read tokens `[0, R)` again.

## Kernels

Forward (one launch with overlap, two without):

- `_forward_overlap_kernel` (R = 4): one slot per program, all D channels:
  the 8 candidates, the softmax, the pooled sum, the norm and the RoPE.
  Writes the output, and the bf16 pooled rows and rstd for the backward.
- `_pool_chunked_kernel` + `_norm_kernel` (R = 128): the pooled rows per
  (slot, 64 channels), 16 candidates at a time, then the norm and RoPE per
  block of rows. It also saves the softmax's max and sum (fp32 `[G, D]`, 32
  bytes per token), so the backward skips their two passes over the
  candidates.

Backward:

- `_norm_backward_kernel`: the fused RMSNorm backward's persistent grid
  (`weight_grad_programs`), with the RoPE's backward before it: the norm
  input's gradient (bf16) and the weight gradient's per-program partials,
  which `reduce_rows_kernel` sums.
- `_pool_backward_overlap_kernel` / `_pool_backward_chunked_kernel`: per
  (slot, channels), the softmax and pooling backward (for R = 128, two
  passes: the first sums S and parks `p` where score's gradient goes, the
  second reads it back); each gathered row's
  gradient goes to its token's gradient (`0 + g`, as `index_put` adds onto
  zeros), or, below token R, to a scratch row of its slot. These programs
  also write the zeros of the tokens no group reads.
- `_ape_kernel` (+ `column_sum_final_kernel` when ATen splits the slots
  over several CTAs): `ape`'s gradient in `column_sum_order`, reading the
  gathered score gradient back from the token gradients and scratch rows.
- `_fixup_kernel`: tokens below R, the sum from +0 of the scratch rows in
  slot order: slot 0's if it covers the token, then every slot from the
  first unused one. Its zeros keep their signs as native's do: an
  accumulator that starts at +0 never becomes -0.

The R = 128 kernels load 16 candidates at a time as `[channels, 16]`, so
each thread holds whole rows of candidates and the in-order sums split
them in registers. Every launch turns off fp fusion and denormal flushing,
and indexes with int64.

## Inputs

`covers` takes contiguous CUDA tensors: fp32 kv and score `[L, C]` and ape
`[R, C]`, with R = 4 and overlap (C = 2D) or R = 128 without (C = D),
L >= R, D of 128 or 512, int64 positions `[L]`, int32 `start_G` and bool
`first_G` `[G]` with G >= 1, a bf16 norm weight `[D]`, dtype bf16,
rope_head_dim 64 and a complex64 cache `[P, 32]` without a gradient: every
call site in `MODEL_DIMS`. Other inputs raise `ValueError`. The slots must
be torchtitan's geometry (`build_attention_metadata`): the groups don't
overlap, and every slot past the last group starts at 0; nothing checks
it at run time.

## Numerics

| Backend | Deterministic | Bitwise | Batch invariant |
|---|---|---|---|
| `triton` | yes | yes | yes |

Bitwise with native, output and all four gradients, on the validated
target: GB300 (sm_103, 152 SMs), torch 2.17.0.dev20261215+cu132,
nvidia-cutlass-dsl 4.8.1, Triton 3.9.0. Checked at every contract case and
every model's dims at 4096 tokens, at 16k tokens, with no group at all,
with slot 0 starting below R, with zero gradients on the unused slots (the
model's case), with -0 gradients, and with a gradient that isn't
contiguous.

## Performance

`benchmarks/bench.py deepseek_v4_compressor_pool` on GB300, 4k to 256k
tokens, every call site: see the PR.

# kernels/inductor_triton/offset_rmsnorm

The `inductor_triton` backend of
[`interfaces.offset_rmsnorm`](../../../interfaces/offset_rmsnorm.py), generated
by `torchtitan_kernels.kernels.inductor_triton.generate` from
`native_offset_rmsnorm` (see `recipe.py`), compiled for `eps=1e-6`, the only
value torchtitan's flavors use. One Triton kernel forward (each row's mean
square, the normalization and the scale). Backward, the specializations with D
pinned run one mix-order reduction kernel (each row's input gradient, and the
weight gradient's partial sums over every 64 rows), the wrapper's eager sum
of those partials, and a cast to bf16; the ones with D symbolic run three
kernels (the weight gradient's partial sums over chunks of rows, their sum,
and each row's input gradient). With D pinned, the mix-order kernel holds each
row whole in registers, and so does the forward up to D=1024 (it loops over D
above). Every launch config is tuned among those that add in Inductor's order
(the mix-order kernel keeps its rows per split). The recipe uses
`strict_pointwise` and mix-order reduction in non-strict mode (which fuses at
any size; otherwise Inductor guards the row count to decide it). It doesn't
use 2D tiling, which would keep the strided query layouts' row reductions
looped.

## Specializations

Per input layout, one specialization for each D the models use, compiled with
D static (the row reductions of `[T, H, 256]` and `[T, 128]` stay in
registers), and one with every dim symbolic for any other D. Every other dim
is symbolic, except a single head (TP's k_norm), which Dynamo compiles static.
Each D that reaches 2^31 elements at 1M tokens has an int64-indexed copy with
D pinned too, compiled where its input reaches 2^31 elements.

The pinned specializations compile at 4096 tokens. The recipe sets Inductor's
`deterministic` mode, so each reduction's tile is picked by rule from the
size hints rather than by timing candidates at compile: a specialization and
its int64 copy must sum a row in the same order (a token's results must not
change when a batch grows into the copy;
`test_batch_invariant_across_specializations` checks it), and timed picks flip
between compiles and hints (`bf16_flat_8192` and its copy once differed). The
backward's mix-order reduction sums 64 rows per program in every
specialization (`triton.mix_order_reduction_split_size`), not the split
Inductor would take from the hint: 128 at an int64 copy's hint, where the
kernel's tile at D = 5120 and 8192 runs out of shared memory and falls back
to a 1-warp config 20-100x slower.

| Name | `x_TD` | Used by |
|---|---|---|
| `bf16_flat_{128,1024,2048,2560,3072,4096,5120,8192}`, `bf16_flat` (any D), `bf16_flat_{2048,2560,3072,4096,5120,8192}_int64_indexing` | `[T, D]` contiguous | decoder norms, the QSA indexer's keys (D=128) |
| `bf16_heads_256` (+ `_int64_indexing`), `bf16_heads` (any D) | `[T, H, D]` contiguous | k_norm, Qwen4's q_norm |
| `bf16_one_head_256` | `[T, 1, 256]` | k_norm under TP (one KV head per rank) |
| `bf16_gated_query_256` (+ `_int64_indexing`), `bf16_gated_query` (any D) | the query half of `[T, H, 2D]` | Qwen3.5/3.6/3.8 q_norm |
| `bf16_indexer_query_128`, `bf16_indexer_query` (any D) | the query columns of `[T, (H + 1) D]`, as `[T, H, D]` | the QSA indexer's queries |

`weight_D` is a contiguous `[D]`. Other dtypes, layouts or `eps`, sizes below
2 (other than one head), and 2^31 elements or more outside the int64-indexed
copies raise `ValueError`.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch configs, no atomics; the eager sum of the mix-order kernel's partials is deterministic for a given shape |
| Bitwise with native | no | the mean over D and the weight gradient's sum over rows add in Inductor's order, not eager's: outputs or gradients differ at most of `recipe.py`'s `VERIFY_CASES` |
| Batch invariant | yes, within a specialization | each row's output and input gradient come from that row alone, with launch configs that don't depend on the row count (native's eager reduction schedule does); the weight gradient sums over rows and isn't covered. A dense copy of a strided query runs another specialization, whose tuned configs can add in another order |

`generate` checks the frozen kernels bitwise against Inductor's compiled
reference. `tests/test_offset_rmsnorm.py` checks each property on the target
in `manifest.json`, the int64-indexed dispatch at 1M tokens, and that outputs
and gradients match native to bf16 rounding.

## Performance

`python benchmarks/bench.py offset_rmsnorm` measures `native`, `torch.compile`
and this kernel at every model's case.

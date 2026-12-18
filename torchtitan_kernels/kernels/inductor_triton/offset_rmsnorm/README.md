# kernels/inductor_triton/offset_rmsnorm

The `inductor_triton` backend of
[`interfaces.offset_rmsnorm`](../../../interfaces/offset_rmsnorm.py), generated
by `torchtitan_kernels.kernels.inductor_triton.generate` from
`native_offset_rmsnorm_with_rsqrt` (see `recipe.py`), compiled for `eps=1e-6`,
the only value torchtitan's flavors use. One Triton kernel forward (each row's
mean square, the normalization and the scale; it also writes each row's rsqrt)
and one backward (each row's input gradient). Both loop over the row and add
it in the order ATen's CUDA reduction does at 16 rows or more
(`REDUCTION_ORDER = "aten"`): ATen's launch layout (32 lanes per row, one warp;
512 lanes, 16 warps, at D = 8192), each lane's 4 accumulators added in a chain,
the mean multiplied by fl(1/D). The tuner varies only what keeps that order:
rows per program, the epilogue loop's block, and the reduction loop's unroll.

The weight gradient (a sum over rows) stays native: the interface computes it
from the input and the rows' rsqrt with eager ops, since ATen picks its order
from the row count and the GPU's SM count.

## Specializations

Per input layout, one specialization for each D the models use, compiled with
D static. Every other dim is symbolic, except a single head (TP's k_norm),
which Dynamo compiles static. Each D that reaches 2^31 elements at 1M tokens
has an int64-indexed copy with D pinned too, compiled where its input reaches
2^31 elements. Every specialization runs 16 rows or more (`T >= 16`).

| Name | `x_TD` | Used by |
|---|---|---|
| `bf16_flat_{128,1024,2048,2560,3072,4096,5120,8192}`, `bf16_flat_{2048,2560,3072,4096,5120,8192}_int64_indexing` | `[T, D]` contiguous | decoder norms, the QSA indexer's keys (D=128) |
| `bf16_heads_256` (+ `_int64_indexing`) | `[T, H, D]` contiguous | k_norm, Qwen4's q_norm |
| `bf16_one_head_256` | `[T, 1, 256]` | k_norm under TP (one KV head per rank) |
| `bf16_gated_query_256` (+ `_int64_indexing`) | the query half of `[T, H, 2D]` | Qwen3.5/3.6/3.8 q_norm |
| `bf16_indexer_query_128` | the query columns of `[T, (H + 1) D]`, as `[T, H, D]` | the QSA indexer's queries |

`weight_D` is a contiguous `[D]`. Fewer than 16 tokens, other dtypes, layouts,
D or `eps` run native (bitwise the same).

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch configs, no atomics |
| Bitwise with native | yes | each row adds in ATen's order; the weight gradient and uncovered inputs run native |
| Batch invariant | no | as native: ATen's schedule changes with the row count (below 16 rows here), and the frozen kernels match it |

`generate` checks the frozen kernels bitwise against native on three draws per
specialization and at `recipe.py`'s `VERIFY_CASES`.
`tests/test_offset_rmsnorm.py` checks each property on the target in
`manifest.json`, and the int64-indexed dispatch at 1M tokens.

## Performance

`python benchmarks/bench.py offset_rmsnorm` measures `native`, `torch.compile`
and this kernel at every model's case.

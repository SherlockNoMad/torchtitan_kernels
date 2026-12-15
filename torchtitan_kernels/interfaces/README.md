# Interfaces

One module per op. Each defines:

- `Backend` -- the backends that implement the op; `native` (eager PyTorch) is
  always one, and is the reference;
- `native_<op>` -- the reference implementation, the same ops as the
  torchtitan function it overrides, so the same bits;
- `get_numerics(backend)` -- the [`Numerics`](numerics.py) each backend
  declares: `is_deterministic`, `is_bitwise` (with native), and
  `is_batch_invariant`. The op's tests check every claim;
- `<op>(..., backend=...)` -- runs forward and backward on that backend. It
  raises `ValueError` for an unknown backend, for a mode the backend doesn't
  support (deterministic, batch invariant), and for inputs the backend doesn't
  support. It never falls back to another backend. `native` runs in every
  mode: it is torchtitan's own eager code.

An op starts with `native` only: its interface and tests come first, and
generated or hand-written backends are added to it later.

## Ops

### `attn_output_gate`

`(out_THV * sigmoid(gate_THV))` flattened to `[T, H * V]`, forward and backward.
Implements torchtitan's `qwen3_5_attn_output_gate` kernel override
(`Qwen35Attention._apply_output_gate`; Qwen3.5/3.6/3.8 and Qwen3.8 Flash Next).

```python
from torchtitan_kernels.interfaces.attn_output_gate import attn_output_gate

out_TD = attn_output_gate(out_THV, gate_THV)                    # inductor_triton
fast_TD = attn_output_gate(out_THV, gate_THV, backend="cute")  # same bits
ref_TD = attn_output_gate(out_THV, gate_THV, backend="native")  # same bits
```

```bash
--override qwen3_5_attn_output_gate:torchtitan_kernels.interfaces.attn_output_gate.attn_output_gate
```

| Backend | Deterministic | Bitwise with native | Batch invariant | Inputs |
|---|---|---|---|---|
| `native` | yes | -- | yes | any |
| `inductor_triton` (default) | yes | yes | yes | bf16, any `T, H >= 2`, any head dim and gate head stride ([details](../kernels/inductor_triton/attn_output_gate/README.md#specializations)) |
| `cute` (`pip install torchtitan-kernels[cute]`) | yes | yes | yes | bf16, any `T, H >= 1`, head dim a multiple of 8, any gate head stride ([details](../kernels/cute/attn_output_gate/README.md#inputs)) |

**Location:** `torchtitan_kernels/interfaces/attn_output_gate.py`

### `attn_output_gate_flat`

`out_THV.flatten(-2) * sigmoid(gate_TD)`, `[T, H * V]`, forward and backward:
the attention output gate with a dense (not per-head) gate. Copies torchtitan's
`attn_output_gate` region in Kimi K3 (`KimiMLAAttention._apply_output_gate`).

```python
from torchtitan_kernels.interfaces.attn_output_gate_flat import attn_output_gate_flat

out_TD = attn_output_gate_flat(out_THV, gate_TD)
```

| Backend | Deterministic | Bitwise with native | Batch invariant | Inputs |
|---|---|---|---|---|
| `native` | yes | -- | yes | any |
| `inductor_triton` (default) | yes | yes | yes | bf16, any `T, H >= 2` and head dim; `out_THV` token-major or head-major ([details](../kernels/inductor_triton/attn_output_gate_flat/README.md#specializations)) |

**Location:** `torchtitan_kernels/interfaces/attn_output_gate_flat.py`

### `mask_padded_routes`

`(ids.masked_fill(mask, -1), scores.masked_fill(mask, 0.0))` with the padding
mask broadcast over top-k, forward and backward (the ids take no gradient).
Copies torchtitan's `dist_moe_padded_route_mask` region
(`dist_moe.routed_experts._mask_padded_routes`).

```python
from torchtitan_kernels.interfaces.mask_padded_routes import mask_padded_routes

ids_TK, scores_TK = mask_padded_routes(topk_expert_ids_TK, topk_scores_TK, padding_mask_T)
```

| Backend | Deterministic | Bitwise with native | Batch invariant | Inputs |
|---|---|---|---|---|
| `native` | yes | -- | yes | any |
| `inductor_triton` (default) | yes | yes | yes | int64 ids, fp32 or bf16 scores, bool mask, any `T >= 2` and top-k ([details](../kernels/inductor_triton/mask_padded_routes/README.md#specializations)) |

**Location:** `torchtitan_kernels/interfaces/mask_padded_routes.py`

### `gated_residual_mix_activation`

`silu(down_TR / num_streams)`, forward and backward. Copies torchtitan's
`gated_residual` region in Qwen3.8 Flash Next (`GatedResidual.mix_activation`).

```python
from torchtitan_kernels.interfaces.gated_residual_mix_activation import gated_residual_mix_activation

mix_TR = gated_residual_mix_activation(down_TR, num_streams)
```

| Backend | Deterministic | Bitwise with native | Batch invariant | Inputs |
|---|---|---|---|---|
| `native` | yes | -- | yes | any |
| `inductor_triton` (default) | yes | yes | yes | bf16 `[T, R]` contiguous, any `T, R >= 2`, `num_streams == 4` ([details](../kernels/inductor_triton/gated_residual_mix_activation/README.md#specializations)) |

**Location:** `torchtitan_kernels/interfaces/gated_residual_mix_activation.py`

### `gated_residual_write_gates`

`2 * sigmoid(inject_TS / num_streams)`, forward and backward. Copies
torchtitan's `gated_residual` region in Qwen3.8 Flash Next
(`GatedResidual.write_gates`).

```python
from torchtitan_kernels.interfaces.gated_residual_write_gates import gated_residual_write_gates

write_TS = gated_residual_write_gates(inject_TS, num_streams)
```

| Backend | Deterministic | Bitwise with native | Batch invariant | Inputs |
|---|---|---|---|---|
| `native` | yes | -- | yes | any |
| `inductor_triton` (default) | yes | yes | yes | bf16 `[T, S]` contiguous, any `T, S >= 2`, `num_streams == 4` ([details](../kernels/inductor_triton/gated_residual_write_gates/README.md#specializations)) |

**Location:** `torchtitan_kernels/interfaces/gated_residual_write_gates.py`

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
  support. It never falls back to another backend.

## Ops

### `attn_output_gate`

`(out_THV * sigmoid(gate_THV))` flattened to `[T, H * V]`, forward and backward.
Implements torchtitan's `qwen3_5_attn_output_gate` kernel override
(`Qwen35Attention._apply_output_gate`; Qwen3.5/3.6/3.8 and Qwen3.8 Flash Next).

```python
from torchtitan_kernels.interfaces.attn_output_gate import attn_output_gate

out_TD = attn_output_gate(out_THV, gate_THV)                    # inductor_triton
ref_TD = attn_output_gate(out_THV, gate_THV, backend="native")  # same bits
```

```bash
--override qwen3_5_attn_output_gate:torchtitan_kernels.interfaces.attn_output_gate.attn_output_gate
```

| Backend | Deterministic | Bitwise with native | Batch invariant | Inputs |
|---|---|---|---|---|
| `native` | yes | -- | yes | any |
| `inductor_triton` (default) | yes | yes | yes | bf16, any `T, H >= 2`, any head dim and gate head stride ([details](../kernels/inductor_triton/attn_output_gate/README.md#specializations)) |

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

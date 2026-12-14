# gpu.swiglu

SwiGLU forward and backward, `silu(gate) * up` over `gate_up [T, 2, F]`, for
torchtitan's `fused_binary_activation` kernel override
(`BinaryActivationFn.__call__`, the gated activation in every dense
feed-forward).

```bash
--override fused_binary_activation:torchtitan_kernels.gpu.swiglu.swiglu
```

Frozen from torchtitan's `fused_binary_activation` `local_compile` region by
`tools/dump_local_compile.py`: Inductor's two Triton kernels (forward, and a
backward that writes the gate and up gradients into one `[T, 2, F]` buffer),
each launched with `XBLOCK=1024, num_warps=4, num_stages=1`.

## Specializations

| Name | `gate_up` | Use |
|---|---|---|
| `t16384_f768_bf16` | `[16384, 2, 768]` bf16 | llama3 debugmodel, one GPU |
| `t8192_f768_bf16` | `[8192, 2, 768]` bf16 | batch-invariance test |
| `t8192_f14336_bf16` | `[8192, 2, 14336]` bf16 | Llama 3 8B FFN, 8192 tokens |

Other shapes raise `ValueError`; add them to `dump.py` and regenerate.

## Numerics

- Bitwise identical (outputs and input gradients) to torchtitan's compiled
  `fused_binary_activation` region at each specialization, on the target in
  `manifest.json` (GB300, sm_103, Triton 3.8.0).
- Deterministic and batch invariant (elementwise, fixed launch configs).
- `SwiGLU` only: other activations that share the override point, such as
  `LimitedSwiGLU`, raise `ValueError`.

`tests/gpu/test_swiglu.py` checks each of these.

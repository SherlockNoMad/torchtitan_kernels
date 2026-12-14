# gpu.inductor.swiglu

SwiGLU forward and backward, `silu(gate) * up` over `gate_up [T, 2, F]`, for
torchtitan's `fused_binary_activation` kernel override
(`BinaryActivationFn.__call__`, the gated activation in every dense
feed-forward).

```bash
--override fused_binary_activation:torchtitan_kernels.gpu.inductor.swiglu.swiglu
```

Frozen from torchtitan's `fused_binary_activation` `local_compile` region by
`dump_local_compile` (the Inductor backend's generator), compiled with Inductor's `strict_pointwise` so it
rounds and computes as CUDA eager does: Inductor's two Triton kernels (forward,
and a backward that writes the gate and up gradients into one `[T, 2, F]`
buffer), each launched with `XBLOCK=1024, num_warps=4, num_stages=1`.

## Specializations

| Name | `gate_up` | Use |
|---|---|---|
| `t16384_f768_bf16` | `[16384, 2, 768]` bf16 | llama3 debugmodel, one GPU |
| `t8192_f768_bf16` | `[8192, 2, 768]` bf16 | batch-invariance test |
| `t8192_f14336_bf16` | `[8192, 2, 14336]` bf16 | Llama 3 8B FFN, 8192 tokens |

Other shapes raise `ValueError`; add them to `dump.py` and regenerate.

## Numerics

`NUMERICS = Numerics(is_deterministic=True, is_bitwise=True, is_batch_invariant=True)`:

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch configs, no atomics |
| Bitwise with eager | yes, outputs and gradients | `strict_pointwise`: bf16 rounding between ops, accurate `exp` and division, as eager |
| Batch invariant | yes | elementwise: each token is computed alone |

Each holds at every specialization on the target in `manifest.json` (GB300,
sm_103, Triton 3.8.0) and is checked by `tests/gpu/inductor/test_swiglu.py`. Without
`strict_pointwise` (torchtitan's default `local_compile` region), ~27% of bf16
outputs and gradients differ from eager by one rounding step.

`SwiGLU` only: other activations that share the override point, such as
`LimitedSwiGLU`, raise `ValueError`.

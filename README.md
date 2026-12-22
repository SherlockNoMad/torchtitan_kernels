# torchtitan_kernels

Opt-in kernels for [torchtitan](https://github.com/pytorch/torchtitan).
torchtitan marks a function that a kernel may replace with
`@kernel_override("name")`. You map the name to an op from this repo, and
training runs the op instead, forward and backward. Nothing here runs unless
asked for.

- **Ops**, each with an eager native reference that matches torchtitan
  bit for bit. They're listed in
  [`interfaces/README.md`](torchtitan_kernels/interfaces/README.md#ops), with
  the torchtitan region each one copies and its numerics.
- **Two kernel backends:**
  - [`inductor_triton`](torchtitan_kernels/kernels/inductor_triton/README.md)
    Inductor's Triton kernels, generated ahead of time and frozen;
  - `triton`: hand-written Triton kernels.
- **Ops wired into torchtitan so far:**
- **Ops wired into torchtitan:**
- **Ops for torchtitan's `@kernel_override` points:**
- **Ops wired into torchtitan so far:**
- **Ops for torchtitan's `@kernel_override` points:**
- **Ops wired into torchtitan:**
- **Ops wired into torchtitan so far:**
- **Ops wired into torchtitan:**
- **Ops for torchtitan's `@kernel_override` points:**
- **Ops wired into torchtitan so far:**
- **Ops wired into torchtitan:**
- **Ops for torchtitan's `@kernel_override` points:**
- **Ops wired into torchtitan so far:**
- **Ops wired into torchtitan's `@kernel_override` points:**

| Op | Replaces (`@kernel_override` name) | Backends (default first) |
|---|---|---|
| [`attn_output_gate`](torchtitan_kernels/interfaces/attn_output_gate.py) | `qwen3_5_attn_output_gate` (`Qwen35Attention._apply_output_gate`) | `inductor_triton`, `native` |
| [`flux_qkv_split_qk_norm`](torchtitan_kernels/interfaces/flux_qkv_split_qk_norm.py) | `flux_qkv_split_qk_norm` (Flux's `_split_qkv_and_qk_norm`, SherlockNoMad/torchtitan#30) | `triton`, `native` |
| [`mxfp8_linear_quantize_1x32`](torchtitan_kernels/interfaces/mxfp8_linear_quantize_1x32.py) | `mxfp8_linear_quantize_1x32` (`mxfp8.linear._quantize_mxfp8_1x32`) | `triton`, `native` |
| [`flux_cat_attn_gelu`](torchtitan_kernels/interfaces/flux_cat_attn_gelu.py) | `flux_cat_attn_gelu` (Flux's `_cat_attn_and_gelu`, SherlockNoMad/torchtitan#26) | `inductor_triton`, `native` |
| [`moe_router_topk`](torchtitan_kernels/interfaces/moe_router_topk.py) | `moe_router_topk` (`_topk_experts`) | `triton`, `native` |
| [`moe_permute_and_pad`](torchtitan_kernels/interfaces/moe_permute_and_pad.py) | `moe_permute_and_pad` (`_permute_and_pad`) | `triton`, `native` |
| [`moe_unpermute_and_unpad`](torchtitan_kernels/interfaces/moe_unpermute_and_unpad.py) | `moe_unpermute_and_unpad` (`_unpermute_and_unpad`) | `triton`, `native` |
| [`flux_apply_rope`](torchtitan_kernels/interfaces/flux_apply_rope.py) | `flux_apply_rope` (Flux's `apply_rope`, SherlockNoMad/torchtitan#25) | `triton`, `inductor_triton`, `native` |
| [`moe_weighted_gather_sum`](torchtitan_kernels/interfaces/moe_weighted_gather_sum.py) | `moe_weighted_gather_sum` (`token_dispatcher._weighted_gather_sum`) | `triton`, `native` |
| [`deepseek_v3_group_limited_topk`](torchtitan_kernels/interfaces/deepseek_v3_group_limited_topk.py) | `deepseek_v3_group_limited_topk` (`_group_limited_topk`) | `triton`, `native` |
| [`scatter_vision_embeds`](torchtitan_kernels/interfaces/scatter_vision_embeds.py) | `scatter_vision_embeds` (`multimodal.scatter_vision_embeds`) | `triton`, `native` |
| [`deepseek_v4_hc_split_sinkhorn`](torchtitan_kernels/interfaces/deepseek_v4_hc_split_sinkhorn.py) | `deepseek_v4_hc_split_sinkhorn` (`deepseek_v4.mhc._hc_split_sinkhorn`) | `triton`, `native` |
| [`deepseek_v4_hc_pre_reduce`](torchtitan_kernels/interfaces/deepseek_v4_hc_pre_reduce.py) | `deepseek_v4_hc_pre_reduce` (`deepseek_v4.mhc._hc_pre_reduce`) | `triton`, `native` |
| [`moe_sort_routes_by_expert`](torchtitan_kernels/interfaces/moe_sort_routes_by_expert.py) | `moe_sort_routes_by_expert` (`_sort_routes_by_expert`) | `triton`, `native` |
| [`deepseek_v4_hc_post`](torchtitan_kernels/interfaces/deepseek_v4_hc_post.py) | `deepseek_v4_hc_post` (`deepseek_v4.mhc._hc_post`) | `triton`, `native` |
| [`deepseek_v4_q_rms_rescale`](torchtitan_kernels/interfaces/deepseek_v4_q_rms_rescale.py) | `deepseek_v4_q_rms_rescale` (`deepseek_v4.attention._q_rms_rescale`) | `triton`, `native` |
| [`inkling2_l2_clip`](torchtitan_kernels/interfaces/inkling2_l2_clip.py) | `inkling2_l2_clip` (`inkling2.attention._clip`, SherlockNoMad/torchtitan#11) | `triton`, `native` |
| [`flux_gated_residual`](torchtitan_kernels/interfaces/flux_gated_residual.py) | `flux_gated_residual` (Flux's `_gated_residual`, SherlockNoMad/torchtitan#29) | `triton`, `native` |
| [`layer_norm`](torchtitan_kernels/interfaces/layer_norm.py) | `layer_norm` (`models.common.nn_modules._layer_norm`, SherlockNoMad/torchtitan#33) | `triton`, `native` |
| [`flux_adaln_modulate`](torchtitan_kernels/interfaces/flux_adaln_modulate.py) | `flux_adaln_modulate` (`flux.layers._adaln_modulate`, SherlockNoMad/torchtitan#27) | `triton`, `native` |
| [`inkling2_message_gate_input`](torchtitan_kernels/interfaces/inkling2_message_gate_input.py) | `inkling2_message_gate_input` (`inkling2.model._message_gate_input`, SherlockNoMad/torchtitan#18) | `triton`, `native` |
| [`gpt_oss_expand_grouped_bias`](torchtitan_kernels/interfaces/gpt_oss_expand_grouped_bias.py) | `gpt_oss_expand_grouped_bias` (`GptOssGroupedLinear._expand_grouped_bias`, SherlockNoMad/torchtitan#23) | `triton`, `native` |
| [`inkling2_dynamic_convolution`](torchtitan_kernels/interfaces/inkling2_dynamic_convolution.py) | `inkling2_dynamic_convolution` (`inkling2.attention._local_dynamic_convolution`, SherlockNoMad/torchtitan#24) | `triton`, `native` |
| [`inkling2_short_convolution`](torchtitan_kernels/interfaces/inkling2_short_convolution.py) | `inkling2_short_convolution` (`inkling2.attention._local_short_convolution`, SherlockNoMad/torchtitan#9) | `triton`, `native` |
| [`flux_apply_rope`](torchtitan_kernels/interfaces/flux_apply_rope.py) | `flux_apply_rope` (Flux's `apply_rope`, SherlockNoMad/torchtitan#25) | `inductor_triton`, `native` |
| [`inkling2_message_combine`](torchtitan_kernels/interfaces/inkling2_message_combine.py) | `inkling2_message_combine` (Inkling 2's `_combine_message`, SherlockNoMad/torchtitan#19) | `inductor_triton`, `native` |
| [`inkling2_l2_clip`](torchtitan_kernels/interfaces/inkling2_l2_clip.py) | `inkling2_l2_clip` (`inkling2.attention._clip`, SherlockNoMad/torchtitan#11) | `native` |
| [`inkling2_message_combine`](torchtitan_kernels/interfaces/inkling2_message_combine.py) | `inkling2_message_combine` (Inkling 2's `_combine_message`, SherlockNoMad/torchtitan#19) | `native` |
| [`flux_gated_residual`](torchtitan_kernels/interfaces/flux_gated_residual.py) | `flux_gated_residual` (Flux's `_gated_residual`, SherlockNoMad/torchtitan#29) | `native` |
| [`moe_router_topk`](torchtitan_kernels/interfaces/moe_router_topk.py) | `moe_router_topk` (`_topk_experts`) | `native` |
| [`layer_norm`](torchtitan_kernels/interfaces/layer_norm.py) | `layer_norm` (`models.common.nn_modules._layer_norm`, SherlockNoMad/torchtitan#33) | `native` |
| [`deepseek_v4_compressor_pool`](torchtitan_kernels/interfaces/deepseek_v4_compressor_pool.py) | `deepseek_v4_compressor_pool` (`deepseek_v4.compressor._compress_pool`) | `native` |
| [`moe_unpermute_and_unpad`](torchtitan_kernels/interfaces/moe_unpermute_and_unpad.py) | `moe_unpermute_and_unpad` (`_unpermute_and_unpad`) | `native` |
| [`moe_permute_and_pad`](torchtitan_kernels/interfaces/moe_permute_and_pad.py) | `moe_permute_and_pad` (`_permute_and_pad`) | `native` |
| [`mxfp8_linear_quantize_1x32`](torchtitan_kernels/interfaces/mxfp8_linear_quantize_1x32.py) | `mxfp8_linear_quantize_1x32` (`mxfp8.linear._quantize_mxfp8_1x32`) | `native` |
| [`scatter_vision_embeds`](torchtitan_kernels/interfaces/scatter_vision_embeds.py) | `scatter_vision_embeds` (`multimodal.scatter_vision_embeds`) | `native` |
| [`flux_qkv_split_qk_norm`](torchtitan_kernels/interfaces/flux_qkv_split_qk_norm.py) | `flux_qkv_split_qk_norm` (Flux's `_split_qkv_and_qk_norm`, SherlockNoMad/torchtitan#30) | `native` |
| [`flux_adaln_modulate`](torchtitan_kernels/interfaces/flux_adaln_modulate.py) | `flux_adaln_modulate` (`flux.layers._adaln_modulate`, SherlockNoMad/torchtitan#27) | `native` |
| [`flux_cat_attn_gelu`](torchtitan_kernels/interfaces/flux_cat_attn_gelu.py) | `flux_cat_attn_gelu` (Flux's `_cat_attn_and_gelu`, SherlockNoMad/torchtitan#26) | `native` |
| [`deepseek_v3_group_limited_topk`](torchtitan_kernels/interfaces/deepseek_v3_group_limited_topk.py) | `deepseek_v3_group_limited_topk` (`_group_limited_topk`) | `native` |
| [`inkling2_message_gate_input`](torchtitan_kernels/interfaces/inkling2_message_gate_input.py) | `inkling2_message_gate_input` (`inkling2.model._message_gate_input`, SherlockNoMad/torchtitan#18) | `native` |
| [`gpt_oss_expand_grouped_bias`](torchtitan_kernels/interfaces/gpt_oss_expand_grouped_bias.py) | `gpt_oss_expand_grouped_bias` (`GptOssGroupedLinear._expand_grouped_bias`, SherlockNoMad/torchtitan#23) | `native` |
| [`moe_weighted_gather_sum`](torchtitan_kernels/interfaces/moe_weighted_gather_sum.py) | `moe_weighted_gather_sum` (`token_dispatcher._weighted_gather_sum`) | `native` |
| [`flux_apply_rope`](torchtitan_kernels/interfaces/flux_apply_rope.py) | `flux_apply_rope` (Flux's `apply_rope`, SherlockNoMad/torchtitan#25) | `native` |
| [`deepseek_v4_hc_split_sinkhorn`](torchtitan_kernels/interfaces/deepseek_v4_hc_split_sinkhorn.py) | `deepseek_v4_hc_split_sinkhorn` (`deepseek_v4.mhc._hc_split_sinkhorn`) | `native` |
| [`deepseek_v4_hc_pre_reduce`](torchtitan_kernels/interfaces/deepseek_v4_hc_pre_reduce.py) | `deepseek_v4_hc_pre_reduce` (`deepseek_v4.mhc._hc_pre_reduce`) | `native` |
| [`deepseek_v4_hc_post`](torchtitan_kernels/interfaces/deepseek_v4_hc_post.py) | `deepseek_v4_hc_post` (`deepseek_v4.mhc._hc_post`) | `native` |
| [`moe_sort_routes_by_expert`](torchtitan_kernels/interfaces/moe_sort_routes_by_expert.py) | `moe_sort_routes_by_expert` (`_sort_routes_by_expert`) | `native` |
| [`inkling2_dynamic_convolution`](torchtitan_kernels/interfaces/inkling2_dynamic_convolution.py) | `inkling2_dynamic_convolution` (`inkling2.attention._local_dynamic_convolution`, SherlockNoMad/torchtitan#24) | `native` |
| [`inkling2_short_convolution`](torchtitan_kernels/interfaces/inkling2_short_convolution.py) | `inkling2_short_convolution` (`inkling2.attention._local_short_convolution`, SherlockNoMad/torchtitan#9) | `native` |
| [`deepseek_v4_q_rms_rescale`](torchtitan_kernels/interfaces/deepseek_v4_q_rms_rescale.py) | `deepseek_v4_q_rms_rescale` (`deepseek_v4.attention._q_rms_rescale`) | `native` |
| [`complex_vision_rope`](torchtitan_kernels/interfaces/complex_vision_rope.py) | `complex_vision_rope` (`ComplexVisionRoPE.apply_rotary_emb`, SherlockNoMad/torchtitan#39) | `triton`, `inductor_triton`, `native` |
| [`deepseek_v4_hc_pre_mixes`](torchtitan_kernels/interfaces/deepseek_v4_hc_pre_mixes.py) | `deepseek_v4_hc_pre_mixes` (`deepseek_v4.mhc._hc_pre_mixes`, SherlockNoMad/torchtitan#10) | `triton`, `native` |
| [`sparse_indexer_topk_scores`](torchtitan_kernels/interfaces/sparse_indexer_topk_scores.py) | `sparse_indexer_topk_scores` (`deepseek_v4.compressor._sparse_indexer_topk_scores`, SherlockNoMad/torchtitan#35) | `native` |
| [`sparse_indexer_topk_scores`](torchtitan_kernels/interfaces/sparse_indexer_topk_scores.py) | `sparse_indexer_topk_scores` (`deepseek_v4.compressor._sparse_indexer_topk_scores`, SherlockNoMad/torchtitan#35) | `triton`, `native` |
| [`inkling2_rms_norm`](torchtitan_kernels/interfaces/inkling2_rms_norm.py) | `inkling2_rms_norm` (`inkling2.model._rms_norm`, SherlockNoMad/torchtitan#12) | `native` |
| [`inkling2_rms_norm`](torchtitan_kernels/interfaces/inkling2_rms_norm.py) | `inkling2_rms_norm` (`inkling2.model._rms_norm`, SherlockNoMad/torchtitan#12) | `triton`, `native` |
| [`cos_sin_vision_rope`](torchtitan_kernels/interfaces/cos_sin_vision_rope.py) | `cos_sin_vision_rope` (`CosSinVisionRoPE.apply_rotary_emb`, SherlockNoMad/torchtitan#21) | `native` |
| [`cos_sin_vision_rope`](torchtitan_kernels/interfaces/cos_sin_vision_rope.py) | `cos_sin_vision_rope` (`CosSinVisionRoPE.apply_rotary_emb`, SherlockNoMad/torchtitan#21) | `triton`, `native` |

## Use

Requirements:

- torchtitan with `kernel_override`
  ([pytorch/torchtitan#6772](https://github.com/pytorch/torchtitan/pull/6772),
  branch `kernel-override`);
- the PyTorch nightly that each kernel's `manifest.json` records. Kernels are
  generated, and checked bitwise against the native references, with that
  nightly.

```bash
pip install git+https://github.com/SherlockNoMad/torchtitan_kernels

python -m torchtitan.train --module torchtitan_recipes.tests.models.qwen3_5 --config qwen35_debugmodel \
    --override qwen3_5_attn_output_gate:torchtitan_kernels.interfaces.attn_output_gate.attn_output_gate
```

`--override name:module.attribute` is torchtitan's config-override flag;
kernel overrides are the entries with a `name:`. In a Python recipe, set the
same mapping on the config:

```python
config.override.kernels["qwen3_5_attn_output_gate"] = "torchtitan_kernels.interfaces.attn_output_gate.attn_output_gate"
```

The trainer runs training inside `override_kernels(config.override.kernels)`.
Scripts and tests can use the context manager directly, e.g. to A/B a kernel:

```python
from torchtitan.distributed.kernel_override import override_kernels

with override_kernels({"qwen3_5_attn_output_gate": "torchtitan_kernels.interfaces.attn_output_gate.attn_output_gate"}):
    loss = model(tokens).sum()
loss.backward()  # the kernel's backward runs here too: autograd recorded it in forward
```

## What every op guarantees

An op is a callable that takes the overridden function's arguments (including
`self` for methods) and returns its outputs. Every op here:

- **Has a native reference.** `native_<op>` in its interface module is eager
  PyTorch with the same ops as the torchtitan function, so the same bits. Its
  tests check it against torchtitan.
- **Declares each backend's numerics.** `get_numerics(backend)` returns a
  [`Numerics`](torchtitan_kernels/interfaces/numerics.py) record:
  - `is_deterministic`: the same inputs give the same bits, run to run and
    rank to rank;
  - `is_bitwise`: outputs and gradients are bitwise identical to native;
  - `is_batch_invariant`: a token's results don't depend on the rest of the
    batch.

  A backend with several kernels declares what every kernel guarantees, and a
  kernel can declare more. The tests check every claim, and the op raises if
  torchtitan runs in a mode (deterministic, batch invariant) that the chosen
  backend doesn't support.
- **Runs as custom ops.** Non-native backends are `torch.library` custom ops
  with fake implementations, so they work under `torch.compile`, graph
  tracing, fake process groups and CUDA graphs. The backend handles autograd,
  so both forward and backward are replaced.
- **States its target.** A generated kernel's `manifest.json` records the GPU
  and compiler versions its numerics were verified on, and running elsewhere
  raises. A hand-written kernel's README names its target; nothing checks it
  at run time.
- **Fails loudly.** An unknown backend, or inputs the backend doesn't support
  (shape, dtype, layout), raise `ValueError`. It never falls back to another
  backend.

## Backends

A backend is how kernels are made and for which hardware, so new hardware is
a new backend, not a new tree (later: `inductor_helion`, ROCm or TPU
kernels). Each backend owns its runtime and tools and
registers its custom ops in its own namespace (`torchtitan_kernels_<backend>`),
so adding one doesn't touch the others. The op's interface adds it to its
`Backend` enum and numerics table.

- **`inductor_triton`** compiles the native reference with Inductor offline,
  freezes the generated Triton kernels into a standalone module, tunes their
  launch configs on the target GPU, and checks them bitwise. At run time no
  Dynamo or Inductor runs, so the kernels are deterministic, identical on
  every rank and stable across PyTorch upgrades. How it works, and what it
  supports:
  [`kernels/inductor_triton/README.md`](torchtitan_kernels/kernels/inductor_triton/README.md).
- **`triton`** runs hand-written `@triton.jit` kernels. Each op's package
  writes its kernels and their `forward`/`backward` launchers, and `TritonOp`
  (`kernels/triton/runtime.py`) registers them as custom ops with autograd.

## Layout

```
torchtitan_kernels/
  interfaces/
    numerics.py               Numerics: what each backend declares
    attn_output_gate.py       one op: Backend, native_attn_output_gate,
                              get_numerics, attn_output_gate(..., backend=)
    README.md                 the ops and their backends
  kernels/
    custom_ops.py             how every backend registers its custom ops
    inductor_triton/          backend: Inductor's Triton kernels, frozen
      runtime.py              runs generated modules (custom ops, autograd)
      generate.py             generates a kernel's generated/ from its recipe.py
      <op>/                   recipe.py, manifest.json, generated/, README.md
    triton/                   backend: hand-written Triton kernels
      runtime.py              TritonOp: an op's kernels as custom ops, autograd
      <op>/                   the kernels, __init__.py (its TritonOp), README.md
tests/contract.py             the checks every op's tests run (OpContract)
tests/test_<op>.py            every backend of the op against native
benchmarks/bench.py           every backend of an op at its models' dims
devlog/                       write-ups of investigations behind the rules
```

## Contributing

- **Rules:** [`AGENTS.md`](AGENTS.md).
- **A new op** starts with its interface, its native reference and its tests
  ([`tests/contract.py`](tests/contract.py)). Backends come later.
- **Test** on the target GPU: `pytest tests`.
- **Regenerate** an `inductor_triton` kernel on the target GPU:
  `python -m torchtitan_kernels.kernels.inductor_triton.generate torchtitan_kernels.kernels.inductor_triton.<op>`.
- **Benchmark** any op on every backend at its models' dims:
  [`benchmarks/README.md`](benchmarks/README.md), with a
  [perf dashboard](benchmarks/dashboard/README.md).

## Limitations

- **Host overhead:** a frozen kernel's forward costs ~90 us of host time per
  call against ~36 us for `torch.compile` (Triton's Python launch path and the
  custom-op wrapper). It matters without CUDA graphs and for small kernels.
- **First launch:** each rank still builds the frozen Triton source on its
  first launch. Shipping the compiled binaries would remove that step.
- **`inductor_triton` coverage:** only references that Inductor lowers to
  Triton kernels (no matmuls or other extern calls); see
  [what it supports](torchtitan_kernels/kernels/inductor_triton/README.md#what-it-supports).

## License

BSD 3-Clause, see [LICENSE](LICENSE). The code derives from torchtitan, which
uses the same license.

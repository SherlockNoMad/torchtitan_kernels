# Interfaces

One module per op. Each defines:

- `Backend` -- the backends that implement the op; `native` (eager PyTorch) is
  always one, and is the reference;
- `native_<op>` -- the reference implementation, the same ops as the
  torchtitan function it overrides, so the same bits;
- `get_numerics(backend)` -- the [`Numerics`](numerics.py) each backend
  declares: `is_deterministic`, `is_bitwise` (with native), and
  `is_batch_invariant`. The op's tests check every claim;
- `IN_UPSTREAM_TORCHTITAN` -- whether upstream torchtitan already has the
  point this op replaces. `True` for the `local_compile` regions torchtitan
  already has. `False` for a `@kernel_override` point declared only in an open
  torchtitan PR (named next to the flag): its reference check runs against that
  PR's head, and the op is promoted to `True` once the PR lands upstream. The
  contract fails an op marked `True` whose torchtitan function is missing;
- `<op>(..., backend=...)` -- runs forward and backward on that backend. It
  raises `ValueError` for an unknown backend, for a mode the backend doesn't
  support (deterministic, batch invariant), and for inputs the backend doesn't
  support. It never falls back to another backend. `native` runs in every
  mode: it is torchtitan's own eager code.

An op starts with `native` only: its interface and tests come first, and
generated or hand-written backends are added to it later.

Ops whose kernels didn't pay for themselves are deleted and listed in
[`RETIRED.md`](RETIRED.md), with why and how to bring them back. Check it
before adding an interface.

## Ops

The training `local_compile` regions covered here map to one op or to several
ops when models use different math. Each module gives the formula, the
TorchTitan function it copies, and the fixed dimensions in `MODEL_DIMS`.
Entries labeled with a TP degree describe tensors after sharding. For example,
Llama 3 70B at TP8 passes 8 query heads and 1 key head to RoPE, and 3584
intermediate channels to SwiGLU. Model fixtures supply the matching input
dtypes and layouts. Token counts are rank-local at the op and can vary
within a step.

The numerics below are the native reference's, plain eager PyTorch. The op's
tests check them, and that the reference is bitwise with torchtitan's function.
Batch invariant: a sequence's outputs, and the gradients of its token inputs,
don't depend on the rest of the batch; parameter gradients are excluded (see
[`Numerics`](numerics.py)).

| Op | torchtitan region | Models | Deterministic | Batch invariant |
|---|---|---|---|---|
| [`attention_residual`](attention_residual.py) | `attention_residual` | Kimi K3, Kimi K3.1 | yes | no: eager's fp32 sums over D change order with the token count |
| [`attn_output_gate`](attn_output_gate.py) | `qwen3_5_attn_output_gate` (kernel override) | Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`attn_output_gate_flat`](attn_output_gate_flat.py) | `attn_output_gate` | Kimi K3, Kimi K3.1 | yes | yes |
| [`complex_vision_rope`](complex_vision_rope.py) | `complex_vision_rope` (kernel override) | Kimi K2.7, Kimi K3, Kimi K3.1, Muse Glimmer, Muse Glimmer 1.5, Muse Spark | yes | yes |
| [`cos_sin_vision_rope`](cos_sin_vision_rope.py) | `cos_sin_vision_rope` (kernel override) | Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8-Flash-Next | yes | yes |
| [`deepseek_v4_compressor_pool`](deepseek_v4_compressor_pool.py) | `deepseek_v4_compressor_pool` (kernel override) | DeepSeek V4 | yes | yes |
| [`deepseek_v4_hc_split_sinkhorn`](deepseek_v4_hc_split_sinkhorn.py) | `deepseek_v4_hc_split_sinkhorn` (kernel override) | DeepSeek V4 | yes | yes |
| [`deepseek_v4_hc_pre_mixes`](deepseek_v4_hc_pre_mixes.py) | `deepseek_v4_hc_pre_mixes` (kernel override) | DeepSeek V4 | yes | no: eager's fp32 GEMMs pick their kernel by the token count |
| [`deepseek_v4_hc_pre_reduce`](deepseek_v4_hc_pre_reduce.py) | `deepseek_v4_hc_pre_reduce` (kernel override) | DeepSeek V4 | yes | no: eager's fp32 sum over D (`pre`'s gradient) changes order with the token count |
| [`deepseek_v4_hc_post`](deepseek_v4_hc_post.py) | `deepseek_v4_hc_post` (kernel override) | DeepSeek V4 | yes | no: eager's fp32 sums over D (`post`'s and `comb`'s gradients) change order with the token count |
| [`deepseek_v4_q_rms_rescale`](deepseek_v4_q_rms_rescale.py) | `deepseek_v4_q_rms_rescale` (kernel override) | DeepSeek V4 | yes | yes |
| [`mask_padded_routes`](mask_padded_routes.py) | `dist_moe_padded_route_mask` | DeepSeek V3, Inkling 2, Kimi K2.7, Kimi K3, Kimi K3.1, Muse Spark, Qwen3, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`flux_gated_residual`](flux_gated_residual.py) | `flux_gated_residual` (kernel override) | Flux | yes | yes |
| [`flux_qkv_split_qk_norm`](flux_qkv_split_qk_norm.py) | `flux_qkv_split_qk_norm` (kernel override) | Flux | yes | yes |
| [`flux_adaln_modulate`](flux_adaln_modulate.py) | `flux_adaln_modulate` (kernel override) | Flux | yes | yes |
| [`flux_cat_attn_gelu`](flux_cat_attn_gelu.py) | `flux_cat_attn_gelu` (kernel override) | Flux | yes | yes |
| [`moe_weighted_gather_sum`](moe_weighted_gather_sum.py) | `moe_weighted_gather_sum` (kernel override) | DeepSeek V3, DeepSeek V4, gpt-oss, Inkling 2, Kimi K2.7, Kimi K3, Kimi K3.1, Muse Spark, Qwen3, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8-Flash-Next, Qwen4-MoE | yes | no: the router gradient's fp32 sum over D changes order below 16 rows (T * K < 16) |
| [`flux_apply_rope`](flux_apply_rope.py) | `flux_apply_rope` (kernel override) | Flux | yes | yes |
| [`moe_sort_routes_by_expert`](moe_sort_routes_by_expert.py) | `moe_sort_routes_by_expert` (kernel override) | DeepSeek V3, DeepSeek V4, gpt-oss, Inkling 2, Kimi K2.7, Kimi K3, Kimi K3.1, Muse Spark, Qwen3, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`fp32_to_bf16_split`](fp32_to_bf16_split.py) | `fp32_to_bf16_split` | DeepSeek V3, DeepSeek V4, gpt-oss, Kimi K2.7, Kimi K3, Kimi K3.1, Muse Spark, Qwen3, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`clamped_swiglu`](clamped_swiglu.py) | `fused_binary_activation` | gpt-oss | yes | yes |
| [`limited_swiglu`](limited_swiglu.py) | `fused_binary_activation` | DeepSeek V4 | yes | yes |
| [`situ_glu`](situ_glu.py) | `fused_binary_activation` | Inkling 2, Kimi K3, Kimi K3.1 | yes | yes |
| [`swiglu`](swiglu.py) | `fused_binary_activation` | DeepSeek V3, Kimi K2.7, Llama 3, Muse Glimmer, Muse Spark, Qwen3, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`gated_residual_add_residuals`](gated_residual_add_residuals.py) | `gated_residual` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`gated_residual_mix_activation`](gated_residual_mix_activation.py) | `gated_residual` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`gated_residual_read_streams`](gated_residual_read_streams.py) | `gated_residual` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`gated_residual_write_gates`](gated_residual_write_gates.py) | `gated_residual` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`input_dtype_sigmoid_gated_rmsnorm`](input_dtype_sigmoid_gated_rmsnorm.py) | `gated_rmsnorm` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`sigmoid_gated_rmsnorm`](sigmoid_gated_rmsnorm.py) | `gated_rmsnorm` | Kimi K3, Kimi K3.1 | yes | yes |
| [`silu_gated_rmsnorm`](silu_gated_rmsnorm.py) | `gated_rmsnorm` | Qwen3.5, Qwen3.6, Qwen3.8 | yes | yes |
| [`gdn_gate`](gdn_gate.py) | `gdn_gate` | Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`gdn_split_in_proj`](gdn_split_in_proj.py) | `gdn_split_in_proj` | Qwen3.5, Qwen3.6, Qwen3.8 | yes | yes |
| [`gdn_split_projections`](gdn_split_projections.py) | `gdn_split_in_proj` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`gpt_oss_expand_grouped_bias`](gpt_oss_expand_grouped_bias.py) | `gpt_oss_expand_grouped_bias` (kernel override) | gpt-oss | no: the backward's `index_add` adds with atomics, in row order only under deterministic algorithms | yes |
| [`qsa_block_kl`](qsa_block_kl.py) | `indexer_loss` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | no: sums over tokens |
| [`sparse_indexer_kl`](sparse_indexer_kl.py) | `indexer_loss` | DeepSeek V4, Kimi K3.1 | yes | no: sums over tokens |
| [`qsa_selected_block_scores`](qsa_selected_block_scores.py) | `indexer_scores` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | no: eager's fp32 GEMMs pick a kernel by the query count |
| [`sparse_indexer_teacher`](sparse_indexer_teacher.py) | `indexer_teacher` | DeepSeek V4, Kimi K3.1 | yes | yes |
| [`inkling2_block_mix`](inkling2_block_mix.py) | `inkling2_block_mix` | Inkling 2 | yes | no: eager's fp32 sums over D change order with the token count |
| [`inkling2_l2_clip`](inkling2_l2_clip.py) | `inkling2_l2_clip` (kernel override) | Inkling 2 | yes | yes |
| [`inkling2_message_combine`](inkling2_message_combine.py) | `inkling2_message_combine` (kernel override) | Inkling 2 | yes | yes |
| [`layer_norm`](layer_norm.py) | `layer_norm` (kernel override) | Flux, Kimi K2.7, Kimi K3.1, Muse Glimmer, Muse Spark, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`inkling2_message_gate_input`](inkling2_message_gate_input.py) | `inkling2_message_gate_input` (kernel override) | Inkling 2 | yes | no: eager's fp32 sums over D change order with the token count |
| [`inkling2_dynamic_convolution`](inkling2_dynamic_convolution.py) | `inkling2_dynamic_convolution` (kernel override) | Inkling 2 | yes | yes |
| [`inkling2_short_convolution`](inkling2_short_convolution.py) | `inkling2_short_convolution` (kernel override) | Inkling 2 | yes | yes |
| [`inkling2_rms_norm`](inkling2_rms_norm.py) | `inkling2_rms_norm` (kernel override) | Inkling 2 | yes | no: eager's fp32 sums over D change order with the token count |
| [`cross_entropy_and_logsumexp`](cross_entropy_and_logsumexp.py) | `loss` | every language model, with z-loss on | yes | no: the loss sums over tokens |
| [`cross_entropy_loss`](cross_entropy_loss.py) | `loss` | every language model | yes | no: sums over tokens |
| [`mse_loss`](mse_loss.py) | `loss` | Flux | yes | no: sums over images |
| [`mla_kv`](mla_kv.py) | `mla_kv` | DeepSeek V3, Kimi K2.7, Kimi K3 | yes | yes |
| [`mla_qk`](mla_qk.py) | `mla_qk` | DeepSeek V3, Kimi K2.7 | yes | yes |
| [`microbatch_load_balance_local_stats`](microbatch_load_balance_local_stats.py) | `moe_aux_loss` | DeepSeek V3 | yes | no: sums over tokens |
| [`moe_router_topk`](moe_router_topk.py) | `moe_router_topk` (kernel override) | DeepSeek V3, DeepSeek V4, gpt-oss, Inkling 2, Kimi K2.7, Muse Spark, Qwen3, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`moe_unpermute_and_unpad`](moe_unpermute_and_unpad.py) | `moe_unpermute_and_unpad` (kernel override) | DeepSeek V3 | yes | yes |
| [`moe_permute_and_pad`](moe_permute_and_pad.py) | `moe_permute_and_pad` (kernel override) | DeepSeek V3 | yes | yes |
| [`deepseek_v3_group_limited_topk`](deepseek_v3_group_limited_topk.py) | `deepseek_v3_group_limited_topk` (kernel override) | DeepSeek V3 | yes | yes |
| [`muse_glimmer_logit_postprocess`](muse_glimmer_logit_postprocess.py) | `muse_glimmer_logit_postprocess` | Muse Glimmer | yes | yes |
| [`muse_spark_attention_output`](muse_spark_attention_output.py) | `muse_spark_attention_output` | Muse Spark | yes | yes |
| [`muse_spark_attention_qk`](muse_spark_attention_qk.py) | `muse_spark_attention_qk` | Muse Spark | yes | yes |
| [`muse_spark_input_scaled_rmsnorm`](muse_spark_input_scaled_rmsnorm.py) | `muse_spark_input_scaled_rmsnorm` | Muse Spark | yes | yes |
| [`muse_spark_logit_postprocess`](muse_spark_logit_postprocess.py) | `muse_spark_logit_postprocess` | Muse Spark | yes | yes |
| [`muse_spark_residual`](muse_spark_residual.py) | `muse_spark_residual` | Muse Spark | yes | yes |
| [`mxfp8_linear_quantize_1x32`](mxfp8_linear_quantize_1x32.py) | `mxfp8_linear_quantize_1x32` (kernel override) | DeepSeek V3, Flux, Kimi K3 | yes | no: a colwise block spans 32 tokens |
| [`grouped_offset_rmsnorm`](grouped_offset_rmsnorm.py) | `offset_rmsnorm` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`offset_rmsnorm`](offset_rmsnorm.py) | `offset_rmsnorm` | Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8-Flash-Next, Qwen4-MoE | yes | no: eager's `pow().mean()` changes order with the token count |
| [`partial_rope`](partial_rope.py) | `partial_rope` | Qwen3.5, Qwen3.6, Qwen3.8 | yes | yes |
| [`qwen3_8_flash_next_partial_rope`](qwen3_8_flash_next_partial_rope.py) | `partial_rope` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`ple_conv`](ple_conv.py) | `ple_conv` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`ple_gate`](ple_gate.py) | `ple_gate` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`ple_hash_ids`](ple_hash_ids.py) | `ple_hash_ids` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`residual_sum_and_offset_rmsnorm`](residual_sum_and_offset_rmsnorm.py) | `residual_sum_and_norm` | Qwen3.5, Qwen3.6, Qwen3.8 | yes | no: eager's `pow().mean()` changes order with the token count |
| [`residual_sum_and_rmsnorm`](residual_sum_and_rmsnorm.py) | `residual_sum_and_norm` | DeepSeek V3, gpt-oss, Kimi K2.7, Llama 3, Qwen3 | yes | yes |
| [`complex_rope`](complex_rope.py) | `rope` | DeepSeek V3, DeepSeek V4, Kimi K2.7, Llama 3, Muse Glimmer, Muse Spark | yes | yes |
| [`cos_sin_rope`](cos_sin_rope.py) | `rope` | gpt-oss, Qwen3, Qwen3.5, Qwen3.6, Qwen3.8 | yes | yes |
| [`qwen3_8_flash_next_rope`](qwen3_8_flash_next_rope.py) | `rope` | Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`scatter_vision_embeds`](scatter_vision_embeds.py) | `scatter_vision_embeds` (kernel override) | Kimi K2.7, Kimi K3, Qwen3.5, Qwen3.6, Qwen3.8-Flash-Next | yes | no: the vision gradient keeps a -0.0 only with one image in the batch |
| [`shared_expert_gate`](shared_expert_gate.py) | `shared_expert_gate` | Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8-Flash-Next, Qwen4-MoE | yes | yes |
| [`sparse_indexer_scores`](sparse_indexer_scores.py) | `sparse_indexer_scores` | DeepSeek V4, Kimi K3.1 | yes | yes |
| [`sparse_indexer_topk_scores`](sparse_indexer_topk_scores.py) | `sparse_indexer_topk_scores` (kernel override) | DeepSeek V4, Kimi K3.1 | no: `F.embedding`'s backward adds with float32 atomics for a pool under 4 rows per SM with over 30 slots per row | no: cuBLAS's batched GEMMs don't promise a batch's bits across batch counts |

The language-model loss interfaces cover the full-vocabulary training paths
at TP1. TorchTitan's vocab-parallel loss uses reductions across the TP group.
Its inputs include shards such as 16032 bf16 logits per token for Llama 3 70B
at TP8 and 50512 fp32 logits per token for Muse Spark at TP4.

Other call sites outside these interfaces include RL's `compute_logprobs`
and `PolicyGradientLoss`, `moe_masked_output_postprocess` for non-blocking
HybridEP, and the generator's stateful PLE convolution. The vLLM generator
also registers query positions, PLE decoding and table lookups, and QSA
padding and decode helpers under `inference_batch_invariant` and
`inference_batch_variant`.

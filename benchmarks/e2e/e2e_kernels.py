# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""torchtitan ``@kernel_override`` name -> this repo's op, for every point that has one.

Each op runs its interface's default backend (the shipped choice). The names
are declared by torchtitan's ``kernel-override`` branch and the fork PRs merged
into ``kernel-override-all`` (SherlockNoMad/torchtitan): ``attn_output_gate`` by
the base branch, the rest one fork PR each.
"""

_OPS = {
    # name: op module in torchtitan_kernels.interfaces (its function has the op's name)
    "qwen3_5_attn_output_gate": "attn_output_gate",
    "moe_weighted_gather_sum": "moe_weighted_gather_sum",  # fork #2
    "moe_sort_routes_by_expert": "moe_sort_routes_by_expert",  # #4
    "deepseek_v3_group_limited_topk": "deepseek_v3_group_limited_topk",  # #6
    "deepseek_v4_hc_post": "deepseek_v4_hc_post",  # #7
    "deepseek_v4_hc_split_sinkhorn": "deepseek_v4_hc_split_sinkhorn",  # #8
    "inkling2_short_convolution": "inkling2_short_convolution",  # #9
    "inkling2_l2_clip": "inkling2_l2_clip",  # #11
    "deepseek_v4_hc_pre_reduce": "deepseek_v4_hc_pre_reduce",  # #13
    "deepseek_v4_q_rms_rescale": "deepseek_v4_q_rms_rescale",  # #14
    "inkling2_message_gate_input": "inkling2_message_gate_input",  # #18
    "inkling2_message_combine": "inkling2_message_combine",  # #19
    "mxfp8_linear_quantize_1x32": "mxfp8_linear_quantize_1x32",  # #20
    "gpt_oss_expand_grouped_bias": "gpt_oss_expand_grouped_bias",  # #23
    "inkling2_dynamic_convolution": "inkling2_dynamic_convolution",  # #24
    "flux_apply_rope": "flux_apply_rope",  # #25
    "flux_cat_attn_gelu": "flux_cat_attn_gelu",  # #26
    "flux_adaln_modulate": "flux_adaln_modulate",  # #27
    "flux_gated_residual": "flux_gated_residual",  # #29
    "flux_qkv_split_qk_norm": "flux_qkv_split_qk_norm",  # #30
    "moe_router_topk": "moe_router_topk",  # #31
    "scatter_vision_embeds": "scatter_vision_embeds",  # #32
    "layer_norm": "layer_norm",  # #33
    "deepseek_v4_compressor_pool": "deepseek_v4_compressor_pool",  # #34
    "moe_permute_and_pad": "moe_permute_and_pad",  # #36
    "moe_unpermute_and_unpad": "moe_unpermute_and_unpad",  # #37
    "complex_vision_rope": "complex_vision_rope",  # #39
}

#: Declared points with no op here yet (shown on the dashboard as "no kernel").
NO_KERNEL = (
    "qwen3_8_flash_next_qsa_select_blocks",  # #5
    "deepseek_v4_hc_pre_mixes",  # #10
    "inkling2_rms_norm",  # #12
    "deepseek_v4_partial_rope",  # #15
    "deepseek_v4_inverse_partial_rope",  # #16
    "sparse_indexer_teacher",  # #17
    "cos_sin_vision_rope",  # #21
    "gpt_oss_attention_sink_rescale",  # #22
    "nvfp4_grouped_mm",  # #28
    "sparse_indexer_topk_scores",  # #35
)

#: Points whose op signature differs from torchtitan's function: an adapter in
#: e2e_adapters.py calls the op.
_ADAPTED = {"deepseek_v4_compressor_pool"}

#: name -> ``module.attribute`` path, as torchtitan's ``override.kernels`` takes it.
KERNELS = {
    name: (
        f"e2e_adapters.{name}"
        if name in _ADAPTED
        else f"torchtitan_kernels.interfaces.{op}.{op}"
    )
    for name, op in _OPS.items()
}


#: torchtitan modules that declare the points. Importing them all first declares
#: every name, whichever model a run builds (torchtitan rejects an override of an
#: undeclared name).
DECLARING_MODULES = (
    "torchtitan.models.common.moe.moe",
    "torchtitan.models.common.moe.token_dispatcher",
    "torchtitan.models.common.multimodal",
    "torchtitan.models.common.nn_modules",
    "torchtitan.models.common.rope",
    "torchtitan.models.deepseek_v3.moe",
    "torchtitan.models.deepseek_v4.attention",
    "torchtitan.models.deepseek_v4.compressor",
    "torchtitan.models.deepseek_v4.mhc",
    "torchtitan.models.flux.layers",
    "torchtitan.models.gpt_oss.model",
    "torchtitan.models.gpt_oss.moe",
    "torchtitan.models.inkling2.attention",
    "torchtitan.models.inkling2.model",
    "torchtitan.models.qwen3_5.model",
    "torchtitan.models.qwen3_8_flash_next.attention",
    "torchtitan.quantization.mxfp8.linear",
    "torchtitan.quantization.nvfp4.experts",
)


def declare_all() -> list[str]:
    """Import the declaring modules; returns the ones that failed to import."""
    import importlib

    failed = []
    for m in DECLARING_MODULES:
        try:
            importlib.import_module(m)
        except Exception as e:  # a missing optional dependency
            failed.append(f"{m}: {type(e).__name__}: {e}")
    return failed


def kernels_for(variant: str) -> dict[str, str]:
    """``native``: none. ``all``: every kernel. ``only:<name>``: that one.
    ``except:<name>[,<name>...]``: every kernel but those (to find overrides
    that interact)."""
    if variant == "native":
        return {}
    if variant == "all":
        return dict(KERNELS)
    if variant.startswith("only:"):
        name = variant.removeprefix("only:")
        return {name: KERNELS[name]}
    if variant.startswith("except:"):
        drop = set(variant.removeprefix("except:").split(","))
        unknown = drop - KERNELS.keys()
        if unknown:
            raise ValueError(f"unknown kernels {sorted(unknown)}")
        return {n: k for n, k in KERNELS.items() if n not in drop}
    raise ValueError(f"unknown variant {variant!r}")

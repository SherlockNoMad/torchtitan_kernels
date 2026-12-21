# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""torchtitan ``@kernel_override`` name -> this repo's op, for every point that has one.

Each override runs its op on one kernel backend, bound explicitly (many
interfaces default to ``native``): the first of ``triton`` and
``inductor_triton`` that the interface declares bitwise
(``get_numerics(b).is_bitwise``), since the e2e check compares the runs bit for
bit. An op with no such backend counts as "no kernel". The names are declared by
torchtitan's ``kernel-override`` branch and the fork PRs merged into
``kernel-override-all`` (SherlockNoMad/torchtitan): ``attn_output_gate`` by the
base branch, the rest one fork PR each.
"""

import functools
import importlib
from typing import Any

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
    # torchtitan's local_compile regions, declared in kernel-override-all under
    # their op's name.
    "swiglu": "swiglu",
    "limited_swiglu": "limited_swiglu",
    "clamped_swiglu": "clamped_swiglu",
    "situ_glu": "situ_glu",
    "cross_entropy_loss": "cross_entropy_loss",
    "cross_entropy_and_logsumexp": "cross_entropy_and_logsumexp",
    "mse_loss": "mse_loss",
    "mask_padded_routes": "mask_padded_routes",
    "fp32_to_bf16_split": "fp32_to_bf16_split",
    "microbatch_load_balance_local_stats": "microbatch_load_balance_local_stats",
    "attn_output_gate_flat": "attn_output_gate_flat",
    "attention_residual": "attention_residual",
    "shared_expert_gate": "shared_expert_gate",
    "sigmoid_gated_rmsnorm": "sigmoid_gated_rmsnorm",
    "silu_gated_rmsnorm": "silu_gated_rmsnorm",
    "residual_sum_and_rmsnorm": "residual_sum_and_rmsnorm",
    "offset_rmsnorm": "offset_rmsnorm",
    "residual_sum_and_offset_rmsnorm": "residual_sum_and_offset_rmsnorm",
    "grouped_offset_rmsnorm": "grouped_offset_rmsnorm",
    "input_dtype_sigmoid_gated_rmsnorm": "input_dtype_sigmoid_gated_rmsnorm",
    "gdn_split_in_proj": "gdn_split_in_proj",
    "gdn_gate": "gdn_gate",
    "qsa_selected_block_scores": "qsa_selected_block_scores",
    "qsa_block_kl": "qsa_block_kl",
    "ple_hash_ids": "ple_hash_ids",
    "ple_conv": "ple_conv",
    "gdn_split_projections": "gdn_split_projections",
    "gated_residual_mix_activation": "gated_residual_mix_activation",
    "gated_residual_write_gates": "gated_residual_write_gates",
    "gated_residual_read_streams": "gated_residual_read_streams",
    "gated_residual_add_residuals": "gated_residual_add_residuals",
    "sparse_indexer_scores": "sparse_indexer_scores",
    "sparse_indexer_teacher": "sparse_indexer_teacher",
    "sparse_indexer_kl": "sparse_indexer_kl",
    "inkling2_block_mix": "inkling2_block_mix",
    "muse_glimmer_logit_postprocess": "muse_glimmer_logit_postprocess",
    "muse_spark_attention_output": "muse_spark_attention_output",
    "muse_spark_rmsnorm": "muse_spark_rmsnorm",
    "muse_spark_input_scaled_rmsnorm": "muse_spark_input_scaled_rmsnorm",
    "muse_spark_residual": "muse_spark_residual",
    "muse_spark_logit_postprocess": "muse_spark_logit_postprocess",
    "complex_rope": "complex_rope",
    "cos_sin_rope": "cos_sin_rope",
    "qwen3_8_flash_next_rope": "qwen3_8_flash_next_rope",
    "partial_rope": "partial_rope",
    "qwen3_8_flash_next_partial_rope": "qwen3_8_flash_next_partial_rope",
    "mla_qk": "mla_qk",
    "mla_kv": "mla_kv",
    "muse_spark_attention_qk": "muse_spark_attention_qk",
    "ple_gate": "ple_gate",
}

#: Declared points with no op here yet.
_NO_OP = (
    "qwen3_8_flash_next_qsa_select_blocks",  # #5
    "deepseek_v4_hc_pre_mixes",  # #10
    "inkling2_rms_norm",  # #12
    "deepseek_v4_partial_rope",  # #15
    "deepseek_v4_inverse_partial_rope",  # #16
    "sparse_indexer_topk_teacher",  # #17 (the whole teacher; its chunk is an op)
    "cos_sin_vision_rope",  # #21
    "gpt_oss_attention_sink_rescale",  # #22
    "nvfp4_grouped_mm",  # #28
    "sparse_indexer_topk_scores",  # #35
)

#: Kernel backends in order of preference (only bitwise ones are bound).
PREFERRED_BACKENDS = ("triton", "inductor_triton")


def bound_backend(op: str) -> str | None:
    """The backend an override of ``op`` runs: the first of ``PREFERRED_BACKENDS``
    the interface declares bitwise, else None (no kernel to run)."""
    mod = importlib.import_module(f"torchtitan_kernels.interfaces.{op}")
    backends = {b.value for b in mod.Backend}
    for b in PREFERRED_BACKENDS:
        if b in backends and mod.get_numerics(b).is_bitwise:
            return b
    return None


@functools.cache
def _tables() -> dict[str, Any]:
    backends = {
        name: b for name, op in _OPS.items() if (b := bound_backend(op)) is not None
    }
    return {
        "BACKENDS": backends,
        "NO_KERNEL": _NO_OP + tuple(n for n in _OPS if n not in backends),
        "KERNELS": {
            name: f"e2e_bound.{_OPS[name]}__{b}" for name, b in backends.items()
        },
    }


def __getattr__(attr: str) -> Any:
    """The kernel tables, computed on first use: they import the interfaces, which
    import torchtitan, and run.py imports this module without torchtitan.

    - ``BACKENDS``: name -> the backend its op runs, for every point with a
      bitwise kernel.
    - ``NO_KERNEL``: declared points with no kernel to run: no op here yet, or
      an op with no bitwise kernel backend (``native`` only, for one). Shown
      as "no kernel".
    - ``KERNELS``: name -> ``module.attribute`` path, as torchtitan's
      ``override.kernels`` takes it. ``e2e_bound`` builds ``<op>__<backend>``:
      the op (or its adapter in e2e_adapters.py, for an op whose signature
      differs from torchtitan's function) with ``backend`` bound.
    """
    if attr in ("BACKENDS", "NO_KERNEL", "KERNELS"):
        return _tables()[attr]
    raise AttributeError(f"module {__name__!r} has no attribute {attr!r}")


#: torchtitan modules that declare the points. Importing them all first declares
#: every name, whichever model a run builds (torchtitan rejects an override of an
#: undeclared name).
DECLARING_MODULES = (
    "torchtitan.components.loss",
    "torchtitan.models.common.activation",
    "torchtitan.models.common.attention.gdn",
    "torchtitan.models.common.attention.mla",
    "torchtitan.models.common.dist_moe.routed_experts",
    "torchtitan.models.common.linear.hi_mid_lo_linear",
    "torchtitan.models.common.moe.moe",
    "torchtitan.models.common.moe.token_dispatcher",
    "torchtitan.models.common.multimodal",
    "torchtitan.models.common.nn_modules",
    "torchtitan.models.common.norm",
    "torchtitan.models.common.rope",
    "torchtitan.models.deepseek_v3.attention",
    "torchtitan.models.deepseek_v3.moe",
    "torchtitan.models.deepseek_v4.attention",
    "torchtitan.models.deepseek_v4.compressor",
    "torchtitan.models.deepseek_v4.mhc",
    "torchtitan.models.flux.layers",
    "torchtitan.models.gpt_oss.model",
    "torchtitan.models.gpt_oss.moe",
    "torchtitan.models.inkling2.attention",
    "torchtitan.models.inkling2.model",
    "torchtitan.models.kimi_k3.attention",
    "torchtitan.models.kimi_k3.model",
    "torchtitan.models.muse_glimmer.model",
    "torchtitan.models.muse_spark.model",
    "torchtitan.models.qwen3_5.model",
    "torchtitan.models.qwen3_5.moe",
    "torchtitan.models.qwen3_5.rope",
    "torchtitan.models.qwen3_8_flash_next.attention",
    "torchtitan.models.qwen3_8_flash_next.embedding",
    "torchtitan.models.qwen3_8_flash_next.gdn",
    "torchtitan.models.qwen3_8_flash_next.model",
    "torchtitan.models.qwen3_8_flash_next.norm",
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


#: case -> {kernel name: issue}: kernels that crash on that case's inputs. Its
#: "all" and "except:" runs leave them out, so the case still measures every
#: other kernel; the page lists them with the issue. Drop an entry once the
#: issue is fixed.
KNOWN_FAILURES: dict[str, dict[str, str]] = {
    **{
        case: {
            "gated_residual_mix_activation": "torchtitan_kernels#363",
            "gated_residual_write_gates": "torchtitan_kernels#363",
        }
        for case in (
            "qwen3_8_flash_next_125b_a6b_text",
            "qwen3_8_flash_next_125b_a6b_mm_dist_moe",
            "qwen4_35b_a3b",
        )
    },
    **{
        case: {"mla_kv": "torchtitan_kernels#365"}
        for case in (
            "kimi_k3_256_16k_pp_first",
            "kimi_k3_512_64k_pp_first",
            "kimi_k3_512_256k",
            "kimi_k3_512_1m",
        )
    },
}


def kernels_for(variant: str, case: str | None = None) -> dict[str, str]:
    """``native``: none. ``all``: every kernel. ``only:<name>``: that one.
    ``except:<name>[,<name>...]``: every kernel but those (to find overrides
    that interact). ``all`` and ``except:`` leave out ``case``'s
    ``KNOWN_FAILURES``."""
    if variant == "native":
        return {}
    KERNELS = {
        n: k
        for n, k in _tables()["KERNELS"].items()
        if variant.startswith("only:") or n not in KNOWN_FAILURES.get(case or "", {})
    }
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

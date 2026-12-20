# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The e2e suite: production distributed configs of every model variant.

Tier 1 (``CASES_TIER1``) is one config per model variant; tier 2
(``CASES_TIER2``) holds the other verified configs (other dispatchers and
precisions, CP/TP layouts, multimodal, first pipeline stages).

Each case runs one rank of its full logical world on one GPU under the fake
process group (``--comm-backend fake``, ``NGPU`` = world size): real per-rank
shapes, collectives that do nothing, so a step is the rank's compute. With
pipeline parallelism the case runs the last stage (``FAKE_PP_RANK = pp - 1``),
which computes the loss, unless it names another stage (``pp_rank``; a first
stage has no loss, so its bitwise check is the grad norm alone). The recipes (``e2e_recipes/<case>.py``) are the verified
torchtitan recipes with the changes one GPU needs (test tokenizer and dataset,
one microbatch per step, Dist-MoE scratch sized for the fake EP peers).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    id: str  # also the recipe module under e2e_recipes/
    model: str  # model variant, as on the dashboard
    pp: int = 1
    dp_shard: int = 1
    cp: int = 1
    tp: int = 1
    ep: int = 1
    dp_replicate: int = 1
    pp_rank: int | None = None  # pipeline stage this rank runs (default: the last)
    note: str = ""  # what sets the config apart from the model's other cases
    tier: int = 1

    @property
    def world(self) -> int:
        return self.pp * self.dp_replicate * self.dp_shard * self.cp * self.tp

    @property
    def fake_pp_rank(self) -> int | None:
        if self.pp == 1:
            return None
        return self.pp - 1 if self.pp_rank is None else self.pp_rank

    @property
    def last_stage(self) -> bool:
        return self.fake_pp_rank is None or self.fake_pp_rank == self.pp - 1

    @property
    def layout(self) -> str:
        parts = [
            f"{n} {v}"
            for n, v in (
                ("PP", self.pp),
                ("DDP", self.dp_replicate),
                ("FSDP", self.dp_shard),
                ("CP", self.cp),
                ("TP", self.tp),
                ("EP", self.ep),
            )
            if v > 1
        ]
        s = " x ".join(parts) or "1 GPU"
        if self.pp == 1:
            return s
        r = self.fake_pp_rank
        return s + (
            " (last stage)"
            if r == self.pp - 1
            else " (first stage)" if r == 0 else f" (stage {r + 1})"
        )


CASES_TIER1 = [
    Case("deepseek_v3_671b_pp_last", "DeepSeek V3 671B", pp=4, dp_shard=128, ep=64),
    Case("deepseek_v4_flash_fsdp256", "DeepSeek V4 flash", dp_shard=256),
    Case("deepseek_v4_deepseek_v4_pro", "DeepSeek V4 pro", dp_shard=512, ep=64),
    Case("flux_flux_dev", "Flux dev", dp_shard=8),
    Case("gpt_oss_120b", "gpt-oss 120B", dp_shard=64, ep=16),
    Case("inkling2_2_mini_ep16", "Inkling 2 mini", dp_shard=64, ep=16),
    Case("inkling2_2_small", "Inkling 2 small", dp_shard=256, ep=64),
    Case("kimi_k2_7_kimi_k2_5_pp_last", "Kimi K2.5", pp=4, dp_shard=128, ep=64),
    Case("kimi_k2_7_kimi_vl_a3b_mm_packed", "Kimi-VL A3B", dp_shard=8, ep=8),
    Case("kimi_k3_512_4k_pp_last", "Kimi K3", pp=4, dp_shard=128, ep=64),
    Case("kimi_k3_1_kimi_k3_1_pro_pp_last", "Kimi K3.1 pro", pp=4, dp_shard=128, ep=64),
    Case("llama3_405b", "Llama 3 405B", dp_shard=64, tp=8),
    Case("llama3_8b", "Llama 3 8B", dp_shard=8),
    Case("muse_glimmer1_5_30b", "Muse Glimmer 1.5 30B", dp_shard=64),
    Case("muse_glimmer_30b", "Muse Glimmer 30B", dp_shard=64),
    Case("muse_spark_816b_a42b", "Muse Spark 816B-A42B", dp_shard=8, cp=8, ep=64),
    Case("qwen3_14b", "Qwen3 14B", dp_shard=8),
    Case("qwen3_235b_a22b", "Qwen3 235B-A22B", dp_shard=64, ep=8),
    Case("qwen3_5_27b_cp4_allgather_kv", "Qwen3.5 27B", dp_shard=2, cp=4, tp=4),
    Case("qwen3_5_397b_a17b", "Qwen3.5 397B-A17B", dp_shard=64, tp=2, ep=64),
    Case("qwen3_5_9b_varlen_fsdp8", "Qwen3.5 9B", dp_shard=8),
    Case("qwen3_6_27b_mm_packed_flex_tp4", "Qwen3.6 27B", dp_shard=8, tp=4),
    Case("qwen3_6_35b_a3b", "Qwen3.6 35B-A3B", dp_shard=4, tp=2, ep=8),
    Case("qwen3_8_2_4t_a95b", "Qwen3.8 2.4T-A95B", dp_shard=256, tp=4, ep=64),
    Case(
        "qwen3_8_flash_next_125b_a6b_text",
        "Qwen3.8 Flash-Next 125B-A6B",
        dp_shard=16,
        ep=16,
    ),
    Case("qwen4_35b_a3b", "Qwen4 35B-A3B", dp_shard=4, ep=4),
]


def _t2(id, model, note, **mesh):
    return Case(id, model, note=note, tier=2, **mesh)


CASES_TIER2 = [
    _t2(
        "deepseek_v3_671b_pp_first",
        "DeepSeek V3 671B",
        "BF16 Dist-MoE",
        pp=4,
        dp_shard=128,
        ep=64,
        pp_rank=0,
    ),
    _t2(
        "deepseek_v3_671b_a2a_pp_first",
        "DeepSeek V3 671B",
        "all-to-all EP",
        pp=4,
        dp_shard=128,
        ep=64,
        pp_rank=0,
    ),
    _t2(
        "deepseek_v3_671b_a2a_pp_last",
        "DeepSeek V3 671B",
        "all-to-all EP",
        pp=4,
        dp_shard=128,
        ep=64,
    ),
    _t2(
        "deepseek_v3_671b_dist_moe_mxfp8_pp_first",
        "DeepSeek V3 671B",
        "MXFP8 Dist-MoE",
        pp=4,
        dp_shard=64,
        ep=64,
        pp_rank=0,
    ),
    _t2(
        "deepseek_v3_671b_dist_moe_mxfp8_pp_last",
        "DeepSeek V3 671B",
        "MXFP8 Dist-MoE",
        pp=4,
        dp_shard=64,
        ep=64,
    ),
    _t2(
        "deepseek_v3_671b_fsdp256",
        "DeepSeek V3 671B",
        "256 GPUs, no PP",
        dp_shard=256,
        ep=64,
    ),
    _t2(
        "deepseek_v3_671b_nvfp4_ffn_mxfp8_attn_pp_first",
        "DeepSeek V3 671B",
        "NVFP4 FFN, MXFP8 attention",
        pp=4,
        dp_shard=128,
        ep=64,
        pp_rank=0,
    ),
    _t2(
        "deepseek_v4_pro_tp8_ep64", "DeepSeek V4 pro", "TP 8", dp_shard=64, tp=8, ep=64
    ),
    _t2("flux_dev_mxfp8", "Flux dev", "MXFP8", dp_shard=8),
    _t2("gpt_oss_120b_flex", "gpt-oss 120B", "flex attention", dp_shard=64, ep=16),
    _t2(
        "gpt_oss_120b_flex_cp2",
        "gpt-oss 120B",
        "flex attention, CP 2",
        dp_shard=32,
        cp=2,
        ep=16,
    ),
    _t2(
        "gpt_oss_120b_pp2_first",
        "gpt-oss 120B",
        "PP 2",
        pp=2,
        dp_shard=32,
        ep=16,
        pp_rank=0,
    ),
    _t2("gpt_oss_120b_pp2_last", "gpt-oss 120B", "PP 2", pp=2, dp_shard=32, ep=16),
    _t2("gpt_oss_120b_tp2_ep16", "gpt-oss 120B", "TP 2", dp_shard=32, tp=2, ep=16),
    _t2("inkling2_2_mini_ep1", "Inkling 2 mini", "no EP", dp_shard=64),
    _t2("kimi_k2_5_fsdp512_ep8", "Kimi K2.5", "EP 8, no PP", dp_shard=512, ep=8),
    _t2(
        "kimi_k2_5_pp_first", "Kimi K2.5", "PP 4", pp=4, dp_shard=128, ep=64, pp_rank=0
    ),
    _t2(
        "kimi_k3_256_16k_pp_first",
        "Kimi K3",
        "256 GPUs, seq 16K",
        pp=8,
        dp_shard=8,
        cp=4,
        ep=32,
        pp_rank=0,
    ),
    _t2(
        "kimi_k3_512_4k_pp_first",
        "Kimi K3",
        "seq 4K",
        pp=4,
        dp_shard=128,
        ep=64,
        pp_rank=0,
    ),
    _t2(
        "kimi_k3_512_64k_pp_first",
        "Kimi K3",
        "seq 64K",
        pp=8,
        dp_shard=8,
        cp=8,
        ep=64,
        pp_rank=0,
    ),
    _t2("kimi_k3_512_256k", "Kimi K3", "seq 256K", dp_shard=32, cp=16, ep=64),
    _t2("kimi_k3_512_1m", "Kimi K3", "seq 1M", dp_shard=16, cp=32, ep=64),
    _t2(
        "kimi_k3_1_pro_pp_first",
        "Kimi K3.1 pro",
        "PP 4",
        pp=4,
        dp_shard=128,
        ep=64,
        pp_rank=0,
    ),
    _t2("kimi_k3_1_pro_16k", "Kimi K3.1 pro", "seq 16K, no PP", dp_shard=512, ep=64),
    _t2(
        "kimi_k3_1_pro_tp2_pp4_first",
        "Kimi K3.1 pro",
        "TP 2",
        pp=4,
        dp_shard=64,
        tp=2,
        ep=64,
        pp_rank=0,
    ),
    _t2("llama3_405b_pp8_tp8_last", "Llama 3 405B", "PP 8", pp=8, dp_shard=8, tp=8),
    _t2(
        "llama3_405b_tp8_cp4_flex",
        "Llama 3 405B",
        "flex attention, CP 4",
        dp_shard=16,
        cp=4,
        tp=8,
    ),
    _t2("llama3_8b_mxfp8", "Llama 3 8B", "MXFP8", dp_shard=8),
    _t2(
        "muse_glimmer1_5_30b_mm_text_images",
        "Muse Glimmer 1.5 30B",
        "multimodal, text + images",
        dp_shard=64,
    ),
    _t2(
        "muse_glimmer_30b_allgather_cp8",
        "Muse Glimmer 30B",
        "all-gather CP 8",
        dp_shard=8,
        cp=8,
    ),
    _t2(
        "muse_glimmer_30b_ulysses_cp2",
        "Muse Glimmer 30B",
        "Ulysses CP 2",
        dp_shard=32,
        cp=2,
    ),
    _t2(
        "muse_glimmer_30b_ulysses_varlen_cp2",
        "Muse Glimmer 30B",
        "Ulysses CP 2, varlen",
        dp_shard=32,
        cp=2,
    ),
    _t2(
        "muse_spark_816b_a42b_base",
        "Muse Spark 816B-A42B",
        "base",
        dp_shard=16,
        tp=8,
        ep=32,
    ),
    _t2(
        "muse_spark_816b_a42b_dist_moe_spmd_256",
        "Muse Spark 816B-A42B",
        "Dist-MoE, 256 GPUs",
        dp_shard=16,
        cp=4,
        tp=4,
        ep=64,
    ),
    _t2(
        "muse_spark_816b_a42b_dist_moe_spmd_512",
        "Muse Spark 816B-A42B",
        "Dist-MoE, 512 GPUs",
        dp_shard=16,
        cp=8,
        tp=4,
        ep=64,
    ),
    _t2(
        "muse_spark_816b_a42b_slake_full_vision_lora",
        "Muse Spark 816B-A42B",
        "vision SFT",
        dp_shard=8,
        ep=8,
    ),
    _t2(
        "muse_spark_816b_a42b_lora_cp16_128k",
        "Muse Spark 816B-A42B",
        "LoRA SFT, CP 16, seq 128K",
        cp=16,
        ep=16,
    ),
    _t2(
        "qwen3_235b_a22b_dist_moe_ep32",
        "Qwen3 235B-A22B",
        "Dist-MoE",
        dp_shard=64,
        ep=32,
    ),
    _t2(
        "qwen3_235b_a22b_tp4_cp2_ep16_flex",
        "Qwen3 235B-A22B",
        "flex attention, TP 4, CP 2",
        dp_shard=16,
        cp=2,
        tp=4,
        ep=16,
    ),
    _t2(
        "qwen3_6_35b_a3b_dist_moe_tp2_ep8",
        "Qwen3.6 35B-A3B",
        "Dist-MoE",
        dp_shard=4,
        tp=2,
        ep=8,
    ),
    _t2(
        "qwen3_6_35b_a3b_mm_packed_flex_tp2_ep8",
        "Qwen3.6 35B-A3B",
        "multimodal, packed, flex",
        dp_shard=4,
        tp=2,
        ep=8,
    ),
    _t2(
        "qwen3_6_35b_a3b_mm_unpacked",
        "Qwen3.6 35B-A3B",
        "multimodal, unpacked",
        dp_shard=4,
        tp=2,
        ep=8,
    ),
    _t2(
        "qwen3_6_35b_a3b_varlen_fsdp8_ep8",
        "Qwen3.6 35B-A3B",
        "varlen, no TP",
        dp_shard=8,
        ep=8,
    ),
    _t2(
        "qwen3_8_flash_next_125b_a6b_a2a",
        "Qwen3.8 Flash-Next 125B-A6B",
        "all-to-all EP",
        dp_shard=16,
        ep=16,
    ),
    _t2(
        "qwen3_8_flash_next_125b_a6b_mm_dist_moe",
        "Qwen3.8 Flash-Next 125B-A6B",
        "multimodal, Dist-MoE",
        dp_shard=16,
        ep=16,
    ),
]

CASES = CASES_TIER1 + CASES_TIER2
BY_ID = {c.id: c for c in CASES}
assert len(BY_ID) == len(CASES)

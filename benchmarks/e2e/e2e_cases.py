# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The e2e suite: one production distributed config per model variant.

Each case runs rank 0 of its full logical world on one GPU under the fake
process group (``--comm-backend fake``, ``NGPU`` = world size): real per-rank
shapes, collectives that do nothing, so a step is the rank's compute. With
pipeline parallelism the case runs the last stage (``FAKE_PP_RANK = pp - 1``),
which computes the loss. The recipes (``e2e_recipes/<case>.py``) are the verified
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

    @property
    def world(self) -> int:
        return self.pp * self.dp_replicate * self.dp_shard * self.cp * self.tp

    @property
    def fake_pp_rank(self) -> int | None:
        return self.pp - 1 if self.pp > 1 else None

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
        return s + (" (last stage)" if self.pp > 1 else "")


CASES = [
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
    Case("qwen3_8_flash_next_125b_a6b_text", "Qwen3.8 Flash-Next 125B-A6B", dp_shard=16, ep=16),
    Case("qwen4_35b_a3b", "Qwen4 35B-A3B", dp_shard=4, ep=4),
]

BY_ID = {c.id: c for c in CASES}

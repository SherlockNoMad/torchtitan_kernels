from dataclasses import replace

import torch
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mm_datasets import (
    MM_DATASETS,
    MMSamplePackingConfig,
)
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.config.transform import apply_transforms
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime
from torchtitan.models.kimi_k2_7.flavors import KIMI_K2_5_SPECIAL_TOKENS
from torchtitan_recipes.dist_moe import require_dist_moe
from torchtitan_recipes.tests.models.kimi_k2_7 import kimi_vl_a3b


def build():
    require_dist_moe()
    # Shared GPU: expandable segments (run_train.sh's default) avoid
    # allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Kimi-VL A3B (Moonlight 16B-A3B text tower + the 2D MoonViT that Kimi K2.5
    # also uses), recipe kimi_vl_a3b as is (EP 8 over FSDP 8, flex, seq 131072,
    # full remat), except:
    # - assets: no ./assets/hf/Kimi-VL-A3B here, so the in-repo test tokenizer
    #   with the K2.5 special tokens (as kimi_k2_5_debugmodel does);
    # - data: cc12m-test instead of cc12m, packed with MMSamplePackingConfig
    #   (the recipe feeds one image-text sample per 131072-token microbatch);
    # - a packed microbatch holds a few hundred images: raise the collator's
    #   image cap from 128 to 1024;
    # - routed experts on Dist-MoE (below).
    config = kimi_vl_a3b()
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.tokenizer = MultiModalTokenizer.Config(**KIMI_K2_5_SPECIAL_TOKENS)
    config.dataloader = replace(
        config.dataloader,
        dataset=MMSamplePackingConfig(dataset=MM_DATASETS["cc12m-test"]),
        collator=MultiModalCollator.Config(max_images_per_microbatch=1024),
    )
    config.training.num_tokens_per_train_step = -1
    # Routed experts on BF16 Dist-MoE (DistMoeTransform; Kimi-VL has no
    # production recipe, so no MXFP8 one to match). Runtime as the other
    # Dist-MoE recipes under full remat (qwen3_235b_a22b_dist_moe_ep32): no
    # activation slot, the annex recomputes expert intermediates. Under the
    # fake process group every EP peer routes like this rank, so this rank's 8
    # local experts (64 / EP 8) receive 8 copies of its own routes. Fit, at the
    # recipe's 131072 tokens (786432 balanced rows):
    # - 8x balanced (the EP degree, covers any routing): 143.5 GiB buffer,
    #   step peak 253 GiB allocated / 267 GiB reserved of 276.6 GiB, no room
    #   for another process on the GPU (attempt1_fit_scratch8_peak267gib.log);
    # - 2x held for all 8 steps (peak 166 GiB reserved), so routing here
    #   needs at most 2x balanced (probe_vl_scratch2.log);
    # - 4x (twice that bound): 78 GiB buffer, peak 201 GiB reserved
    #   (probe_vl_scratch4.log). Dist-MoE fails loudly on scratch overflow.
    config.dist_moe_runtime = DistMoeRuntime.Config(scratch_capacity_factor=4.0)
    config = apply_transforms(config, [DistMoeTransform()])
    return config

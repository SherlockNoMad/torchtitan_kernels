from dataclasses import replace

import dist_moe.api
import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode
from torchtitan.components.data.multimodal.mm_datasets import (
    MM_DATASETS,
    MMSamplePackingConfig,
)
from torchtitan.models.muse_spark import MUSE_SPARK_DEBUG_SPECIAL_TOKENS
from torchtitan.models.muse_spark.tokenizer import MuseSparkTokenizer
from torchtitan_recipes.sft.slake import (
    muse_spark_816b_a42b_slake_full_vision_lora_decoder_sft,
)


def build_config():
    """The recipe with the asset and data changes this machine needs."""
    # The SLAKE SFT recipe as is: FSDP 8 x EP 8 BF16 Dist-MoE (scratch 16),
    # 816B-A42B_mm (NaViT vision tower), flex attention with the FA4 backend,
    # seq len 4096, ViT/adapter/projection fully trained, LoRA rank 8 on the
    # decoder wqkv/wo/output_gate/w13/w2, remat saving attention.inner_attention
    # + Dist-MoE, local_compile of loss + dist_moe_padded_route_mask. World 8.
    config = muse_spark_816b_a42b_slake_full_vision_lora_decoder_sft()
    # Assets: no Muse Spark Open weights/tokenizer and no SLAKE here: the in-repo
    # test tokenizer with the debug special tokens, no checkpoint (random base
    # weights), and cc12m-test image-caption samples in place of SLAKE inside
    # the recipe's MMSamplePackingConfig (same collator, max 18 images per
    # microbatch, same vision processor).
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.tokenizer = MuseSparkTokenizer.Config(**MUSE_SPARK_DEBUG_SPECIAL_TOKENS)
    config.checkpointer = None
    packing = config.dataloader.dataset
    assert isinstance(packing, MMSamplePackingConfig)
    config.dataloader = replace(
        config.dataloader,
        dataset=replace(packing, dataset=MM_DATASETS["cc12m-test"]),
    )
    # Validation reads SLAKE's validation.json (not here) and does not run in
    # the profiled step 5 (freq 10).
    config.validator = None
    config.training.num_tokens_per_train_step = -1
    # scratch_capacity_factor is 16 >= the EP degree 8 (under the fake process
    # group every EP peer sends this rank's tokens).
    assert config.dist_moe_runtime.scratch_capacity_factor >= (
        config.parallelism.expert_parallel_degree
    )
    return config


def build():
    # run_train.sh's default allocator setting (run_capture.sh does not set it).
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    config = build_config()
    # Dist-MoE takes its eager path (Python callbacks); let it ignore the
    # capture's recording mode (see outputs/eager_ff/muse_spark_816b_a42b).
    return config

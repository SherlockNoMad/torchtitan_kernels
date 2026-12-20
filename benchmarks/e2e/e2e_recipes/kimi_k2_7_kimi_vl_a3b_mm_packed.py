from dataclasses import replace

from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mm_datasets import (
    MM_DATASETS,
    MMSamplePackingConfig,
)
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.models.kimi_k2_7.flavors import KIMI_K2_5_SPECIAL_TOKENS
from torchtitan_recipes.tests.models.kimi_k2_7 import kimi_vl_a3b


def build():
    # Kimi-VL A3B (Moonlight 16B-A3B text tower + the 2D MoonViT that Kimi K2.5
    # also uses), recipe kimi_vl_a3b as is (EP 8 over FSDP 8, flex, seq 131072,
    # full remat), except:
    # - assets: no ./assets/hf/Kimi-VL-A3B here, so the in-repo test tokenizer
    #   with the K2.5 special tokens (as kimi_k2_5_debugmodel does);
    # - data: cc12m-test instead of cc12m, packed with MMSamplePackingConfig
    #   (the recipe feeds one image-text sample per 131072-token microbatch);
    # - a packed microbatch holds a few hundred images: raise the collator's
    #   image cap from 128 to 1024.
    config = kimi_vl_a3b()
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.tokenizer = MultiModalTokenizer.Config(**KIMI_K2_5_SPECIAL_TOKENS)
    config.dataloader = replace(
        config.dataloader,
        dataset=MMSamplePackingConfig(dataset=MM_DATASETS["cc12m-test"]),
        collator=MultiModalCollator.Config(max_images_per_microbatch=1024),
    )
    config.training.num_tokens_per_train_step = -1
    return config

from dataclasses import replace
from typing import Any

import torch
from torchtitan.components.data.dataset import (
    DatasetMixConfig,
    SingleDatasetConfig,
    WeightedDataset,
)
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mm_datasets import (
    MM_DATASETS,
    MMSamplePackingConfig,
    VisionSampleProcessor,
)
from torchtitan.components.data.sources import IndexedJsonlSource
from torchtitan.models.muse_glimmer1_5 import MUSE_GLIMMER1_5_DEBUG_SPECIAL_TOKENS
from torchtitan.models.muse_glimmer1_5.tokenizer import MuseGlimmerTokenizer
from torchtitan_recipes.tests.models.muse_glimmer1_5 import muse_glimmer1_5_30b_mm


def _text_sample(
    sample: dict[str, Any], tokenizer, vision_processor
) -> dict[str, Any] | None:
    tokens = tokenizer.encode(sample["text"] + tokenizer.eos_token)
    if len(tokens) < 2:
        return None
    return {
        "input_ids": torch.tensor(tokens[:-1]),
        "labels": torch.tensor(tokens[1:]),
        "positions": torch.arange(len(tokens) - 1),
    }


def build():
    # Text-heavy variant of muse_glimmer1_5_30b_mm: the 30B_mm test recipe, the
    # in-repo test tokenizer, MMSamplePackingConfig packing, and an equal-weight
    # mix of text-only C4 documents (tests/assets/c4_test) and cc12m-test
    # image-caption samples. No video. Sizes gather_vision_embeds (whose
    # backward cost grows with the text tokens of a microbatch) and the ViT
    # points at a lower vision share. World size 64 (FSDP 64).
    config = muse_glimmer1_5_30b_mm()
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.tokenizer = MuseGlimmerTokenizer.Config(
        **MUSE_GLIMMER1_5_DEBUG_SPECIAL_TOKENS
    )
    text = SingleDatasetConfig(
        source=IndexedJsonlSource.Config(patterns=("tests/assets/c4_test/data.json",)),
        processor=VisionSampleProcessor.Config(sample_processor=_text_sample),
        post_filters=(lambda sample: sample is not None,),
    )
    config.dataloader = replace(
        config.dataloader,
        dataset=MMSamplePackingConfig(
            dataset=DatasetMixConfig(
                datasets=(
                    WeightedDataset(dataset=MM_DATASETS["cc12m-test"]),
                    WeightedDataset(dataset=text),
                )
            )
        ),
        collator=MultiModalCollator.Config(max_images_per_microbatch=128),
    )
    return config

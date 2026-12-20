import torch
from torchtitan.components.data import GrainDataLoader
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mm_datasets import (
    MM_DATASETS,
    MMSamplePackingConfig,
)
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.config.transform import apply_transforms
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.models.qwen3_8 import (
    QWEN3_8_SPECIAL_TOKENS,
    QWEN3_8_VISION_PROCESSOR_KWARGS,
)
from torchtitan.models.qwen3_8_flash_next import build_model_config
from torchtitan.models.qwen3_8_flash_next.attention import QSAIndexerLoss
from torchtitan_recipes.models.qwen3_8_flash_next import make_dist_muon_optimizer
import torchtitan_recipes.models.qwen3_8_flash_next as flash_next_recipes


def build():
    # Shared GPU: expandable segments avoid allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Variant of qwen3_8_flash_next_125b_a6b_text: the verified recipe
    # (FSDP16 + EP16, seq 4096, 16384 tokens per microbatch, full remat,
    # Dist-MoE, the gated-residual and QSA-teacher overrides) on the
    # multimodal 125B-A6B flavor (decoder + 27-layer ViT) with image-text
    # batches, assembled as qwen38_flash_next_debugmodel_mm does.
    # The recipe's only transform is DistMoeTransform: build without it, swap
    # in the multimodal model, optimizer and data, then apply it.
    apply_transforms_fn = flash_next_recipes.apply_transforms
    flash_next_recipes.apply_transforms = lambda config, transforms: config
    try:
        config = flash_next_recipes.qwen38_flash_next_125b_dist_moe()
    finally:
        flash_next_recipes.apply_transforms = apply_transforms_fn
    config.model = build_model_config(
        "125B-A6B",
        seq_len=config.model.max_context_length,
        parallelism=config.parallelism,
        indexer_loss=QSAIndexerLoss.Config(coeff=1.0, reduce_mesh="loss"),
    )
    # The DistMuon assignment is per decoder layer; the ViT falls to AdamW.
    config.optim.optimizer = make_dist_muon_optimizer(
        config.model, parallelism=config.parallelism, lr=1e-5
    )
    config.tokenizer = MultiModalTokenizer.Config(**QWEN3_8_SPECIAL_TOKENS)
    config.vision_processor = VisionProcessor.Config(**QWEN3_8_VISION_PROCESSOR_KWARGS)
    # Pack whole image-text documents (MMSamplePackingConfig; without it each
    # microbatch holds one sample and the ViT sees one image) up to the
    # recipe's 64 documents per microbatch (below the collator's 128-image
    # cap). cc12m streams from the HF hub; cc12m-test is a local shard of it
    # (32 samples, repeated by the dataloader).
    config.dataloader = GrainDataLoader.Config(
        max_num_documents=64,
        dataset=MMSamplePackingConfig(dataset=MM_DATASETS["cc12m-test"]),
        collator=MultiModalCollator.Config(),
        streaming_shuffle_buffer_size=128,
    )
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.training.num_tokens_per_train_step = -1
    config = apply_transforms_fn(config, [DistMoeTransform()])
    # Under the fake process group every EP peer sends this rank's tokens.
    config.dist_moe_runtime.scratch_capacity_factor = 16
    return config

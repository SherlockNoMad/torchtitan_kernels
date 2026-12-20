import torch
import torchtitan_recipes.models.qwen3_8_flash_next as flash_next_recipes


def build():
    # Shared GPU: expandable segments avoid allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Variant of qwen3_8_flash_next_125b_a6b_text: the verified recipe
    # (125B-A6B-text, FSDP16 + EP16, seq 4096, 16384 tokens per microbatch,
    # full remat, the gated-residual and QSA-teacher overrides) with the
    # stock all-to-all token dispatcher instead of Dist-MoE. The recipe's only
    # transform is DistMoeTransform; skip it while building.
    apply_transforms = flash_next_recipes.apply_transforms
    flash_next_recipes.apply_transforms = lambda config, transforms: config
    try:
        config = flash_next_recipes.qwen38_flash_next_125b_dist_moe()
    finally:
        flash_next_recipes.apply_transforms = apply_transforms
    config.dist_moe_runtime = None
    # The blocking all-to-all dispatcher cannot run in an accelerator graph
    # (the recipe enables graphs only with Dist-MoE); the capture runs eager
    # anyway.
    config.training.disable_accelerator_graphs = True
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.training.num_tokens_per_train_step = -1
    return config

import torch
from torchtitan_recipes.models.qwen3_8_flash_next import qwen38_flash_next_125b_dist_moe


def build():
    # GPU 2 is shared with other processes; expandable segments (run_train.sh's
    # default allocator setting) avoid allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Verified recipe: 125B-A6B-text, FSDP16 + EP16 (16 GPUs), seq 4096,
    # 16384 tokens per microbatch, full remat, Dist-MoE, recipe overrides.
    config = qwen38_flash_next_125b_dist_moe()
    # assets/hf/Qwen3.8-Flash-Next is not downloaded here (the e2e runner
    # drops the HF checkpoint load); the test tokenizer only changes token ids.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.training.num_tokens_per_train_step = -1
    if config.dist_moe_runtime is not None:
        config.dist_moe_runtime.scratch_capacity_factor = 16
    return config

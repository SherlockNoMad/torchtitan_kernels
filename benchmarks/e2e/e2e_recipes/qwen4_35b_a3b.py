import torch
from torchtitan_recipes.models.qwen4 import qwen4_35b_a3b


def build():
    # GPU 2 is shared with other processes; expandable segments (run_train.sh's
    # default allocator setting) avoid allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Verified recipe: 35B-A3B (text), FSDP4 + EP4 (4 GPUs), seq 4096,
    # 32768 tokens per microbatch, full remat, Dist-MoE, recipe overrides.
    config = qwen4_35b_a3b()
    # assets/hf/Qwen4-35B-A3B is not downloaded here (the e2e runner drops
    # the HF checkpoint load); the test tokenizer only changes token ids.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.training.num_tokens_per_train_step = -1
    if config.dist_moe_runtime is not None:
        config.dist_moe_runtime.scratch_capacity_factor = 4
    return config

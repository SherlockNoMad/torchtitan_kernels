import torch
from torchtitan_recipes.tests.models.qwen3_8 import qwen38_2_4t_a95b


def build():
    # GPU 2 is shared with other processes; expandable segments (run_train.sh's
    # default allocator setting) avoid allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Text-only test recipe at size: TP=4, EP=64, FSDP over the rest, varlen
    # attention, seq 262144, 1 x seq tokens per microbatch, full remat.
    config = qwen38_2_4t_a95b()
    # dp_shard=-1 resolves from the world: 1024 GPUs -> dp_shard=256 (EP=64
    # divides dp_shard * TP = 1024); 2.4T params x 16 B of param/grad/Adam
    # state -> ~37.5 GB per rank, leaving room for the 262144-token
    # microbatch's activations on one GPU.
    config.parallelism.data_parallel_shard_degree = 256
    # assets/hf/Qwen3.8-2.4T-A95B is not downloaded here; the test tokenizer
    # only changes token ids, not shapes.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.training.num_tokens_per_train_step = -1
    if config.dist_moe_runtime is not None:
        config.dist_moe_runtime.scratch_capacity_factor = 64
    return config

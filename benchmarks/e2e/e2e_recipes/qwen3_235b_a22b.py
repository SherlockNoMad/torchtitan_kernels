import torch
from torchtitan.models.qwen3 import build_model_config
from torchtitan_recipes.tests.models.qwen3 import qwen3_30b_a3b


def build():
    # GPU 2 is shared with ~150 GiB of other processes; expandable segments
    # (run_train.sh's default allocator setting) avoid ~12 GiB of fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # No verified 235B-A22B recipe exists; start from the qwen3 MoE recipe
    # (30B-A3B: FSDP over all ranks, seq 40960, 2 x seq tokens per microbatch,
    # full remat, varlen attention) and switch to the largest flavor.
    config = qwen3_30b_a3b()
    # A 235B MoE run shards experts: EP=8 (as qwen36_35b_a3b) inside
    # FSDP=64 over 64 GPUs (16 B of param/grad/Adam state per param ->
    # ~59 GB per rank).
    config.parallelism.data_parallel_shard_degree = 64
    config.parallelism.expert_parallel_degree = 8
    config.model = build_model_config("235B-A22B", parallelism=config.parallelism)
    # The stock all-to-all EP dispatcher syncs with the CPU (as in the EP
    # recipes qwen3_moe_debug / qwen36_35b_a3b); the e2e runner also sets
    # this, but only after the trainer config is validated.
    config.training.disable_accelerator_graphs = True
    # assets/hf/Qwen3-30B-A3B is not downloaded here; the test tokenizer only
    # changes token ids, not shapes.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.training.num_tokens_per_train_step = -1
    if config.dist_moe_runtime is not None:
        config.dist_moe_runtime.scratch_capacity_factor = 8
    return config

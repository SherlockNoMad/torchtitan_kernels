from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.gpt_oss import build_model_config
from torchtitan_recipes.tests.models.gpt_oss import gpt_oss_debugmodel


def build():
    # No verified 120b recipe: start from the gpt_oss_debugmodel test recipe
    # (varlen attention, seq len 2048, 8 x 2048 = 16384 tokens per DP rank, no
    # remat, AdamW) and switch it to the 120b flavor. Parallelism follows the
    # verified recipe of the closest MoE in size, qwen3_8_flash_next 125B-A6B:
    # EP 16 (8 of the 128 experts per rank).
    # Fit: that recipe's FSDP 16 OOMed here in step 1's forward (178 GiB in use
    # without remat, before grads and AdamW state, next to another process on
    # the GPU). FSDP 64 (world size 64) cuts rank 0's fp32 params + grads + AdamW
    # state from ~112 to ~28 GiB; compute shapes are unchanged.
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=64, expert_parallel_degree=16
    )
    # The debug model's 8 experts do not divide over EP 16: build the recipe with
    # its default parallelism, then swap in the 120b model and its parallelism.
    config = gpt_oss_debugmodel()
    config.parallelism = parallelism
    config.model = build_model_config(
        "120b", seq_len=config.model.max_context_length, parallelism=parallelism
    )
    config.loss.loss_fn.global_vocab_size = decoder_vocab_size(config.model)
    # The test recipe sets this from its parallelism (EP > 1 -> True: the
    # all-to-all dispatcher syncs with the CPU); redo it for EP 16.
    config.training.disable_accelerator_graphs = True
    config.training.num_tokens_per_train_step = -1
    return config

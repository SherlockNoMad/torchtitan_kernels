import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_recipes import inkling2


def build():
    # run_train.sh's default allocator setting (run_capture.sh does not set it).
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # No verified 2-mini recipe: build it like the inkling2_mini_debug test
    # recipe (inkling2.build_training_config with the test tokenizer and
    # c4_test; AdamW, remat saving all but routed w13, attention core and the
    # Mini message gates, FlexAttention, all-to-all EP) with the 2-mini flavor
    # (26.1B, 128 experts top-8, layers 6..17 visited 3 times).
    # Seq len 8192 = tokens per DP rank, as inkling2_2_small. Inkling 2
    # supports only FSDP + EP; world size 64 = FSDP 64 with EP 16 (8 experts
    # per rank, as gpt_oss_120b).
    parallelism = ParallelismConfig(expert_parallel_degree=16)
    config = inkling2.build_training_config(
        "2-mini",
        hf_assets_path="./tests/assets/tokenizer",
        dataset="c4_test",
        steps=10,
        warmup_steps=2,
        seq_len=8192,
        parallelism=parallelism,
    )
    config.training.num_tokens_per_train_step = -1
    return config

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_recipes import inkling2


def build():
    # run_train.sh's default allocator setting (run_capture.sh does not set it).
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # As inkling2__2_mini_ep16 (inkling2.build_training_config("2-mini") with
    # the test tokenizer and c4_test; AdamW, remat saving all but routed w13,
    # attention core and the Mini message gates, FlexAttention, seq len 8192 =
    # tokens per DP rank), varying EP: Inkling 2 supports only FSDP + EP; here
    # no EP (EP 1: all 128 experts on every rank, no all-to-all), FSDP 64
    # (world size 64, as inkling2__2_mini_ep16).
    parallelism = ParallelismConfig(expert_parallel_degree=1)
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

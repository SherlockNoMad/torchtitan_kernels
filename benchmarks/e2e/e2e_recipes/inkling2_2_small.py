import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_recipes import inkling2


def build():
    # run_train.sh's default allocator setting (run_capture.sh does not set it);
    # GPU 0 is shared with other processes.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # No verified 2-small recipe: build it like the inkling2_small_debug test
    # recipe (inkling2.build_training_config with the test tokenizer and
    # c4_test; AdamW, remat saving all but routed w13 and attention core,
    # FlexAttention, all-to-all EP), with the largest flavor, 2-small
    # (593.7B, 384 experts top-8; > 2-mini's 26.1B).
    # Seq len 8192 = tokens per DP rank: the per-GPU length used to size the
    # Small remat policy (commit deb5824d). Inkling 2 supports only FSDP + EP;
    # world size 256 = FSDP 256 with EP 64 (6 experts per rank), the EP degree
    # of the 671B and 816B MoE recipes.
    parallelism = ParallelismConfig(expert_parallel_degree=64)
    config = inkling2.build_training_config(
        "2-small",
        hf_assets_path="./tests/assets/tokenizer",
        dataset="c4_test",
        steps=10,
        warmup_steps=2,
        seq_len=8192,
        parallelism=parallelism,
    )
    config.training.num_tokens_per_train_step = -1
    return config

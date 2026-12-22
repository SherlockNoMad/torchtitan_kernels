import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime
from torchtitan_recipes import inkling2
from torchtitan_recipes.dist_moe import require_dist_moe

_EP = 64


def build():
    require_dist_moe()
    # run_train.sh's default allocator setting (run_capture.sh does not set it);
    # the GPUs are shared with other processes.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # No verified 2-small recipe: build it like the inkling2_small_debug test
    # recipe (inkling2.build_training_config with the test tokenizer and
    # c4_test; AdamW, remat saving all but routed w13 and attention core,
    # FlexAttention), with the largest flavor, 2-small (593.7B, 384 experts
    # top-8; > 2-mini's 26.1B), and the routed experts on BF16 Dist-MoE
    # (DistMoeTransform; no Inkling 2 production recipe runs MXFP8 Dist-MoE).
    # Seq len 8192 = tokens per DP rank: the per-GPU length used to size the
    # Small remat policy (commit deb5824d). Inkling 2 supports only FSDP + EP;
    # world size 256 = FSDP 256 with EP 64 (6 experts per rank), the EP degree
    # of the 671B and 816B MoE recipes.
    parallelism = ParallelismConfig(expert_parallel_degree=_EP)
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
    # build_training_config turns accelerator graphs off (at EP > 1 its
    # all-to-all dispatcher syncs with the CPU); Dist-MoE captures.
    config.training.disable_accelerator_graphs = False
    # Dist-MoE has no routed w13 region for the remat policy to recompute;
    # with no activation slot the annex recomputes the expert intermediates
    # itself, as the policy's w13 recompute did. Under the fake process group
    # every EP peer routes like this rank, so this rank's experts receive
    # far more than the balanced share. Fit:
    # - 10x balanced scratch (25 GiB) overflowed in step 1: this rank's 6
    #   experts received 24x the balanced rows (1572864 rows;
    #   small_attempt1_scratch10_overflow.log);
    # - so size scratch at the EP degree; the annex caps it at the most 6
    #   local experts can receive (every token's routes, 48x balanced:
    #   121.5 GiB). It fits: the step peaks at 212.6 GiB reserved (195.2 GiB
    #   allocated) with accelerator graphs, at the recipe's 8192 tokens.
    config.dist_moe_runtime = DistMoeRuntime.Config(scratch_capacity_factor=_EP)
    config = apply_transforms(config, [DistMoeTransform()])
    return config

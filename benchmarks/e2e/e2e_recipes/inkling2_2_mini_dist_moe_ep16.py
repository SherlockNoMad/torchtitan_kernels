import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime
from torchtitan_recipes import inkling2
from torchtitan_recipes.dist_moe import require_dist_moe

_EP = 16
_SEQ_LEN = 8192


def build():
    require_dist_moe()
    # run_train.sh's default allocator setting (run_capture.sh does not set it).
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # No verified 2-mini recipe: build it like the inkling2_mini_debug test
    # recipe (inkling2.build_training_config with the test tokenizer and
    # c4_test; AdamW, remat saving all but routed w13, attention core and the
    # Mini message gates, FlexAttention) with the 2-mini flavor (26.1B, 128
    # experts top-8, layers 6..17 visited 3 times), and the routed experts on
    # BF16 Dist-MoE (DistMoeTransform; no Inkling 2 production recipe runs
    # MXFP8 Dist-MoE). Seq len 8192 = tokens per DP rank, as
    # inkling2_2_small_dist_moe_ep64. Inkling 2 supports only FSDP + EP; world
    # size 64 = FSDP 64 with EP 16 (8 experts per rank).
    parallelism = ParallelismConfig(expert_parallel_degree=_EP)
    config = inkling2.build_training_config(
        "2-mini",
        hf_assets_path="./tests/assets/tokenizer",
        dataset="c4_test",
        steps=10,
        warmup_steps=2,
        seq_len=_SEQ_LEN,
        parallelism=parallelism,
    )
    config.training.num_tokens_per_train_step = -1
    # Dist-MoE has no routed w13 region for the remat policy to recompute;
    # the annex recomputes the expert intermediates itself when its
    # activation slot holds only the saved inputs, as the policy's w13
    # recompute did. Under the fake process group every EP peer routes like
    # this rank, so size scratch at the EP degree: 8 local experts can
    # receive every route, 16x balanced (20.25 GiB; 8 steps used 10.1 GiB).
    # Activation slot: the runtime plans one saved [T, D] BF16 input per
    # Dist-MoE module per forward (24), but the loop runs the core layers'
    # modules 3 times, 48 calls per forward. At the planned 0.84 GiB the slot
    # overflowed by 0.84 GiB and the annex's check (which torchtitan does not
    # run) reported corrupted numerics
    # (mini_attempt1_slot_overflow_probe.log; loss and grad norm were still
    # bitwise those of a large enough slot, as the spill landed in unused
    # scratch). Size the slot for every call's input (1.69 GiB): in 8 steps
    # it filled exactly, every call recomputing its intermediates, with no
    # overflow (mini_attempt3_recipe_slot_probe.log). The step peaks at 59.8
    # GiB reserved with accelerator graphs.
    loop = config.model.loop
    num_moe_calls = len(config.model.layers) + (loop.end - loop.start) * (
        loop.passes - 1
    )
    config.dist_moe_runtime = DistMoeRuntime.Config(
        scratch_capacity_factor=_EP,
        activation_slot_bytes=num_moe_calls * _SEQ_LEN * config.model.dim * 2,
    )
    config = apply_transforms(config, [DistMoeTransform()])
    return config

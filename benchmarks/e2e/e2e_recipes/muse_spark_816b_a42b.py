import dist_moe.api
import torch
from torchtitan_recipes.models.muse_spark import (
    muse_spark_816b_a42b_dist_moe_bf16_spmd_64_fake,
)


def build():
    # run_train.sh's default allocator setting (run_capture.sh does not set it);
    # GPU 0 is shared with other processes, and the recipe peaks near 247 GiB.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Verified FakePG twin of the 64-GPU recipe: DP 8 x CP 8 = 64, EP 64,
    # seq len 32768 (4096 per rank after CP), BF16 Dist-MoE, FA4 varlen with
    # K/V all-gather CP, remat saving attention + Dist-MoE regions, AdamW
    # moments offloaded to host. The _fake variant already uses the test
    # tokenizer, c4_test and round-robin routing.
    config = muse_spark_816b_a42b_dist_moe_bf16_spmd_64_fake()
    config.training.num_tokens_per_train_step = -1
    # Under the fake process group every EP peer sends this rank's tokens.
    config.dist_moe_runtime.scratch_capacity_factor = (
        config.parallelism.expert_parallel_degree
    )
    # Per-group accelerator graphs require accelerator graphs, which the capture
    # disables (it records eager ops); without this the step would still be
    # wrapped in a graph.
    config.training.accelerator_graph_per_microbatch_group = False
    # Muse's routed experts pass an output_postprocess module (input-scaled
    # gain norm) that Dist-MoE calls from Python inside its orchestration, so
    # Dist-MoE takes its eager path (_Bf16Autograd) -- the path production runs
    # too. That path raises "require eager execution" whenever any
    # TorchDispatchMode is active, treating it as tracing; the capture's
    # recording mode runs every op eagerly, so let Dist-MoE ignore that one
    # mode. Its kernels then launch outside any recorded ATen op and count as
    # outside_graph_ms; the postprocess's ATen ops are recorded.
    return config

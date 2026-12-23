import dist_moe.api
import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode
from torchtitan_recipes.models.muse_spark import (
    muse_spark_816b_a42b_dist_moe_bf16_spmd_256_fake,
)


def build():
    # run_train.sh's default allocator setting (run_capture.sh does not set it);
    # the GPUs are shared with other processes.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Verified FakePG twin of the 256-GPU recipe as is: BF16 Dist-MoE (EP 64),
    # Flex-Flash attention (use_flex_flash_attention) with K/V all-gather CP,
    # TP 4 with sequence parallel (synchronous TP: the FakePG twin leaves async
    # TP off), remat saving attention.inner_attention + Dist-MoE regions. The
    # _fake variant already uses the test tokenizer, c4_test and round-robin
    # routing.
    config = muse_spark_816b_a42b_dist_moe_bf16_spmd_256_fake()
    config.training.num_tokens_per_train_step = -1
    # Under the fake process group every EP peer sends this rank's tokens.
    config.dist_moe_runtime.scratch_capacity_factor = (
        config.parallelism.expert_parallel_degree
    )
    # Per-group accelerator graphs require accelerator graphs, which the capture
    # disables (it records eager ops).
    config.training.accelerator_graph_per_microbatch_group = False
    # Muse's routed experts pass an output_postprocess callback, so Dist-MoE
    # takes its eager path (_Bf16Autograd), as in production. That path raises
    # "require eager execution" whenever any TorchDispatchMode is active; the
    # capture's recording mode runs every op eagerly, so let Dist-MoE ignore
    # that one mode (as in outputs/eager_ff/muse_spark_816b_a42b). Its fused
    # kernels then launch outside any recorded ATen op (outside_graph_ms).
    return config

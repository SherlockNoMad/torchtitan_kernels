from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.deepseek_v4 import build_model_config

from torchtitan_recipes.tests.models.deepseek_v4 import deepseek_v4_pro


def build():
    # No verified production recipe ships for deepseek_v4_pro; start from the
    # test recipe (DistMuon + AdamW, seq 4096, one 4096-token microbatch per DP
    # rank, no activation remat, flavor attention).
    config = deepseek_v4_pro()
    # The test recipe has no parallel degrees (EP 1 on one GPU cannot hold the
    # ~1.6T model). DistMuon requires TP 1 and PP 1, so use the 512-GPU PP1
    # layout of the sibling Kimi K3 GB300 recipes: FSDP 512 with EP 64
    # (384 experts -> 6 per rank). Model sharding depends on the degrees, so
    # rebuild the model config; the DistMuon layouts depend only on shapes.
    config.parallelism = ParallelismConfig(
        data_parallel_shard_degree=512,
        expert_parallel_degree=64,
    )
    config.model = build_model_config(
        "deepseek_v4_pro",
        seq_len=config.model.max_context_length,
        parallelism=config.parallelism,
    )
    config.training.num_tokens_per_train_step = -1
    # Fit: without PP (DistMuon forbids it) rank 0 holds all 61 layers, and with
    # the recipe's activation_remat=None step 1's forward OOMed at 249 GiB
    # allocated by this process (run_capture.attempt1_oom_no_remat.log). Use full
    # activation remat, as the sibling 1T Kimi K2.5 recipe does.
    config.activation_remat = FullActivationRematConfig()
    # As the sibling debug recipes do for EP > 1: the stock all-to-all dispatcher
    # syncs with the CPU, so the config rejects accelerator graphs at build time
    # (the e2e runner sets them per run, after construction).
    config.training.disable_accelerator_graphs = True
    return config

from torchtitan.components.optim import AdamW, OptimizersContainer
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.models.deepseek_v4 import build_model_config

from torchtitan_recipes.tests.models.deepseek_v4 import deepseek_v4_pro


def build():
    # Test recipe deepseek_v4_pro (no production recipe ships): seq 4096, one
    # 4096-token microbatch per DP rank, no activation remat.
    config = deepseek_v4_pro()
    # Layout: the TP + SP + EP layout the DeepSeek V4 integration test runs
    # (deepseek_v4_debugmodel_fsdp2_tp2_ep2_pp2) at 512 GPUs: dp_shard 64 x
    # TP 8 (SP on), EP 64 borrowed from dp_shard x TP (edp_shard 8; 384
    # experts -> 6 per rank, as the FSDP512 x EP64 capture). No PP: DeepSeek V4
    # rejects PP on a fake process group. Model sharding depends on TP/EP, so
    # rebuild the model config.
    config.parallelism = ParallelismConfig(
        data_parallel_shard_degree=64,
        tensor_parallel_degree=8,
        expert_parallel_degree=64,
    )
    config.model = build_model_config(
        "deepseek_v4_pro",
        seq_len=config.model.max_context_length,
        parallelism=config.parallelism,
    )
    # DistMuon requires TP 1 (_DeepSeekV4TrainerConfig); use the integration
    # test's AdamW. The optimizer runs outside the captured forward/backward.
    config.optim.optimizer = OptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=r".*", lr=8e-4, fused=False)]
    )
    config.training.num_tokens_per_train_step = -1
    # Fit: even with TP 8 the recipe's activation_remat=None OOMed in step 1's
    # forward with 140 GiB allocated by this process while other processes held
    # the rest (run_capture.no_remat_attempt2_oom.log; the indexer/compressor glue is not
    # TP-sharded). Use the trainer's default remat (saves every model-declared
    # region, e.g. each Linear output, and recomputes the rest); the FSDP512 x
    # EP64 capture already covers full remat.
    config.activation_remat = DefaultActivationRematConfig()
    # As the sibling debug recipes do for EP > 1: the stock all-to-all
    # dispatcher syncs with the CPU, so the config rejects accelerator graphs.
    config.training.disable_accelerator_graphs = True
    return config

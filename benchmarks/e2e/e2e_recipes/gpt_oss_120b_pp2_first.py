from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.gpt_oss import build_model_config
from torchtitan_recipes.tests.models.gpt_oss import gpt_oss_debugmodel


def build():
    # PP as in the gpt_oss_pp+fsdp+ep+sacop B200 integration test
    # (gpt_oss_debugmodel_fsdp4_pp2_ep4_sac): varlen attention, PP 2 with
    # Interleaved1F1B (4 stages, two per PP rank), the default
    # activation remat (all saved but the routed w13), AdamW. Scaled to world
    # size 64 = dp_shard 32 x PP 2, EP 16 (as gpt_oss_120b), 120b flavor, seq
    # len 2048, 16384 tokens per microbatch per DP rank (as gpt_oss_120b).
    # Capture: one round of PP-degree microbatches, the minimum Interleaved1F1B
    # accepts. This dir is the first PP stage (FAKE_PP_RANK=0).
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=32,
        expert_parallel_degree=16,
        pipeline_parallel_degree=2,
        pipeline_parallel_schedule="Interleaved1F1B",
        num_pp_microbatches=2,
    )
    # The debug model's 8 experts do not divide over EP 16: build the recipe with
    # its default parallelism, then swap in the 120b model and its parallelism.
    config = gpt_oss_debugmodel()
    config.parallelism = parallelism
    config.model = build_model_config(
        "120b", seq_len=config.model.max_context_length, parallelism=parallelism
    )
    config.loss.loss_fn.global_vocab_size = decoder_vocab_size(config.model)
    config.activation_remat = DefaultActivationRematConfig()
    # The test recipe sets this from its parallelism (EP > 1 -> True).
    config.training.disable_accelerator_graphs = True
    config.training.num_tokens_per_train_step = -1
    return config

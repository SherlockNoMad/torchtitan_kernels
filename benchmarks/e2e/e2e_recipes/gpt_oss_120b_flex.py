from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.gpt_oss import build_model_config
from torchtitan_recipes.tests.models.gpt_oss import gpt_oss_debugmodel_flex


def build():
    # gpt_oss_120b (FSDP 64 x EP 16, seq len 2048, 16384 tokens per DP rank, no
    # remat, AdamW) with the FlexAttention backend of the gpt_oss_debugmodel_flex
    # test recipe instead of varlen: sliding-window layers run
    # SlidingWindowFlexInnerAttention, the sinks consume Flex's lse.
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=64, expert_parallel_degree=16
    )
    # The debug model's 8 experts do not divide over EP 16: build the recipe with
    # its default parallelism, then swap in the 120b model and its parallelism.
    config = gpt_oss_debugmodel_flex()
    config.parallelism = parallelism
    config.model = build_model_config(
        "120b",
        seq_len=config.model.max_context_length,
        attn_backend="flex",
        parallelism=parallelism,
    )
    config.loss.loss_fn.global_vocab_size = decoder_vocab_size(config.model)
    # The test recipe sets this from its parallelism (EP > 1 -> True).
    config.training.disable_accelerator_graphs = True
    config.training.num_tokens_per_train_step = -1
    return config

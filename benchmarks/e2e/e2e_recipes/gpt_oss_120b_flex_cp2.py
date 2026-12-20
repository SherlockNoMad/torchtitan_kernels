from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms, ContextParallelTransform
from torchtitan.distributed.context_parallel import PTRRFlexAttentionCPLoadBalancer
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    SlidingWindowFlexInnerAttention,
)
from torchtitan.models.common.attention.cp_attention import (
    AllGatherKVFlexInnerAttention,
    AllGatherKVSlidingWindowFlexInnerAttention,
)
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.gpt_oss import build_model_config
from torchtitan_recipes.tests.models.gpt_oss import gpt_oss_debugmodel_flex


_SEQ_LEN = 32768


def build():
    # CP as in the gpt_oss_pp+fsdp+cp+ep+sacop integration test: FlexAttention,
    # CP 2 with K/V all-gather (AllGatherKV[SlidingWindow]FlexInnerAttention)
    # and the PTRR load balancer. World size 64 = dp_shard 32 x CP 2, EP 16 (as
    # gpt_oss_120b), 120b flavor, no remat, AdamW (test recipe defaults).
    # Long context is what CP is for: seq len 32768, one 32768-token sequence
    # per DP rank, so each GPU holds 16384 tokens, as many as in gpt_oss_120b.
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=32,
        context_parallel_degree=2,
        context_parallel_load_balancer=PTRRFlexAttentionCPLoadBalancer.Config(),
        expert_parallel_degree=16,
    )
    # The debug model's 8 experts do not divide over EP 16: build the recipe with
    # its default parallelism, then swap in the 120b model and its parallelism.
    config = gpt_oss_debugmodel_flex()
    config.parallelism = parallelism
    config.model = build_model_config(
        "120b", seq_len=_SEQ_LEN, attn_backend="flex", parallelism=parallelism
    )
    config.loss.loss_fn.global_vocab_size = decoder_vocab_size(config.model)
    config.training.num_tokens_per_microbatch_per_dp_rank = _SEQ_LEN
    # The test recipe sets this from its parallelism (EP > 1 -> True).
    config.training.disable_accelerator_graphs = True
    config.training.num_tokens_per_train_step = -1
    config = apply_transforms(
        config,
        [
            ContextParallelTransform(
                inner_attention_map={
                    FlexInnerAttention: AllGatherKVFlexInnerAttention,
                    SlidingWindowFlexInnerAttention: (
                        AllGatherKVSlidingWindowFlexInnerAttention
                    ),
                }
            )
        ],
    )
    return config

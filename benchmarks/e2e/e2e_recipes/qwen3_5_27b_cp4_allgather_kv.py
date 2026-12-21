import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config.transform import apply_transforms, ContextParallelTransform
from torchtitan.distributed.context_parallel import HeadTailCPLoadBalancer
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.attention.cp_attention import (
    AllGatherKVFlexInnerAttention,
)
from torchtitan.models.common.attention.cp_gdn import ContextParallelInnerGDN
from torchtitan.models.common.attention.gdn import InnerGDN
from torchtitan.models.qwen3_5 import build_model_config
from torchtitan_recipes.tests.models.qwen3_6 import qwen36_27b


def build():
    # Shared GPU: expandable segments avoid allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    FlexInnerAttention.inductor_configs["max_autotune"] = False
    FlexInnerAttention.inductor_configs["coordinate_descent_tuning"] = False
    # Dense 27B text decoder (qwen3_5 "27B" == the qwen3_6/qwen3_8 27B decoder)
    # from the qwen36_27b recipe (TP=4, flex, seq 262144, 4 x seq tokens per
    # microbatch, full remat) plus context parallelism: CP=4 with all-gather
    # K/V flex attention, head-tail load balancing and Attention Gym native CP
    # GDN, the composition of the qwen35_debugmodel_mm_allgather_kv_cp2 test.
    # dp_shard=2 x CP4 x TP4 = 32 GPUs (FSDP over dp_shard x CP = 8:
    # 27B x 16 B / (8 x TP4) ~= 13.5 GB per rank).
    config = qwen36_27b()
    config.parallelism.data_parallel_shard_degree = 2
    config.parallelism.context_parallel_degree = 4
    config.parallelism.context_parallel_load_balancer = HeadTailCPLoadBalancer.Config()
    config.model = build_model_config(
        "27B", attn_backend="flex", parallelism=config.parallelism
    )
    config.tokenizer = HuggingFaceTokenizer.Config()
    config.vision_processor = None
    config.dataloader = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
    )
    config.hf_assets_path = "./tests/assets/tokenizer"
    # The recipe's 4 x seq (1048576) tokens per DP rank fit with CP4: each
    # rank holds 262144 tokens (65536 per rank in the TP sequence-parallel
    # regions).
    config.training.num_tokens_per_train_step = -1
    config = apply_transforms(
        config,
        [
            ContextParallelTransform(
                inner_attention_map={
                    FlexInnerAttention: AllGatherKVFlexInnerAttention,
                    InnerGDN: ContextParallelInnerGDN,
                }
            )
        ],
    )
    return config

import torch
from torchtitan.components.data import GrainDataLoader
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mm_datasets import (
    MM_DATASETS,
    MMSamplePackingConfig,
)
from torchtitan.models.common.attention.attention import FlexInnerAttention
from torchtitan_recipes.tests.models.qwen3_6 import qwen36_35b_a3b


def build():
    # Shared GPU: expandable segments avoid allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Flex max_autotune search at 262144 tokens runs for over an hour; disable
    # only the search (same flex ops, Inductor's default tile configs).
    FlexInnerAttention.inductor_configs["max_autotune"] = False
    FlexInnerAttention.inductor_configs["coordinate_descent_tuning"] = False
    # Test recipe at size, multimodal as shipped (qwen3_6_35b_a3b captured the
    # text-only decoder): 35B-A3B MoE decoder + ViT, TP=2, EP=8, FSDP over the
    # rest, flex (ViT: varlen), seq 262144, full remat, all-to-all dispatcher.
    # Smallest world the degrees allow: dp_shard=4 (8 GPUs).
    config = qwen36_35b_a3b()
    config.parallelism.data_parallel_shard_degree = 4
    config.hf_assets_path = "./tests/assets/tokenizer"
    # Data: the recipe's loader puts ONE image-text sample in each microbatch
    # (multimodal sample packing is opt-in): 99.85% of a 262144-token
    # microbatch is one padding document whose causal flex attention took 86%
    # of the step (capture qwen3_6_35b_a3b__mm_unpacked_as_shipped). Pack
    # whole image-text documents (MMSamplePackingConfig, as the SLAKE SFT
    # recipe) so the microbatch is image-text tokens like the text captures'
    # packed C4, with the image cap raised to what fits (as SLAKE does:
    # tokens // shortest sample; a cc12m sample is >= 64 image tokens + text).
    # cc12m streams from the HF hub; cc12m-test is a local shard of it (32
    # samples, repeated by the dataloader).
    num_tokens = config.model.max_context_length
    config.dataloader = GrainDataLoader.Config(
        dataset=MMSamplePackingConfig(dataset=MM_DATASETS["cc12m-test"]),
        collator=MultiModalCollator.Config(max_images_per_microbatch=num_tokens // 64),
        streaming_shuffle_buffer_size=128,
    )
    # 4 x seq tokens OOMed the text-only capture in the loss; use 1 x seq.
    config.training.num_tokens_per_microbatch_per_dp_rank = num_tokens
    config.training.num_tokens_per_train_step = -1
    return config

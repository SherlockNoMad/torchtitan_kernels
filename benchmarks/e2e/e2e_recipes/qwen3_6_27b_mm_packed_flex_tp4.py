import torch
from torchtitan.components.data import GrainDataLoader
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mm_datasets import (
    MM_DATASETS,
    MMSamplePackingConfig,
)
from torchtitan.models.common.attention.attention import FlexInnerAttention
from torchtitan_recipes.tests.models.qwen3_6 import qwen36_27b


def build():
    # Shared GPU: expandable segments avoid allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Flex max_autotune + coordinate-descent search at 262144 tokens runs for
    # over an hour (see qwen3_5_397b_a17b); disable only the search.
    FlexInnerAttention.inductor_configs["max_autotune"] = False
    FlexInnerAttention.inductor_configs["coordinate_descent_tuning"] = False
    # Test recipe at size, multimodal as shipped: Qwen3.6-27B dense decoder +
    # 27-layer ViT, TP=4 (n_kv_heads=4), FSDP over the rest, flex attention
    # (ViT: varlen), seq 262144, full remat. qwen38_27b is the same recipe and
    # the same _27b flavor factory, so this capture covers both.
    # dp_shard=-1 -> 8 (32 GPUs): 27B x 16 B of param/grad/Adam state / 32
    # ~= 13.5 GB per rank.
    config = qwen36_27b()
    config.parallelism.data_parallel_shard_degree = 8
    # assets/hf/Qwen3.6-27B is not downloaded here; the test tokenizer has the
    # same multimodal special tokens and only changes token ids.
    config.hf_assets_path = "./tests/assets/tokenizer"
    # Data: the recipe's loader puts ONE image-text sample in each microbatch
    # (multimodal sample packing is opt-in), leaving > 99% of the 262144
    # tokens as one padding document whose causal flex attention dominates
    # the step (see qwen3_6_35b_a3b__mm_unpacked_as_shipped). Pack whole
    # image-text documents (MMSamplePackingConfig, as the SLAKE SFT recipe)
    # with the image cap raised to what fits (tokens // shortest sample; a
    # cc12m sample is >= 64 image tokens + text). cc12m streams from the HF
    # hub; cc12m-test is a local shard of it (32 samples, repeated).
    num_tokens = config.model.max_context_length
    config.dataloader = GrainDataLoader.Config(
        dataset=MMSamplePackingConfig(dataset=MM_DATASETS["cc12m-test"]),
        collator=MultiModalCollator.Config(max_images_per_microbatch=num_tokens // 64),
        streaming_shuffle_buffer_size=128,
    )
    # The recipe's 4 x seq (1048576) tokens per microbatch keeps 64 layer
    # inputs of 1048576 x 5120 / TP4 bf16 (~168 GB) under full remat, more than
    # one GB300 next to other processes. Use 1 x seq (262144), as the other
    # qwen3_5-architecture captures.
    config.training.num_tokens_per_microbatch_per_dp_rank = num_tokens
    config.training.num_tokens_per_train_step = -1
    return config

import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.config.transform import apply_transforms, ContextParallelTransform
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.attention.cp_attention import (
    AllGatherKVFlexInnerAttention,
)
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.llama3 import build_model_config

from torchtitan_recipes.models.llama3 import llama3_70b


def build():
    # Shared GPU: expandable segments (run_train.sh's default) avoid
    # allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Base: the verified llama3_70b recipe (TP 8 + SP, FSDP over the rest,
    # full remat, seq 131072, bf16) switched to 405B, with the context-parallel
    # layout of the llama3 FSDP+TP+CP integration test
    # (llama3_debugmodel_fsdp2_tp2_cp2): flex attention and CP through
    # AllGatherKVFlexInnerAttention. World 512 = TP 8 x CP 4 x dp_shard 16,
    # so FSDP still shards over 64 (dp_shard x CP) ranks as in the
    # existing llama3_405b capture (TP 8 x FSDP 64, varlen, no CP).
    config = llama3_70b()
    config.parallelism.context_parallel_degree = 4
    config.parallelism.data_parallel_shard_degree = 16
    config.model = build_model_config(
        "405B", parallelism=config.parallelism, attn_backend="flex"
    )
    config.loss.loss_fn.global_vocab_size = decoder_vocab_size(config.model)
    config = apply_transforms(
        config,
        [
            ContextParallelTransform(
                inner_attention_map={FlexInnerAttention: AllGatherKVFlexInnerAttention}
            )
        ],
    )
    # Fit: one 131072-token row per DP rank (as the llama3_405b capture; the
    # 70B recipe's 8 rows keep 8x the remat block inputs). With CP 4 each rank
    # runs 32768 of those tokens. Flex takes no document capacity.
    config.training.num_tokens_per_microbatch_per_dp_rank = (
        config.model.max_context_length
    )
    config.dataloader.max_num_documents = None
    # Assets: no ./assets/hf/Llama-3.1-* tokenizer and no allenai/c4 access
    # here; the test tokenizer and c4_test only change token ids.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    config.training.num_tokens_per_train_step = -1
    return config

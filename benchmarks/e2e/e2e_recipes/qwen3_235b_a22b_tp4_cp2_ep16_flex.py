import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.config.transform import apply_transforms, ContextParallelTransform
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.attention.cp_attention import (
    AllGatherKVFlexInnerAttention,
)
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.qwen3 import build_model_config

from torchtitan_recipes.tests.models.qwen3 import qwen3_30b_a3b


def build():
    # Shared GPU: expandable segments (run_train.sh's default) avoid
    # allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # No verified 235B-A22B recipe exists. Start from the qwen3 MoE recipe
    # (30B-A3B: full remat, seq 40960, 2 x seq tokens per DP rank, all-to-all
    # EP dispatcher, bf16) and use the layout of the qwen3 MoE FSDP+TP+CP+EP
    # integration test (qwen3_debugmodel_moe_param_groups_fsdp2_tp2_cp2_ep8):
    # TP with SP, CP through AllGatherKVFlexInnerAttention, flex attention,
    # EP borrowed from dp_shard x CP x TP. At 235B: world 128 = dp_shard 16 x
    # CP 2 x TP 4, EP 16 (8 experts per rank). The existing qwen3_235b_a22b
    # capture is FSDP 64 x EP 8, varlen, no TP/CP.
    config = qwen3_30b_a3b()
    config.parallelism.data_parallel_shard_degree = 16
    config.parallelism.tensor_parallel_degree = 4
    config.parallelism.context_parallel_degree = 2
    config.parallelism.expert_parallel_degree = 16
    config.model = build_model_config(
        "235B-A22B", parallelism=config.parallelism, attn_backend="flex"
    )
    config.loss.loss_fn.global_vocab_size = decoder_vocab_size(config.model)
    # The stock all-to-all EP dispatcher syncs with the CPU (as in the EP
    # recipe qwen3_moe_debug); configure_e2e also sets this, but only
    # after apply_transforms has validated the config.
    config.training.disable_accelerator_graphs = True
    config = apply_transforms(
        config,
        [
            ContextParallelTransform(
                inner_attention_map={FlexInnerAttention: AllGatherKVFlexInnerAttention}
            )
        ],
    )
    # Flex takes no document capacity (as the integration test).
    config.dataloader.max_num_documents = None
    # Assets: no ./assets/hf/Qwen3-30B-A3B tokenizer and no allenai/c4 access
    # here; the test tokenizer and c4_test only change token ids.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    config.training.num_tokens_per_train_step = -1
    return config

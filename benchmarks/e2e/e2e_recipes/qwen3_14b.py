import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS

from torchtitan_recipes.models.qwen3 import qwen3_14b


def build():
    # Shared GPU: expandable segments (run_train.sh's default) avoid
    # allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Verified recipe: Qwen3 14B (dense, QK-norm), FSDP over all ranks (8 GPUs
    # here, one node), full remat, varlen attention, seq 40960, 4 x seq
    # (163840) tokens per microbatch, bf16. Unchanged except for assets.
    config = qwen3_14b()
    # Assets: no ./assets/hf/Qwen3-14B tokenizer and no allenai/c4 access
    # here; the test tokenizer and c4_test only change token ids.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    config.training.num_tokens_per_train_step = -1
    return config

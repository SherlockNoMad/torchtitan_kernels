from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan_recipes.models.muse_glimmer import muse_glimmer_30b


def build():
    # Verified muse_glimmer_30b recipe as is: FSDP over all ranks, varlen
    # attention, seq len 16384, 16384 tokens per DP rank, full remat, AdamW.
    # Run with world size 64 (FSDP 64), a pretraining-scale data-parallel degree.
    config = muse_glimmer_30b()
    # Assets: no ./assets/hf/Muse-Glimmer-30B tokenizer and no allenai/c4 access
    # on this machine; use the in-repo test tokenizer and the local C4 sample
    # (token ids stay below the 202048 vocab; documents are C4 documents).
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    config.training.num_tokens_per_train_step = -1
    return config

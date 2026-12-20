import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS

from torchtitan_recipes.tests.models.llama3 import llama3_8b_mxfp8


def build():
    # Shared GPU: expandable segments (run_train.sh's default) avoid
    # allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Recipe: llama3_8b + llama3_mxfp8_linear_transform (every block linear
    # in MXFP8; wqkv and w2 save their inputs for backward in MXFP8). FSDP over
    # all ranks (8 GPUs here, one node), default remat, varlen attention, one
    # seq_len row per DP rank.
    # seq_len 16384 instead of the flavor's 131072: the default remat policy
    # keeps several MB per token over 32 layers (~500 GB at 131072 tokens in
    # bf16). With varlen document masking over C4 documents the per-token work
    # (and the glue share) does not depend on the row length.
    config = llama3_8b_mxfp8(seq_len=16384)
    # Assets: no ./assets/hf/Llama-3.1-8B tokenizer and no allenai/c4 access
    # here; the test tokenizer and c4_test only change token ids.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    config.training.num_tokens_per_train_step = -1
    return config

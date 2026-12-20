from dataclasses import replace

import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS

from torchtitan_recipes.data import FixedLengthDocumentsConfig
from torchtitan_recipes.perf_benchmark.pretrain import deepseek_v3_671b_mlperf_256gpu


def build():
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # The MLPerf recipe as is: FSDP 256 x EP 64 (no PP), all-to-all dispatcher,
    # one MTP layer (MTPLossWrapper, scale 0.1), router aux loss coeff 0.01,
    # seq 4096, one 4096-token row per microbatch, remat saving every region
    # except the dense FFN of layers 0-2, AdamW. World size 256.
    config = deepseek_v3_671b_mlperf_256gpu()
    # Environment: no MLPerf checkpoint, Llama 3.1 tokenizer or streamed C4
    # here: the in-repo test tokenizer, random weights, and c4_test through the
    # recipe's own packing.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.checkpointer = None
    config.dataloader = replace(
        config.dataloader,
        dataset=ConcatThenSplitPackingConfig(
            dataset=FixedLengthDocumentsConfig(dataset=DATASETS["c4_test"])
        ),
    )
    config.training.num_tokens_per_train_step = -1
    return config

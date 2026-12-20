from dataclasses import replace

import dist_moe.api
import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode
from torchtitan.components.data import SingleDatasetConfig
from torchtitan.components.data.text_datasets import DATASETS, TextProcessor
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan_recipes.models.muse_spark import (
    muse_spark_816b_a42b_ultradata_lora_sft_cp16_128k,
)


def _long_document_text(sample):
    # Agentic SFT conversations are long: repeat each C4 document 20-59 times
    # (test-tokenizer length median ~35K tokens, p10 9K, p90 155K; the packer
    # splits documents over 128K) so that FirstFitPacking fills the
    # 128K row with a few long documents, as the UltraData rows (<= 8
    # documents) do, instead of hundreds of short C4 documents.
    text = sample["text"]
    return "\n".join([text] * (20 + len(text) % 40))


def build():
    # run_train.sh's default allocator setting (run_capture.sh does not set it);
    # the GPUs are shared with other processes.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # The 16-GPU UltraData LoRA SFT recipe as is: CP 16 (Ulysses varlen
    # attention, FA4), EP 16 BF16 Dist-MoE, LoRA rank 8 on wqkv/wo/output_gate/
    # w13/w2, bf16 params, seq len 131072 (8192 per rank after CP), remat
    # saving attention.inner_attention + Dist-MoE regions, local_compile of the
    # loss only. World size 16.
    config = muse_spark_816b_a42b_ultradata_lora_sft_cp16_128k()
    # Assets: no Muse Spark Open weights/tokenizer and no UltraData JSONL here:
    # the in-repo test tokenizer, no checkpoint (random base weights), and
    # long documents built from the local C4 sample, through the recipe's own
    # FirstFitPacking (2 bins, <= 8 documents per row).
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.tokenizer = HuggingFaceTokenizer.Config()
    config.checkpointer = None
    c4 = DATASETS["c4_test"]
    config.dataloader = replace(
        config.dataloader,
        dataset=replace(
            config.dataloader.dataset,
            dataset=SingleDatasetConfig(
                source=c4.source,
                processor=TextProcessor.Config(text_fn=_long_document_text),
                post_filters=c4.post_filters,
            ),
        ),
    )
    config.training.num_tokens_per_train_step = -1
    # scratch_capacity_factor is already 16, the EP degree (under the fake
    # process group every EP peer sends this rank's tokens).
    assert config.dist_moe_runtime.scratch_capacity_factor >= (
        config.parallelism.expert_parallel_degree
    )
    # Dist-MoE takes its eager path (Python callbacks); let it ignore the
    # capture's recording mode (see outputs/eager_ff/muse_spark_816b_a42b).
    return config

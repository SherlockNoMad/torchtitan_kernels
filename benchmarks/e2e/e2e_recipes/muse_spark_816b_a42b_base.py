import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan_recipes.models.muse_spark import muse_spark_816b_a42b


def build():
    # run_train.sh's default allocator setting (run_capture.sh does not set it);
    # the GPUs are shared with other processes.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # The non-Dist-MoE base recipe as is: FSDP 16 x TP 8 (sequence parallel),
    # EP 32 with the stock all-to-all token dispatcher and token-choice router,
    # Flex attention (Triton flex kernels, no FLASH backend), seq len 32768
    # (4096 per rank after SP), the fused SwiGLU override, default remat, AdamW.
    # World size 128.
    config = muse_spark_816b_a42b()
    # Assets: no ./assets/hf/Muse-Spark-Open-816B-A42B tokenizer/weights and no
    # allenai/c4 access here: the in-repo test tokenizer (token ids stay below
    # the model vocab) and the local C4 sample; no HF checkpoint load.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.tokenizer = HuggingFaceTokenizer.Config()
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    config.checkpointer = None
    config.training.num_tokens_per_train_step = -1
    return config

import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.models.qwen3_5 import build_model_config
from torchtitan_recipes.data import c4_document_capacity
from torchtitan_recipes.tests.models.qwen3_6 import qwen36_27b


def build():
    # Shared GPU: expandable segments avoid allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Dense, FSDP only, varlen: the released qwen3_5 9B text decoder (no
    # shipped recipe; dense 27B is TP4-only in qwen36_27b) on the dense
    # qwen36_27b recipe (AdamW, full remat, seq 262144, C4 text as the
    # varlen text recipe qwen38_2_4t_a95b) with TP=1 and varlen attention, so
    # every norm/GDN/gate/MLP glue kernel runs on full widths with no
    # sequence-parallel collectives. FSDP8 (9B x 16 B / 8 ~= 18 GB per rank).
    config = qwen36_27b()
    config.parallelism.data_parallel_shard_degree = 8
    config.parallelism.tensor_parallel_degree = 1
    config.model = build_model_config(
        "9B", attn_backend="varlen", parallelism=config.parallelism
    )
    num_tokens = config.model.max_context_length
    config.tokenizer = HuggingFaceTokenizer.Config()
    config.vision_processor = None
    config.dataloader = GrainDataLoader.Config(
        max_num_documents=c4_document_capacity(num_tokens),
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
    )
    config.hf_assets_path = "./tests/assets/tokenizer"
    # 1 x seq tokens per microbatch: without TP the layer inputs alone are
    # 32 x 262144 x 4096 bf16 ~= 69 GB under full remat.
    config.training.num_tokens_per_microbatch_per_dp_rank = num_tokens
    config.training.num_tokens_per_train_step = -1
    return config

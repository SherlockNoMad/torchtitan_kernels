from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.llama3 import build_model_config
from torchtitan_recipes.data import c4_document_capacity
from torchtitan_recipes.models.llama3 import llama3_70b


def build():
    # Base: the verified llama3_70b recipe (TP 8, FSDP over the rest, full remat,
    # varlen attention, seq len 131072, no quantization), switched to 405B.
    # World size 512 = TP 8 x FSDP 64: the 70B recipe's 2D layout at the GPU
    # count of torchtitan's 405B benchmark (docs/benchmarks/llama3_h100_202412_*).
    # Rank 0 holds 405B / 512 params: ~13 GiB of fp32 params, grads, AdamW state.
    config = llama3_70b()
    config.model = build_model_config("405B", parallelism=config.parallelism)
    config.loss.loss_fn.global_vocab_size = decoder_vocab_size(config.model)
    # Fit: 70B uses 8 x seq_len (1M) tokens per DP rank. At 405B with TP 8 + SP,
    # full remat keeps every block input: 126 x 1M/8 x 16384 x 2 B = 504 GiB.
    # One 131072-token row per DP rank keeps them at 63 GiB.
    tokens = config.model.max_context_length
    config.training.num_tokens_per_microbatch_per_dp_rank = tokens
    config.dataloader.max_num_documents = c4_document_capacity(tokens)
    # Assets: no ./assets/hf/Llama-3.1-* tokenizer and no allenai/c4 access on
    # this machine; use the in-repo test tokenizer and the local C4 sample
    # (token ids stay below the 128256 vocab; documents are C4 documents).
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    config.training.num_tokens_per_train_step = -1
    return config

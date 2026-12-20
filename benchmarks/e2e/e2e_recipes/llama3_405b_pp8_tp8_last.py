import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.llama3 import build_model_config

from torchtitan_recipes.data import c4_document_capacity
from torchtitan_recipes.models.llama3 import llama3_70b


def build():
    # Shared GPU: expandable segments (run_train.sh's default) avoid
    # allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Base: the verified llama3_70b recipe (TP 8 + SP, FSDP over the rest,
    # full remat, varlen attention, seq 131072, bf16) switched to 405B, with
    # pipeline parallelism as in the llama3 FSDP+TP+PP integration test
    # (llama3_debugmodel_fsdp2_tp2_pp2: 1F1B) at the degrees of torchtitan's
    # 405B 3D benchmark (docs/benchmarks/llama3_h100_202412_torchtitan.md,
    # Table 5): world 512 = PP 8 x TP 8 x dp_shard 8. This dir is the last
    # stage (FAKE_PP_RANK=7): its decoder layers, final norm, lm_head and loss.
    config = llama3_70b()
    p = config.parallelism
    p.pipeline_parallel_degree = 8
    p.data_parallel_shard_degree = 8
    p.pipeline_parallel_schedule = "1F1B"
    # Capture: one round of PP-degree microbatches (per-microbatch shapes are
    # the recipe's; a real run fills the step with more).
    p.num_pp_microbatches = p.pipeline_parallel_degree
    config.model = build_model_config("405B", parallelism=p)
    config.loss.loss_fn.global_vocab_size = decoder_vocab_size(config.model)
    # One 131072-token row per DP rank per PP microbatch (as the llama3_405b
    # capture; the 70B recipe's 8 rows keep 8x the remat block inputs).
    tokens = config.model.max_context_length
    config.training.num_tokens_per_microbatch_per_dp_rank = tokens
    config.dataloader.max_num_documents = c4_document_capacity(tokens)
    # Assets: no ./assets/hf/Llama-3.1-* tokenizer and no allenai/c4 access
    # here; the test tokenizer and c4_test only change token ids.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    config.training.num_tokens_per_train_step = -1
    return config

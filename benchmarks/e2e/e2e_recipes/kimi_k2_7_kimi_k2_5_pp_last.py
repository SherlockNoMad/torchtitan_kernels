from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS

from torchtitan_recipes.tests.models.kimi_k2_7 import kimi_k2_5


def build():
    # No production recipe ships for Kimi K2.5; the test recipe kimi_k2_5 is
    # already the largest flavor (DistMuon + QK clip, flex attention, full
    # activation remat, 4 x seq_len tokens per microbatch per DP rank).
    # Its default seq_len is the flavor's 256K context, which makes a 1M-token
    # microbatch per DP rank without CP (unsupported for Kimi K2): use 4096, the
    # seq len of the sibling DeepSeek V3 671B and Kimi K3 4K production recipes.
    config = kimi_k2_5(seq_len=4096)
    # The test recipe sets only the schedule (Interleaved1F1B) and EP 8; take the
    # degrees of the same-architecture (MLA + 61-layer MoE) DeepSeek V3 671B
    # verified recipe: 512 GPUs = dp_shard 128 x PP 4, 4 layers per stage,
    # EP 64. Model sharding and the DistMuon layouts only depend on EP > 1, so
    # neither needs rebuilding.
    p = config.parallelism
    p.data_parallel_shard_degree = 128
    p.pipeline_parallel_degree = 4
    p.pipeline_parallel_layers_per_stage = 4
    p.expert_parallel_degree = 64
    # Capture: one round of PP-degree microbatches, the minimum Interleaved1F1B
    # accepts (the recipe leaves num_pp_microbatches at 1).
    p.num_pp_microbatches = p.pipeline_parallel_degree
    config.training.num_tokens_per_train_step = -1
    # Environment: the HF tokenizer (./assets/hf/Kimi-K2.5) and the streamed
    # allenai/c4 dataset are not on this machine; use the in-repo test tokenizer
    # and c4_test. Token ids stay below the model's 163840 vocab.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    return config


# PP last stage: e2e_cases.py runs it with FAKE_PP_RANK=<P-1>.

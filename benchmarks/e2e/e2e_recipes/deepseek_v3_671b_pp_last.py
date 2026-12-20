from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS

from torchtitan_recipes.models.deepseek_v3 import deepseek_v3_671b_dist_moe_bf16


def build():
    # Verified recipe: 512 GPUs = dp_shard 128 x PP 4 (Interleaved1F1B, 4 layers
    # per stage), EP 64 (borrowed from dp_shard), seq 4096, one 4096-token
    # microbatch per DP rank per PP microbatch, BF16 Dist-MoE, fused MLA/SwiGLU.
    config = deepseek_v3_671b_dist_moe_bf16()
    ep = config.parallelism.expert_parallel_degree
    pp = config.parallelism.pipeline_parallel_degree
    config.training.num_tokens_per_train_step = -1
    # Under the fake process group every EP peer sends this rank's tokens.
    config.dist_moe_runtime.scratch_capacity_factor = ep
    # Capture: one PP schedule step of 120 microbatches would record every op
    # 120 times (millions of nodes, a multi-GB trace). The minimum the
    # Interleaved1F1B schedule accepts is one round of PP-degree microbatches;
    # per-microbatch shapes are unchanged.
    config.parallelism.num_pp_microbatches = pp
    # Environment: the HF tokenizer (./assets/hf/DeepSeek-V3.1-Base) and the
    # streamed allenai/c4 dataset are not on this machine; use the in-repo test
    # tokenizer and c4_test. Token ids stay below the model's 129280 vocab.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    return config


# PP last stage: e2e_cases.py runs it with FAKE_PP_RANK=<P-1>.

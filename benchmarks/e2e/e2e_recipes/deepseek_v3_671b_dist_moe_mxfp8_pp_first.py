from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS

from torchtitan_recipes.models.deepseek_v3 import deepseek_v3_671b_dist_moe_mxfp8


def build():
    # Verified recipe: 256 GPUs = dp_shard 64 x PP 4 (Interleaved1F1B, 4 layers
    # per stage), EP 64 (borrowed from dp_shard), seq 4096, one 4096-token
    # microbatch per DP rank per PP microbatch, no remat, MXFP8 dense linears
    # (incl. lm_head) + MXFP8 Dist-MoE experts, fused MLA/SwiGLU overrides.
    config = deepseek_v3_671b_dist_moe_mxfp8()
    ep = config.parallelism.expert_parallel_degree
    pp = config.parallelism.pipeline_parallel_degree
    config.training.num_tokens_per_train_step = -1
    # Under the fake process group every EP peer sends this rank's tokens.
    config.dist_moe_runtime.scratch_capacity_factor = ep
    # Capture: one round of PP-degree microbatches (the recipe uses 240), the
    # minimum Interleaved1F1B accepts; per-microbatch shapes are unchanged.
    config.parallelism.num_pp_microbatches = pp
    # Environment: the HF tokenizer and the streamed allenai/c4 dataset are not
    # on this machine; use the in-repo test tokenizer and c4_test.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    return config

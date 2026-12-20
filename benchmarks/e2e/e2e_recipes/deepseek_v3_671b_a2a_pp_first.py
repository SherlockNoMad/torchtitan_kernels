from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.models.deepseek_v3 import build_model_config

from torchtitan_recipes.models.deepseek_v3 import deepseek_v3_671b


def build():
    # Recipe deepseek_v3_671b: stock RoutedExperts with the all-to-all token
    # dispatcher, varlen (FA) MLA without the fused MLA/SwiGLU overrides,
    # DefaultActivationRematConfig (saves all regions but routed w13), AdamW,
    # ChunkedLossWrapper, Interleaved1F1B schedule; it sets EP 2 and leaves the
    # other degrees to the launch.
    # seq 4096 (recipe default 16384) as the verified 671B Dist-MoE siblings.
    config = deepseek_v3_671b(seq_len=4096)
    # Degrees: the recipe's EP 2 keeps 128 experts per rank (5.6B params per
    # layer, 11 GB in BF16 unsharded) and PP keeps every local stage unsharded
    # (pp_max_unsharded_active_stages=None), so take the verified
    # deepseek_v3_671b_dist_moe_bf16 layout: 512 GPUs = dp_shard 128 x PP 4
    # (Interleaved1F1B, 4 layers per stage), EP 64 borrowed from dp_shard.
    p = config.parallelism
    p.data_parallel_shard_degree = 128
    p.pipeline_parallel_degree = 4
    p.pipeline_parallel_layers_per_stage = 4
    p.expert_parallel_degree = 64
    # Capture: one round of PP-degree microbatches, the minimum Interleaved1F1B
    # accepts; per-microbatch shapes are unchanged.
    p.num_pp_microbatches = p.pipeline_parallel_degree
    config.model = build_model_config("671B", seq_len=4096, parallelism=p)
    # Fit: the recipe's 4 x seq tokens per microbatch per DP rank with default
    # remat holds ~4x the 202 GiB the 4096-token no-remat Dist-MoE capture
    # needed (PP rank 0 keeps up to 16 microbatch-stage activations alive);
    # use the verified sibling's one seq per microbatch.
    config.training.num_tokens_per_microbatch_per_dp_rank = 4096
    config.training.num_tokens_per_train_step = -1
    # Environment: the HF tokenizer and the streamed allenai/c4 dataset are not
    # on this machine; use the in-repo test tokenizer and c4_test.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    return config

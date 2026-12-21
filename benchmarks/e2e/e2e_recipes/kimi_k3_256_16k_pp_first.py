from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan_recipes.data import FixedLengthDocumentsConfig
from torchtitan_recipes.models.kimi_k3 import kimi_k3_dist_moe_mxfp8_gb300_256_16k


def build():
    # Verified recipe kimi_k3_dist_moe_mxfp8_gb300_256_16k: PP8/VPP2/CP4/FSDP8/EP32, seq 16384 (4K tokens per CP rank); first PP stage.
    config = kimi_k3_dist_moe_mxfp8_gb300_256_16k()
    parallelism = config.parallelism
    pp = parallelism.pipeline_parallel_degree
    seq_len = config.training.num_tokens_per_microbatch_per_dp_rank
    # One microbatch per step (per PP microbatch with PP).
    config.training.num_tokens_per_train_step = -1
    # Dist-MoE scratch: keep the recipe's factor (1.0). Under the fake process
    # group every EP peer sends this rank's routing, and the recipe's forced
    # round-robin routing (expert = flat assignment index % num_experts) is the
    # same on every rank in a real run too, so each rank receives exactly what
    # it would in production. (The usual capture setting, the EP degree, sized
    # scratch at 144 GiB here and OOMed both 4K stages.)
    if pp > 1:
        # One round of PP-degree microbatches, the minimum Interleaved1F1B
        # accepts (the recipe runs more per step); per-microbatch shapes are
        # unchanged.
        parallelism.num_pp_microbatches = pp
    # Environment: the HF tokenizer (./assets/hf/Kimi-K3) and the streamed
    # allenai/c4 dataset are not on this machine; use the in-repo test
    # tokenizer (with the recipe's Kimi K3 special tokens) and c4_test, with
    # the recipe's packing (4K: packed documents; longer: one seq_len-token
    # document per microbatch).
    config.hf_assets_path = "./tests/assets/tokenizer"
    source = DATASETS["c4_test"]
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=(
            source if seq_len == 4096 else FixedLengthDocumentsConfig(dataset=source)
        )
    )
    return config

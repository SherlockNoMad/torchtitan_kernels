import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config.transform import apply_transforms
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.models.common.attention.attention import FlexInnerAttention
from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime
from torchtitan.models.qwen3_6 import MODEL_FLAVORS
from torchtitan_recipes.tests.models.qwen3_6 import qwen36_35b_a3b


def build():
    # Shared GPU: expandable segments avoid allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    FlexInnerAttention.inductor_configs["max_autotune"] = False
    FlexInnerAttention.inductor_configs["coordinate_descent_tuning"] = False
    # Variant of qwen3_6_35b_a3b (same layout FSDP4 x TP2 x EP8, flex,
    # text-only, full remat) with the Dist-MoE routed-expert backend
    # (DistMoeTransform, as the Flash-Next/Qwen4 production recipes) instead
    # of the all-to-all dispatcher.
    config = qwen36_35b_a3b()
    config.parallelism.data_parallel_shard_degree = 4
    factory, max_context_length = MODEL_FLAVORS["35B-A3B"]
    config.model = factory(
        attn_backend="flex",
        seq_len=max_context_length,
        parallelism=config.parallelism,
        has_vision_encoder=False,
    )
    config.tokenizer = HuggingFaceTokenizer.Config()
    config.vision_processor = None
    config.dataloader = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
    )
    config.hf_assets_path = "./tests/assets/tokenizer"
    # Half of the other qwen3_6_35b_a3b captures' 1 x seq tokens: at 262144
    # tokens Dist-MoE's mandatory saved-input buffer alone is 124 GiB (two
    # attempts OOMed next to other processes on the shared GPUs). Per-token
    # glue scales linearly, so gains in % of the step stay comparable.
    config.training.num_tokens_per_microbatch_per_dp_rank = (
        config.model.max_context_length // 2
    )
    config.training.num_tokens_per_train_step = -1
    # No activation slot (recompute expert intermediates, as qwen4_35b_a3b);
    # under the fake process group every EP peer sends this rank's tokens.
    config.dist_moe_runtime = DistMoeRuntime.Config(scratch_capacity_factor=8)
    config = apply_transforms(config, [DistMoeTransform()])
    return config

import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.models.common.attention.attention import FlexInnerAttention
from torchtitan.models.qwen3_6 import MODEL_FLAVORS
from torchtitan_recipes.tests.models.qwen3_6 import qwen36_35b_a3b


def build():
    # GPU 2 is shared with other processes; expandable segments (run_train.sh's
    # default allocator setting) avoid allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Flex is compiled with max_autotune + coordinate-descent tuning; at
    # 262144 tokens that search took > 1 hour on the first capture attempt
    # (forward alone 991 s, then the backward search hit the 3600 s timeout).
    # Disable only the search (LocalCompileConfig.apply() recompiles flex with
    # this dict): same flex ops and glue, Inductor's default flex tile configs.
    FlexInnerAttention.inductor_configs["max_autotune"] = False
    FlexInnerAttention.inductor_configs["coordinate_descent_tuning"] = False
    # Test recipe at size: TP=2, EP=8, FSDP over the rest, flex attention,
    # seq 262144, 4 x seq tokens per microbatch, full remat. The smallest world
    # the degrees allow (EP=8 must divide dp_shard * TP) is 8 GPUs: dp_shard=4.
    config = qwen36_35b_a3b()
    config.parallelism.data_parallel_shard_degree = 4
    # qwen3_6's 35B-A3B flavor always builds the vision encoder; build the same
    # flavor factory text-only (has_vision_encoder=False), i.e. the decoder.
    factory, max_context_length = MODEL_FLAVORS["35B-A3B"]
    config.model = factory(
        attn_backend="flex",
        seq_len=max_context_length,
        parallelism=config.parallelism,
        has_vision_encoder=False,
    )
    # The text-only model takes text batches: the recipe's image-text cc12m
    # pipeline becomes the C4 text pipeline of the text recipes.
    config.tokenizer = HuggingFaceTokenizer.Config()
    config.vision_processor = None
    config.dataloader = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
    )
    # assets/hf/Qwen3.6-35B-A3B is not downloaded here; the test tokenizer only
    # changes token ids, not shapes.
    config.hf_assets_path = "./tests/assets/tokenizer"
    # Rank 0 does not fit one GB300 at the recipe's 4 x seq (1048576) tokens
    # per microbatch: the first capture OOMed in the loss with 222.8 GiB in
    # use and a 60.6 GiB logits chunk to allocate (other processes held only
    # 34 GiB). Use 1 x seq (262144) tokens, as the other qwen3_5-architecture
    # recipes (qwen35_debugmodel_moe, qwen38_2_4t_a95b).
    config.training.num_tokens_per_microbatch_per_dp_rank = (
        config.model.max_context_length
    )
    config.training.num_tokens_per_train_step = -1
    if config.dist_moe_runtime is not None:
        config.dist_moe_runtime.scratch_capacity_factor = 8
    return config

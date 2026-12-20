import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common.attention.attention import FlexInnerAttention
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.qwen3_5 import build_model_config
from torchtitan_recipes.tests.models.qwen3_5 import qwen35_debugmodel_moe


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
    # qwen3_5 has no verified recipe; start from its MoE test recipe
    # (flex attention, 1 x seq tokens per microbatch, TP+EP) and switch to
    # the largest text-only flavor at its full context (262144).
    # Degrees of a real run: TP=2 (the most n_kv_heads=2 allows, as in the
    # recipe and qwen36_35b_a3b), EP=64 over the 512 experts (as the
    # same-architecture qwen38_2_4t_a95b), FSDP=64 -> 128 GPUs (~50 GB of
    # param/grad/Adam state per rank). No PP: the recipe's PP=2 only exercises
    # the schedule in tests; no sibling recipe at size uses PP.
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=64,
        tensor_parallel_degree=2,
        expert_parallel_degree=64,
    )
    # Built with the recipe's own degrees (the debug model's 8 experts do not
    # divide EP=64), then given the 397B-A17B model and degrees.
    config = qwen35_debugmodel_moe()
    config.parallelism = parallelism
    config.model = build_model_config(
        "397B-A17B", attn_backend="flex", parallelism=parallelism
    )
    config.loss = ChunkedLossWrapper.Config(
        loss_fn=CrossEntropyLoss.Config(
            global_vocab_size=decoder_vocab_size(config.model)
        )
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = (
        config.model.max_context_length
    )
    # The test recipe's default remat is for the debug model; the qwen3_5
    # architecture recipes at size (qwen36_35b_a3b, qwen38_2_4t_a95b) use full
    # remat, and a 262144-token microbatch of 60 layers needs it to fit.
    config.activation_remat = FullActivationRematConfig()
    # The text-only flavor cannot take the recipe's image-text batches: use the
    # text pipeline of the same-architecture text recipe (qwen38_2_4t_a95b).
    config.tokenizer = HuggingFaceTokenizer.Config()
    config.vision_processor = None
    config.dataloader = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
    )
    config.training.num_tokens_per_train_step = -1
    if config.dist_moe_runtime is not None:
        config.dist_moe_runtime.scratch_capacity_factor = 64
    return config

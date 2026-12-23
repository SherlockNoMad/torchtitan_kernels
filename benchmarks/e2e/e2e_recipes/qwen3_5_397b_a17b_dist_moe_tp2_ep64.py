import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common.attention.attention import FlexInnerAttention
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime
from torchtitan.models.qwen3_5 import build_model_config
from torchtitan_recipes.data import c4_document_capacity
from torchtitan_recipes.dist_moe import require_dist_moe
from torchtitan_recipes.tests.models.qwen3_5 import qwen35_debugmodel_moe


def build():
    require_dist_moe()
    # Shared GPU: expandable segments (run_train.sh's default) avoid
    # allocator fragmentation.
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
    # the largest text-only flavor at its full context (262144), with the
    # routed experts on BF16 Dist-MoE (DistMoeTransform, as the Qwen4 and
    # Flash-Next production recipes; no qwen3_5 recipe runs MXFP8).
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
    # 65536 tokens: see "Fit" below.
    config.training.num_tokens_per_microbatch_per_dp_rank = (
        config.model.max_context_length // 4
    )
    # The test recipe's default remat is for the debug model; the qwen3_5
    # architecture recipes at size (qwen36_35b_a3b, qwen38_2_4t_a95b) use full
    # remat, and a long microbatch of 60 layers needs it to fit.
    config.activation_remat = FullActivationRematConfig()
    # The text-only flavor cannot take the recipe's image-text batches: use the
    # text pipeline of the same-architecture text recipe (qwen38_2_4t_a95b).
    # Assets: no allenai/c4 access here; the test tokenizer (the recipe's) and
    # c4_test only change token ids. Graph replay needs a fixed document
    # capacity for the Gated DeltaNet's varlen metadata (without it the
    # graphed step failed on a changed cu_seqlens shape,
    # fit_397b_attempt3_graphs_need_doc_bound_65536tok_scratch8.log): use the
    # sibling recipes' c4_document_capacity bound (qwen38_2_4t_a95b).
    config.tokenizer = HuggingFaceTokenizer.Config()
    config.vision_processor = None
    config.dataloader = GrainDataLoader.Config(
        max_num_documents=c4_document_capacity(
            config.training.num_tokens_per_microbatch_per_dp_rank
        ),
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
    )
    config.training.num_tokens_per_train_step = -1
    # The test recipe turns accelerator graphs off (its image batches change
    # shape every step, and its all-to-all EP dispatcher syncs with the CPU).
    # Packed text with the documents bound above and Dist-MoE capture.
    config.training.disable_accelerator_graphs = False
    # Dist-MoE runtime as the qwen-family Dist-MoE recipes under full remat
    # (qwen4_35b_a3b): no activation slot, the annex recomputes expert
    # intermediates (it still keeps the minimum slot: every MoE layer's input,
    # 60 x the TP-local tokens x 4096 x 2 B). Under the fake process group
    # every EP peer routes like this rank. Fit:
    # - at 131072 tokens and 1x balanced scratch, the first MoE layer asked
    #   for 6.4x the balanced rows (4194304 of 655360;
    #   fit_397b_attempt1_overflow_131072tok_scratch1.log);
    # - a routing probe (16384 tokens, 32x scratch, 8 steps) counted 6.4x in
    #   every MoE call of every step: each token sends exactly 1 of its 10
    #   routes to this rank's 8 experts
    #   (fit_397b_routing_probe_16384tok_scratch32.log). So 8x scratch (6.4x
    #   with Dist-MoE's own 1.25 margin);
    # - at the recipe's 262144 tokens the minimum slot (60 GiB) and 6.4x
    #   scratch (208 GiB) alone exceed the GPU; at 131072 tokens the 160 GiB
    #   Dist-MoE buffer OOMed with this process alone on the GPU (257 GiB
    #   allocated; fit_397b_attempt2_oom_131072tok_scratch8.log).
    # So: 65536 tokens per DP rank (a quarter of the recipe's; with document
    # masking the per-token work does not depend on the row length) and 8x
    # scratch: an 80 GiB Dist-MoE buffer, 142.6 GiB allocated in step 1
    # (fit_397b_attempt3_graphs_need_doc_bound_65536tok_scratch8.log).
    # Dist-MoE fails loudly on scratch overflow.
    config.dist_moe_runtime = DistMoeRuntime.Config(scratch_capacity_factor=8.0)
    config = apply_transforms(config, [DistMoeTransform()])
    return config

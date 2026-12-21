import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.config.transform import apply_transforms
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime
from torchtitan_recipes.data import c4_document_capacity
from torchtitan_recipes.dist_moe import require_dist_moe
from torchtitan_recipes.tests.models.qwen3_8 import qwen38_2_4t_a95b


def build():
    require_dist_moe()
    # Shared GPU: expandable segments (run_train.sh's default) avoid
    # allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Text-only test recipe at size: TP=4, EP=64, FSDP over the rest, varlen
    # attention, seq 262144, 1 x seq tokens per microbatch, full remat, with
    # the routed experts on BF16 Dist-MoE (DistMoeTransform, as the Qwen4 and
    # Flash-Next production recipes; no qwen3_8 recipe runs MXFP8).
    config = qwen38_2_4t_a95b()
    # dp_shard=-1 resolves from the world: 1024 GPUs -> dp_shard=256 (EP=64
    # divides dp_shard * TP = 1024); 2.4T params x 16 B of param/grad/Adam
    # state -> ~37.5 GB per rank.
    config.parallelism.data_parallel_shard_degree = 256
    # 32768 tokens: see "Fit" below.
    config.training.num_tokens_per_microbatch_per_dp_rank = (
        config.model.max_context_length // 8
    )
    config.dataloader.max_num_documents = c4_document_capacity(
        config.training.num_tokens_per_microbatch_per_dp_rank
    )
    # Assets: assets/hf/Qwen3.8-2.4T-A95B is not downloaded here and there is
    # no allenai/c4 access; the test tokenizer and c4_test only change token
    # ids, not shapes.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    config.training.num_tokens_per_train_step = -1
    # Dist-MoE runtime as the qwen-family Dist-MoE recipes under full remat
    # (qwen4_35b_a3b): no activation slot, the annex recomputes expert
    # intermediates (it still keeps the minimum slot: every MoE layer's input,
    # 92 x the TP-local tokens x 8192 x 2 B). Under the fake process group
    # every EP peer routes like this rank. Fit:
    # - at 65536 tokens and 1x balanced scratch, the first MoE layer asked for
    #   25.6x the balanced rows (4194304 of 163840;
    #   fit_2_4t_attempt1_overflow_65536tok_scratch1.log);
    # - a routing probe (8192 tokens, 64x scratch, 8 steps) counted 25.6x in
    #   every MoE call of every step: each token sends exactly 4 of its 10
    #   routes to this rank's 8 experts
    #   (fit_2_4t_routing_probe_8192tok_scratch64.log). So 32x scratch (25.6x
    #   with Dist-MoE's own 1.25 margin);
    # - at the recipe's 262144 tokens the minimum slot alone is 92 GiB and 1x
    #   scratch 32.5 GiB; at 65536 tokens 32x scratch is 260 GiB.
    # So: 32768 tokens per DP rank (an eighth of the recipe's; with varlen
    # document masking the per-token work does not depend on the row length)
    # and 32x scratch: a 141.5 GiB Dist-MoE buffer, peak 206.5 GiB allocated
    # (217 GiB reserved) with graphs
    # (fit_2_4t_attempt2_fit_32768tok_scratch32.log). Dist-MoE fails loudly
    # on scratch overflow.
    config.dist_moe_runtime = DistMoeRuntime.Config(scratch_capacity_factor=32.0)
    config = apply_transforms(config, [DistMoeTransform()])
    return config

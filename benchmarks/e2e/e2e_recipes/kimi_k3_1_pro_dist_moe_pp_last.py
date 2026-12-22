from typing import cast

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime
from torchtitan.models.kimi_k3.dsa import KimiDSAAttention
from torchtitan.models.kimi_k3_1 import build_model_config
from torchtitan_recipes.dist_moe import require_dist_moe
from torchtitan_recipes.models.kimi_k3 import dist_muon_optimizer
from torchtitan_recipes.tests.models.kimi_k3_1 import kimi_k3_1_debugmodel

_NUM_LAYERS = 93
_SEQ_LEN = 4096


def build():
    require_dist_moe()
    # No production recipe ships for Kimi K3.1; start from the test recipe
    # (DistMuon + AdamW, BF16, default activation remat, 1 x seq_len tokens per
    # microbatch per DP rank, all-to-all EP dispatcher, no quantization) and
    # switch it to the largest text flavor, Kimi-K3.1-Pro (the K3 backbone with
    # DSA in place of MLA), with its routed experts on BF16 Dist-MoE. The test
    # recipe is K3.1's only recipe and runs BF16 experts (unlike the Kimi K3
    # production recipes, which run MXFP8 Dist-MoE with forced round-robin
    # routing), so this keeps BF16 and the model's quantile-balanced router.
    # The test recipe's seq_len 256 is a debug value (DSA selects 2048 tokens
    # per query); use 4096 as the Kimi K3 4K recipes do.
    #
    # Parallelism of the same-backbone Kimi K3 512-GB300 4K recipe: PP 4
    # (Interleaved1F1B, 8 model parts of 11/12/.../10 decoder layers, two per
    # PP rank) x dp_shard 128, EP 64 (896 experts -> 14 per rank).
    part_sizes = [11] + [12] * 6 + [10]
    starts = [sum(part_sizes[:k]) for k in range(len(part_sizes))]
    parts = [
        [f"layers.{i}" for i in range(start, start + size)]
        for start, size in zip(starts, part_sizes)
    ]
    parts[0].insert(0, "tok_embeddings")
    parts[-1].extend(["norm", "lm_head", "output_res_proj", "output_res_norm"])
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=128,
        expert_parallel_degree=64,
        pipeline_parallel_degree=4,
        pipeline_parallel_schedule="Interleaved1F1B",
        pipeline_parallel_module_fqns_per_model_part=parts,
        # Capture: one round of PP-degree microbatches, the minimum
        # Interleaved1F1B accepts (a real run fills the step with more).
        num_pp_microbatches=4,
    )
    # Build the debug recipe at its default (1-GPU) parallelism: its debug
    # model's 8 experts can't be split over EP 64. Then swap in the Pro model,
    # its DistMuon policy and the parallelism.
    config = kimi_k3_1_debugmodel(seq_len=_SEQ_LEN)
    config.parallelism = parallelism
    model = build_model_config(
        "Kimi-K3.1-Pro", seq_len=_SEQ_LEN, parallelism=parallelism
    )
    assert len(model.layers) == _NUM_LAYERS
    indexer = cast(KimiDSAAttention.Config, model.first_full_attention).indexer
    config.model = model
    config.loss = ChunkedLossWrapper.Config(
        loss_fn=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model))
    )
    # Same DistMuon policy as the test recipe, rebuilt for the Pro shapes.
    config.optim.optimizer = dist_muon_optimizer(
        model,
        muon_lr=8e-4,
        adamw_lr=8e-4,
        parallelism=parallelism,
        extra_full_attention_block_sizes={
            "indexer.wq_b": (indexer.index_head_dim,),
            "indexer.wk": (),
            "indexer.weights_proj": (),
        },
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = model.max_context_length
    config.training.num_tokens_per_train_step = -1
    # The test recipe turns accelerator graphs off (its image batches change
    # shape every step; at EP > 1 its all-to-all dispatcher also syncs with
    # the CPU). Packed text with the documents bound below and Dist-MoE
    # capture.
    config.training.disable_accelerator_graphs = False
    # Fit: with the test recipe's default remat (save everything but the routed
    # w13) the first PP rank holds 8 model-part forwards (4 microbatches x 2
    # parts, ~96 decoder layers) before its first backward and OOMed at 274 GiB
    # allocated by this process in step 1 (run_capture.attempt1_oom_default_remat.log);
    # the production K3 recipes fit with Dist-MoE and host offload instead. Use
    # full activation remat.
    config.activation_remat = FullActivationRematConfig()
    # The text-only flavor has no vision encoder: replace the test recipe's
    # multimodal (cc12m-test) loader and vision processor with packed text,
    # c4_test (allenai/c4 is not on this machine), with the recipe's tokenizer.
    config.vision_processor = None
    config.dataloader = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
        max_num_documents=32,
    )
    # Dist-MoE runtime as the Kimi K3 production recipes (and the qwen-family
    # Dist-MoE recipes under full remat): no activation slot, the annex
    # recomputes expert intermediates (it keeps the minimum slots). Scratch:
    # under the fake process group every EP peer routes like this rank, so
    # this rank's 14 experts receive 64 x the rows this rank routes to them.
    # Scratch at the EP degree (64x) would take ~176 GiB on its own. Fit:
    # - 10x balanced scratch at the recipe's 4096 tokens per microbatch: fits
    #   with CUDA graphs, no overflow in 8 steps; Dist-MoE buffer 29.1 GiB
    #   (27.5 GiB scratch + 1.6 GiB minimum activation slots), peak 159 GiB
    #   allocated / 180 GiB reserved (run_capture_attempt1_fit_scratch10.log).
    # Dist-MoE fails loudly on scratch overflow.
    config.dist_moe_runtime = DistMoeRuntime.Config(scratch_capacity_factor=10.0)
    return apply_transforms(config, [DistMoeTransform()])


# PP last stage: e2e_cases.py runs it with FAKE_PP_RANK=<P-1>.

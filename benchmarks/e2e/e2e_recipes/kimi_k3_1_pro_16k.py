from typing import cast

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.kimi_k3.dsa import KimiDSAAttention
from torchtitan.models.kimi_k3_1 import build_model_config

from torchtitan_recipes.data import FixedLengthDocumentsConfig
from torchtitan_recipes.models.kimi_k3 import dist_muon_optimizer
from torchtitan_recipes.tests.models.kimi_k3_1 import kimi_k3_1_debugmodel


_NUM_LAYERS = 93
_SEQ_LEN = 16384


def build():
    # No production recipe ships for Kimi K3.1; start from the test recipe
    # (DistMuon + AdamW, BF16, all-to-all EP dispatcher, no quantization) and
    # switch it to the largest text flavor, Kimi-K3.1-Pro (the K3 backbone with
    # DSA in place of MLA), at seq_len 16384: one 16384-token document per
    # microbatch, as the Kimi K3 long-context recipes do. K3.1 doesn't support
    # CP, so the whole sequence is on one rank.
    #
    # Parallelism of the same-backbone Kimi K3 512-GB300 16K recipe: PP1 x
    # dp_shard 512, EP 64 (896 experts -> 14 per rank), FSDP resharding after
    # forward (93 unsharded layers don't fit).
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=512,
        expert_parallel_degree=64,
        storage_sharding=FullyShardConfig(reshard_after_forward="always"),
    )
    # Build the debug recipe at its default (1-GPU) parallelism: its debug
    # model's 8 experts can't be split over EP 64. Then swap in the Pro model,
    # its DistMuon policy and the parallelism.
    # (The debug flavor caps seq_len at 16K; seq_len is set below.)
    config = kimi_k3_1_debugmodel(seq_len=None)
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
    config.training.num_tokens_per_microbatch_per_dp_rank = _SEQ_LEN
    config.training.num_tokens_per_train_step = -1
    # Fit: the test recipe's default remat (save everything but the routed w13)
    # OOMed at 4K with PP4 (kimi_k3_1_kimi_k3_1_pro); at 16384 tokens over all
    # 93 layers it can't fit either. Use full activation remat.
    config.activation_remat = FullActivationRematConfig()
    # The text-only flavor has no vision encoder: replace the test recipe's
    # multimodal (cc12m-test) loader and vision processor with text, c4_test
    # (allenai/c4 is not on this machine) joined into one document per
    # microbatch, with the recipe's tokenizer.
    config.vision_processor = None
    config.dataloader = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(
            dataset=FixedLengthDocumentsConfig(dataset=DATASETS["c4_test"])
        ),
        max_num_documents=1,
    )
    return config

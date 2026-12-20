import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.config.transform import apply_transforms
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime
from torchtitan.models.qwen3 import build_model_config

from torchtitan_recipes.data import c4_document_capacity
from torchtitan_recipes.dist_moe import require_dist_moe
from torchtitan_recipes.tests.models.qwen3 import qwen3_30b_a3b

_EP = 32
_SEQ_LEN = 20480


def build():
    require_dist_moe()
    # Shared GPU: expandable segments (run_train.sh's default) avoid
    # allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # No verified 235B-A22B recipe exists. Start from the qwen3 MoE recipe
    # (30B-A3B: FSDP over all ranks, full remat, varlen attention, seq 40960,
    # 2 x seq tokens per DP rank, bf16) at 235B, with the routed experts on
    # BF16 Dist-MoE (DistMoeTransform) and a larger EP than the existing
    # qwen3_235b_a22b capture (FSDP 64 x EP 8, all-to-all dispatcher):
    # world 64 = dp_shard 64, EP 32 (4 experts per rank).
    config = qwen3_30b_a3b()
    config.parallelism.data_parallel_shard_degree = 64
    config.parallelism.expert_parallel_degree = _EP
    # seq_len 20480: see "Fit" below.
    config.model = build_model_config(
        "235B-A22B", parallelism=config.parallelism, seq_len=_SEQ_LEN
    )
    config.loss.loss_fn.global_vocab_size = decoder_vocab_size(config.model)
    # Dist-MoE runtime as the qwen-family Dist-MoE recipe under full remat
    # (qwen4_35b_a3b): no activation slot, the annex recomputes expert
    # intermediates (it still keeps a minimum slot). Fit:
    # - scratch at the EP degree (32) asked for 368.75 GiB at the recipe's
    #   81920 tokens (run_capture_attempt1_oom_scratch32.log);
    # - 4x balanced overflowed: this rank's 4 experts received 8x the balanced
    #   rows in step 1 (5242880 rows; run_capture_attempt2_scratch4_overflow.log;
    #   under the fake PG every EP peer routes like this rank), so use 10x;
    # - at 40960 tokens the Dist-MoE buffer (10x scratch + minimum activation
    #   slot) is 126 GiB and the step OOMed next to another process
    #   (run_capture_attempt3_oom_40960tok_scratch10.log).
    # So: one 20480-token row per DP rank (a quarter of the recipe's tokens;
    # with varlen document masking the per-token work does not depend on the
    # row length) and 10x balanced scratch (~63 GiB buffer). Dist-MoE fails
    # loudly on scratch overflow.
    config.training.num_tokens_per_microbatch_per_dp_rank = _SEQ_LEN
    config.dataloader.max_num_documents = c4_document_capacity(
        config.training.num_tokens_per_microbatch_per_dp_rank
    )
    config.dist_moe_runtime = DistMoeRuntime.Config(scratch_capacity_factor=10.0)
    config = apply_transforms(config, [DistMoeTransform()])
    # Assets: no ./assets/hf/Qwen3-30B-A3B tokenizer and no allenai/c4 access
    # here; the test tokenizer and c4_test only change token ids.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    config.training.num_tokens_per_train_step = -1
    return config

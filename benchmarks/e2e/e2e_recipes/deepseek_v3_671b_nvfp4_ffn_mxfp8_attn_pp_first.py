from typing import cast

from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.config.transform import (
    apply_transforms,
    MXFP8LinearTransform,
    NVFP4GroupedLinearTransform,
    NVFP4LinearTransform,
)
from torchtitan.models.deepseek_v3 import build_model_config, DeepSeekV3Model
from torchtitan.quantization.nvfp4 import nvfp4_bf16_tail_fqns, nvfp4_ffn_submodules

from torchtitan_recipes.models.deepseek_v3 import deepseek_v3_671b


def build():
    # Recipe deepseek_v3_671b_nvfp4_ffn_mxfp8_attn(bf16_tail_fraction=0.0):
    # deepseek_v3_671b (default remat, AdamW, ChunkedLossWrapper, varlen MLA)
    # with NVFP4 dense/shared-expert FFN linears and routed grouped linears in
    # every layer, MXFP8 attention wq*/wo, HybridEP dispatcher, and the "loss"
    # local_compile region. The transforms are rebuilt here because the model
    # config must be built for the capture's degrees before they apply.
    # seq 4096 (recipe default 16384) as the verified 671B Dist-MoE siblings.
    config = deepseek_v3_671b(seq_len=4096)
    # Degrees: as deepseek_v3__671b_a2a (the recipe's EP 2 does not fit with PP):
    # 512 GPUs = dp_shard 128 x PP 4 (Interleaved1F1B, 4 layers per stage),
    # EP 64; one round of PP-degree microbatches.
    p = config.parallelism
    p.data_parallel_shard_degree = 128
    p.pipeline_parallel_degree = 4
    p.pipeline_parallel_layers_per_stage = 4
    p.expert_parallel_degree = 64
    p.num_pp_microbatches = p.pipeline_parallel_degree
    config.model = build_model_config("671B", seq_len=4096, parallelism=p)
    # Fit: one seq per microbatch per DP rank (recipe: 4 x seq), as in
    # deepseek_v3__671b_a2a.
    config.training.num_tokens_per_microbatch_per_dp_rank = 4096
    model_config = cast(DeepSeekV3Model.Config, config.model)
    layer_fqns = nvfp4_bf16_tail_fqns(len(model_config.layers), 0.0)
    # Dispatcher: HybridEP needs deep_ep (not installed) and real NVLink
    # buffers, so it cannot run under the fake process group. Without the
    # recipe's TokenDispatcherTransform, NVFP4GroupedLinearTransform leaves the
    # padded all-to-all TorchAOTokenDispatcher (pad_multiple=128, the same
    # padding the recipe passes to HybridEP).
    config = apply_transforms(
        config,
        [
            NVFP4LinearTransform(
                fqns=[
                    f"{layer}{submodule}"
                    for layer in layer_fqns
                    for submodule in nvfp4_ffn_submodules(model_config.layers)
                ],
            ),
            NVFP4GroupedLinearTransform(fqns=layer_fqns),
            MXFP8LinearTransform(fqns=["attention.wq", "attention.wo"]),
        ],
    )
    config.model.local_compile.regions = ["loss"]
    config.training.num_tokens_per_train_step = -1
    # Environment: the HF tokenizer and the streamed allenai/c4 dataset are not
    # on this machine; use the in-repo test tokenizer and c4_test.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    return config

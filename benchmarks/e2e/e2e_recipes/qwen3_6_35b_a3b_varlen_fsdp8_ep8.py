import torch
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.models.qwen3_6 import MODEL_FLAVORS
from torchtitan_recipes.data import c4_document_capacity
from torchtitan_recipes.tests.models.qwen3_6 import qwen36_35b_a3b


def build():
    # Shared GPU: expandable segments avoid allocator fragmentation.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Variant of qwen3_6_35b_a3b (flex, FSDP4 x TP2 x EP8): the same text-only
    # 35B-A3B decoder with varlen attention (build_model_config's default
    # backend, as qwen38_2_4t_a95b) and no TP: FSDP8 x EP8 on 8 GPUs, so the
    # attention/GDN/MoE glue runs on full (not head-sharded) widths and with
    # no sequence-parallel collectives.
    config = qwen36_35b_a3b()
    config.parallelism.data_parallel_shard_degree = 8
    config.parallelism.tensor_parallel_degree = 1
    factory, max_context_length = MODEL_FLAVORS["35B-A3B"]
    config.model = factory(
        attn_backend="varlen",
        seq_len=max_context_length,
        parallelism=config.parallelism,
        has_vision_encoder=False,
    )
    num_tokens = config.model.max_context_length
    # Text-only decoder: the C4 text pipeline of the varlen text recipe
    # (qwen38_2_4t_a95b), with its document capacity.
    config.tokenizer = HuggingFaceTokenizer.Config()
    config.vision_processor = None
    config.dataloader = GrainDataLoader.Config(
        max_num_documents=c4_document_capacity(num_tokens),
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
    )
    config.hf_assets_path = "./tests/assets/tokenizer"
    # 1 x seq (262144) tokens per microbatch; 4 x seq OOMed qwen3_6_35b_a3b.
    config.training.num_tokens_per_microbatch_per_dp_rank = num_tokens
    config.training.num_tokens_per_train_step = -1
    return config

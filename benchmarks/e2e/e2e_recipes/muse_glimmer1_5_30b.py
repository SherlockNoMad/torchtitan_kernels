from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.muse_glimmer1_5 import build_model_config
from torchtitan_recipes.data import c4_document_capacity
from torchtitan_recipes.tests.models.muse_glimmer1_5 import muse_glimmer1_5_30b_mm


def build():
    # Muse Glimmer 1.5's text flavors are Muse Glimmer's as is (its
    # MODEL_FLAVORS reuses them; only the _mm flavors add video), so the largest
    # text flavor is "30B". Its only recipe is the muse_glimmer1_5_30b_mm test
    # recipe (FSDP over all ranks, seq len 16384, 16384 tokens per DP rank, full
    # remat, varlen, AdamW): switch it to "30B" and to a text pipeline. World
    # size 64 (FSDP 64), as for muse_glimmer_30b.
    config = muse_glimmer1_5_30b_mm()
    config.model = build_model_config("30B", parallelism=config.parallelism)
    config.loss.loss_fn.global_vocab_size = decoder_vocab_size(config.model)
    tokens = config.model.max_context_length
    config.training.num_tokens_per_microbatch_per_dp_rank = tokens
    # Text-only: no vision processor, multimodal tokenizer or image dataset.
    # Assets: no ./assets/hf/Muse-Glimmer-1.5-30B and no allenai/c4 access here;
    # use the in-repo test tokenizer and the local C4 sample.
    config.vision_processor = None
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.tokenizer = HuggingFaceTokenizer.Config()
    config.dataloader = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
        max_num_documents=c4_document_capacity(tokens),
    )
    config.training.num_tokens_per_train_step = -1
    # The test recipe turns accelerator graphs off (its image and video
    # inputs change shape every step); packed text with the documents bound
    # above captures.
    config.training.disable_accelerator_graphs = False
    return config

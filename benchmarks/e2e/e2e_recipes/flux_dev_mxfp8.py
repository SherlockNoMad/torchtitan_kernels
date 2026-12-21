from dataclasses import replace

from torchtitan.models.flux.data import DATASETS, FluxSampleProcessor
from torchtitan_recipes.models.flux import flux_dev_mxfp8


def build():
    # Verified flux_dev_mxfp8 recipe (flux_dev with MXFP8LinearTransform on all denoiser linears; MXFP8 GEMMs from the torchao nightly in the overlay): FSDP over all ranks (world size 8, the size of Flux CI), 256 px
    # images -> 256 image + 512 T5 tokens = 768 per sample, 24576 tokens (32
    # samples) per DP rank, full remat, AdamW.
    config = flux_dev_mxfp8()
    # Assets: none of the production assets exist here (T5-XXL / CLIP weights and
    # tokenizers from the HF hub, assets/hf/FLUX.1-dev/ae.safetensors, the
    # pixparse/cc12m-wds stream). Use the in-repo offline test assets, as
    # torchtitan_recipes.tests.models.flux._use_offline_test_assets does:
    # random-init T5-XXL / CLIP / autoencoder of the real architectures, the test
    # tokenizer (padded to the same 512 / 77 lengths), and the local CC12M
    # sample at the same 256 px. The encoders run in preprocessing, outside the
    # model's forward/backward; the flux-dev denoiser is unchanged.
    config.hf_assets_path = "tests/assets/tokenizer"
    config.tokenizer.test_mode = True
    config.tokenizer.t5_tokenizer_path = "tests/assets/tokenizer"
    config.tokenizer.clip_tokenizer_path = "tests/assets/tokenizer"
    config.encoder.random_init = True
    config.encoder.clip_encoder = (
        "tests/assets/flux_test_encoders/clip-vit-large-patch14/"
    )
    config.encoder.t5_encoder = "tests/assets/flux_test_encoders/t5-v1_1-xxl/"
    dataset = DATASETS["cc12m-test"]
    processor = dataset.processor
    assert isinstance(processor, FluxSampleProcessor.Config)
    img_size = config.dataloader.dataset.processor.img_size
    config.dataloader.dataset = replace(
        dataset, processor=replace(processor, img_size=img_size)
    )
    config.training.num_tokens_per_train_step = -1
    return config

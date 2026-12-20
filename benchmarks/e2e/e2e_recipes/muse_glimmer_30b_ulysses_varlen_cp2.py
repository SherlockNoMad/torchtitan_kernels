from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan_recipes.models.muse_glimmer import muse_glimmer_30b_ulysses_varlen_cp2


def build():
    # Verified muse_glimmer_30b_ulysses_varlen_cp2 recipe as is (parallelism, attention
    # backend, CP transform and load balancer, full remat, AdamW). World size 64
    # as for muse_glimmer_30b: the remaining ranks go to FSDP.
    config = muse_glimmer_30b_ulysses_varlen_cp2()
    # Assets: no ./assets/hf/Muse-Glimmer-30B tokenizer and no allenai/c4 access
    # on this machine; use the in-repo test tokenizer and the local C4 sample.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    config.training.num_tokens_per_train_step = -1
    return config

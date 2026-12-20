from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.text_datasets import DATASETS

from torchtitan_recipes.tests.models.kimi_k2_7 import kimi_k2_5


def build():
    # Test recipe kimi_k2_5 with its own degrees: EP 8 (48 of 384 experts per
    # rank), PP degree unset (1; the Interleaved1F1B schedule is inert), dp_shard
    # -1 -> NGPU = 512 (edp_shard 64). DistMuon + QK clip, flex attention, full
    # activation remat, 4 x seq tokens per microbatch per DP rank, all-to-all
    # dispatcher.
    # seq 4096: the default is the flavor's 256K context, a 1M-token microbatch
    # per DP rank without CP (unsupported for Kimi K2); 4096 is the seq len of
    # the sibling DeepSeek V3 671B and Kimi K3 4K production recipes.
    config = kimi_k2_5(seq_len=4096)
    config.training.num_tokens_per_train_step = -1
    # Environment: the HF tokenizer (./assets/hf/Kimi-K2.5) and the streamed
    # allenai/c4 dataset are not on this machine; use the in-repo test tokenizer
    # and c4_test. Token ids stay below the model's 163840 vocab.
    config.hf_assets_path = "./tests/assets/tokenizer"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(
        dataset=DATASETS["c4_test"]
    )
    return config

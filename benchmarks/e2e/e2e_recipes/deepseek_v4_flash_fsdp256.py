from torchtitan.distributed.activation_remat import DefaultActivationRematConfig

from torchtitan_recipes.tests.models.deepseek_v4 import deepseek_v4_flash


def build():
    # Test recipe deepseek_v4_flash (no production recipe ships): 43 layers,
    # 256 experts top-6, DistMuon + AdamW, seq 4096, one 4096-token microbatch
    # per DP rank, EP 1 (LocalTokenDispatcher: every expert local, FSDP shards
    # them). The recipe leaves dp_shard at -1, so NGPU sets it: 256 (284B
    # params -> ~18 GB of sharded fp32 state per rank). DistMuon forbids TP/PP.
    config = deepseek_v4_flash()
    config.training.num_tokens_per_train_step = -1
    # Fit: the recipe's activation_remat=None OOMed in step 1's forward with
    # 173 GiB allocated by this process while other processes held ~100 GiB
    # (run_capture.no_remat_attempt1_oom.log). Use the trainer's default remat
    # (saves every model-declared region, e.g. each Linear output, and
    # recomputes the rest).
    config.activation_remat = DefaultActivationRematConfig()
    return config

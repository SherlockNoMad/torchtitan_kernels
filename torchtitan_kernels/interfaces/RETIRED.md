# Retired ops

An op is retired when its kernels don't pay for themselves end to end. Its code
is deleted, and this file keeps what was built, why it was retired, and how to
bring it back, so the work isn't repeated by accident.

`tests/test_retired.py` fails if an interface or kernel package with a retired
name comes back while its entry is still here. Reviving an op is therefore a
deliberate change: delete its entry in the same PR and say what changed. For
example: another backend or hardware, a model where the op is a larger share of
the step, or a slower native.

A retirement is about one set of kernels on one piece of hardware. The
interface itself (the reference math, `MODEL_DIMS`, the tests) can still be the
starting point for another backend.

Each entry gives:

- **Retired:** the date and the PR.
- **Code:** the last commit with the op, and how to restore it from there.
- **What it was:** the op and its kernels.
- **Why:** the numbers, against native eager. Native eager is what a
  `@kernel_override` point runs when no kernel is bound.
- **History:** the PRs that built and tuned it.
- **Reconsider if:** what would change the decision.

## `muse_spark_rmsnorm`

- **Retired:** 2026-12-23, #479.
- **Code:** last at 7877539 (#478). Restore the files with
  `git checkout 7877539 -- torchtitan_kernels/interfaces/muse_spark_rmsnorm.py torchtitan_kernels/kernels/triton/muse_spark_rmsnorm tests/test_muse_spark_rmsnorm.py`.
  Then put back three entries:
  - its row in `interfaces/README.md`;
  - `"muse_spark_rmsnorm": ("weight_D",)` in `FSDP_BF16_PARAMETERS` in `tests/contract.py`;
  - `"muse_spark_rmsnorm": "muse_spark_rmsnorm"` in `_OPS` in `benchmarks/e2e/e2e_kernels.py`, removed from `_NO_OP`.

  Reverting #479's merge commit does all of this at once.
- **What it was:**
  - The op: Muse Spark's RMSNorm, `rms_norm(x_TD, (weight_D + gain_center).to(x.dtype))`, or with no weight for the norms that have none.
  - The torchtitan point: `muse_spark_rmsnorm` (`MuseSparkRMSNorm.forward`).
  - The kernels: a hand-written Triton backend, bitwise with native on GB300. Native is torch's fused CuTe-DSL RMSNorm (`torch._native`).
- **Why:** no end-to-end gain over native eager.
  - **Training:** at most 0.07% of the step in the five Muse Spark end-to-end configs (kernels d2e40da0). The profiled gains were +0.07%, +0.00%, +0.00% and -0.04%; the fifth config is within its 17.9% noise floor.
  - **RL:** at RL sizes the forward is 1.07x native, saving 0.9 us per call (0e7b2f36 sweep).
  - **Cause:** native already runs at 88-91% of the DRAM roofline on GB300, which leaves a kernel little room. It landed under a gate exception: forward 1.02x native, backward 1.09x.
- **History:**
  - #332: the Triton backend, bitwise with native.
  - #408: launch shapes for the training step. In-model time went from 44.4 to 40.9 ms per step, against native's 42.6.
  - #478: the RL forward issues all its weight loads at once, at 0.917x the previous kernel's time.
- **Reconsider if:**
  - native's RMSNorm loses its fused kernel, through a torch or GPU change;
  - another backend or hardware needs the op. Restore the interface and tests; the Triton kernels are optional.

## `ple_hash_ids`

- **Retired:** 2026-12-23, #480.
- **Code:** last at 42a4a9d. Restore the files with
  `git checkout 42a4a9d -- torchtitan_kernels/interfaces/ple_hash_ids.py torchtitan_kernels/kernels/inductor_triton/ple_hash_ids tests/test_ple_hash_ids.py`.
  Then put back two entries:
  - its row in `interfaces/README.md`;
  - `"ple_hash_ids": "ple_hash_ids"` in `_OPS` in `benchmarks/e2e/e2e_kernels.py`, removed from `_NO_OP`.

  Reverting #480's merge commit does all of this at once.
- **What it was:**
  - The op: Qwen3.8 Flash Next's per-layer-embedding n-gram hash ids. Each token's document-local n-grams are XOR-mixed and hashed into table rows. It is integer arithmetic in int64, with no gradient.
  - The torchtitan point: the `ple_hash_ids` region (`NGramEmbedding.hash_ids` and `mix_hashes`).
  - The kernels: an inductor_triton backend, bitwise with native.
- **Why:** the native op is too small for a kernel to matter.
  - **Native cost:** one forward call per step and no backward, at 0.14-0.21 ms of device time per step (Qwen3.8 Flash Next 0.143 ms, Qwen4 35B-A3B 0.205 ms; d2e40da0 profiles).
  - **Training:** the kernel saved 0.13-0.19 ms per step, 0.005-0.007% of the step.
  - **RL:** at RL sizes the forward was 6.6x native, about 75 us per call (0e7b2f36 sweep), but with one call per step that is still small.
  - **Determinism:** it was also the one inductor_triton kernel whose regenerated config flipped in the 2026-12-23 determinism check (1 flip in 189 regenerations).
- **History:**
  - #43: the inductor_triton backend.
  - #340: one history-start scan and one specialization. At 4k tokens it went from 1.20x to 0.70x torch.compile's time.
- **Reconsider if:**
  - a model calls it many times per step, or at much larger token counts;
  - another backend needs the op. Restore the interface and tests.

## `gated_residual_write_gates`

- **Retired:** 2026-12-23, #481.
- **Code:** last at 2da00c5. Restore the files with
  `git checkout 2da00c5 -- torchtitan_kernels/interfaces/gated_residual_write_gates.py torchtitan_kernels/kernels/inductor_triton/gated_residual_write_gates tests/test_gated_residual_write_gates.py`.
  Then put back two entries:
  - its row in `interfaces/README.md`;
  - `"gated_residual_write_gates": "gated_residual_write_gates"` in `_OPS` in `benchmarks/e2e/e2e_kernels.py`, removed from `_NO_OP`.

  Reverting #481's merge commit does all of this at once.
- **What it was:**
  - The op: the per-stream write gates of Qwen3.8 Flash Next's gated residual, `2 * sigmoid(inject_TS / num_streams)`. Qwen4-MoE reuses the module.
  - The torchtitan point: the `gated_residual` region (`GatedResidual.write_gates`).
  - The kernels: an inductor_triton backend, bitwise with native, including a specialization for the strided column slice that torchtitan_recipes' `FusedGatedResidual` passes.
- **Why:** the native op is too small for a kernel to matter. On the d2e40da0 profiles, per step:

  | Config | Native (forward, backward, recompute) | Kernel | Saved (% of step) |
  |---|---|---|---|
  | Qwen3.8 Flash Next 125B-A6B | 2.14 ms (0.80, 0.54, 0.80) | 0.77 ms | 0.03% |
  | Qwen4 35B-A3B | 1.67 ms (0.62, 0.43, 0.62) | 0.73 ms | 0.033% |

  Native is 0.05-0.06% of the step. At RL sizes the forward was 1.73x native, about 6 us per call (0e7b2f36 sweep).
- **History:**
  - #6: the interface.
  - #49: the inductor_triton backend.
  - #370: the strided column-slice specialization (#363).
- **Reconsider if:**
  - a model runs it at a much larger share of the step;
  - another backend needs the op. Restore the interface and tests.

## `gdn_gate`

- **Retired:** 2026-12-23, #482.
- **Code:** last at 2da00c5. Restore the files with
  `git checkout 2da00c5 -- torchtitan_kernels/interfaces/gdn_gate.py torchtitan_kernels/kernels/triton/gdn_gate tests/test_gdn_gate.py`.
  Then put back three entries:
  - its row in `interfaces/README.md`;
  - `"gdn_gate": ("A_log_H", "dt_bias_H")` in `FSDP_BF16_PARAMETERS` in `tests/contract.py`;
  - `"gdn_gate": "gdn_gate"` in `_OPS` in `benchmarks/e2e/e2e_kernels.py`, removed from `_NO_OP`.

  Reverting #482's merge commit does all of this at once.
- **What it was:**
  - The op: the Gated DeltaNet gates, `g_TH = -exp(A_log_H) * softplus(a_TH + dt_bias_H)` and `beta_TH = sigmoid(b_TH)`.
  - The torchtitan point: the `gdn_gate` region (`InnerGDN._compute_gdn_gates`), used in Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8 Flash Next and Qwen4.
  - The kernels: a hand-written Triton backend, bitwise with native. That includes `dt_bias`'s fp32 gradient under FSDP, using the shared `column_sum_order` for the parameter gradients.
- **Why:** under 0.1% of the step everywhere. On the d2e40da0 profiles:

  | Config | Native per step | Native as % of step | Saved (% of step) |
  |---|---|---|---|
  | Qwen3.5 397B-A17B | 5.96 ms | 0.045% | 0.032% |
  | Qwen3.6 35B-A3B | 3.09 ms | 0.076% | 0.053% |
  | Qwen3.8 Flash Next 125B-A6B | 3.08 ms | 0.071% | (one-override run, within noise) |
  | Qwen4 35B-A3B | 2.59 ms | 0.091% | 0.068% |

  At RL sizes the forward was 2.85x native, about 13 us per call (0e7b2f36 sweep).
- **History:**
  - #178: the Triton backend.
  - #222: within torch.compile's time on every bench case.
  - #227: no flush to zero for denormals.
  - #390: `dt_bias` gradient in fp32, bitwise under FSDP.
- **Reconsider if:**
  - a model runs it at a much larger share of the step;
  - another backend needs the op. Restore the interface and tests.

## `mask_padded_routes`

- **Retired:** 2026-12-23, #483.
- **Code:** last at 2da00c5. Restore the files with
  `git checkout 2da00c5 -- torchtitan_kernels/interfaces/mask_padded_routes.py torchtitan_kernels/kernels/triton/mask_padded_routes tests/test_mask_padded_routes.py`.
  Then put back two entries:
  - its row in `interfaces/README.md`;
  - `"mask_padded_routes": "mask_padded_routes"` in `_OPS` in `benchmarks/e2e/e2e_kernels.py`, removed from `_NO_OP`.

  Reverting #483's merge commit does all of this at once.
- **What it was:**
  - The op: Dist-MoE's padded-route mask. Routes past each rank's real token count get zero scores and an out-of-range expert id.
  - The torchtitan point: `dist_moe_padded_route_mask` (`dist_moe.routed_experts._mask_padded_routes`).
  - The kernels: a hand-written Triton backend, bitwise with native, launched straight to its compiled kernel to skip `JITFunction`'s per-call host time.
- **Why:** under 0.1% of the step in every config. It runs in all 18 Dist-MoE priority configs. On the d2e40da0 profiles:
  - **Native cost:** 0.51-2.18 ms per step, at most 0.13% of the step (DeepSeek V3 671B, last PP stage: 0.61 ms).
  - **Training:** the best saving was 0.09% of the step (that same config).
  - **RL:** at RL sizes the forward was 1.93x native, about 6 us per call (0e7b2f36 sweep).
- **History:**
  - #3: the interface.
  - #320: the Triton backend.
  - #424: 512-route blocks.
  - #447: 128-route forward blocks up to 2048 routes, for RL.
- **Reconsider if:**
  - a model runs it at a much larger share of the step;
  - another backend needs the op. Restore the interface and tests.

## `sparse_indexer_kl`

- **Retired:** 2026-12-23, #484.
- **Code:** last at 087e548. Restore the files with
  `git checkout 087e548 -- torchtitan_kernels/interfaces/sparse_indexer_kl.py torchtitan_kernels/kernels/triton/sparse_indexer_kl tests/test_sparse_indexer_kl.py`.
  Then put back these entries:
  - its row in `interfaces/README.md`;
  - `"sparse_indexer_kl": "sparse_indexer_kl"` in `_OPS` in `benchmarks/e2e/e2e_kernels.py`, removed from `_NO_OP`;
  - the `sparse_indexer_kl` mention in `kernels/triton/mse_loss/README.md`;

  Reverting #484's merge commit does all of this at once.
- **What it was:**
  - The op: the sparse-indexer KL loss of DeepSeek V4 and Kimi K3.1, the indexer's log-softmax over its K selected slots against the teacher distribution, optionally mass-weighted.
  - The torchtitan point: the `indexer_loss` region.
  - The kernels: a hand-written Triton backend, bitwise with native. Its last-arrival tickets come from `kernels/triton/ticket_pool.py`.
- **Why:** its best end-to-end gain is under 0.3% of the step, the retirement threshold. On the d2e40da0 profiles:
  - **Native cost:** 12.4 ms per step in Kimi K3.1 Pro (last PP stage), 0.095% of the step.
  - **Training:** the kernel took 2.3 ms and saved 0.078% of the step.
  - **RL:** at RL sizes the forward was 3.3x native, about 40 us per call (0e7b2f36 sweep). It was tuned for DeepSeek V4 RL in #452, #462 and #468.
- **History:**
  - #153: the Triton backend.
  - #223 and #229: in-kernel loss in ATen's order.
  - #329: one-kernel forward at K = 512.
  - #428: K = 2048 kernels that skip slots past each row's last valid slot.
  - #452 and #462: one program per row for RL sizes.
  - #468: ticket pool.
- **Reconsider if:**
  - a model runs it at a much larger share of the step;
  - RL generators become a priority for this op (3.3x native in the RL regime);
  - another backend needs the op. Restore the interface and tests.

## `qsa_block_kl`

- **Retired:** 2026-12-23, #485.
- **Code:** last at 087e548. Restore the files with
  `git checkout 087e548 -- torchtitan_kernels/interfaces/qsa_block_kl.py torchtitan_kernels/kernels/triton/qsa_block_kl tests/test_qsa_block_kl.py`.
  Then put back these entries:
  - its row in `interfaces/README.md`;
  - `"qsa_block_kl": "qsa_block_kl"` in `_OPS` in `benchmarks/e2e/e2e_kernels.py`, removed from `_NO_OP`;
  - the `qsa_block_kl` mention in `kernels/triton/mse_loss/README.md`;

  Reverting #485's merge commit does all of this at once.
- **What it was:**
  - The op: the query-selected-attention block KL loss of Qwen3.8 Flash Next and Qwen4: the indexer's block scores against the teacher's block distribution, summed over queries.
  - The torchtitan point: the `indexer_loss` region.
  - The kernels: a hand-written Triton backend, bitwise with native. Its fused forward's counters come from `kernels/triton/ticket_pool.py`.
- **Why:** its best end-to-end gain is under 0.3% of the step, the retirement threshold. On the d2e40da0 profiles:
  - **Qwen4 35B-A3B:** native 7.07 ms per step, 0.249% of the step. The kernel took 0.98 ms and saved 0.215% of the step.
  - **Qwen3.8 Flash Next 125B-A6B:** native 4.09 ms per step, 0.094% of the step. Its one-override run is within noise.
  - **RL:** at RL sizes the forward was 3.1x native, about 31 us per call (0e7b2f36 sweep).
- **History:**
  - #154: the Triton backend.
  - #217: Triton kernels at torch.compile's speed.
  - #238: every CTA's sum in the fused forward.
  - #468: ticket pool.
- **Reconsider if:**
  - a model runs it at a much larger share of the step;
  - RL generators become a priority for this op (3.1x native in the RL regime);
  - another backend needs the op. Restore the interface and tests.

## `gated_residual_mix_activation`

- **Retired:** 2026-12-23, #486.
- **Code:** last at 087e548. Restore the files with
  `git checkout 087e548 -- torchtitan_kernels/interfaces/gated_residual_mix_activation.py torchtitan_kernels/kernels/inductor_triton/gated_residual_mix_activation tests/test_gated_residual_mix_activation.py`.
  Then put back these entries:
  - its row in `interfaces/README.md`;
  - `"gated_residual_mix_activation": "gated_residual_mix_activation"` in `_OPS` in `benchmarks/e2e/e2e_kernels.py`, removed from `_NO_OP`;

  Reverting #486's merge commit does all of this at once.
- **What it was:**
  - The op: the mixing activation of Qwen3.8 Flash Next's gated residual. Qwen4-MoE reuses the module.
  - The torchtitan point: the `gated_residual` region.
  - The kernels: an inductor_triton backend, bitwise with native, with specializations for the strided column slices that torchtitan_recipes' `FusedGatedResidual` passes.
- **Why:** its best end-to-end gain is under 0.3% of the step, the retirement threshold. On the d2e40da0 profiles:
  - **Qwen4 35B-A3B:** native 5.28 ms per step, 0.186% of the step. The kernel took 2.17 ms and saved 0.109% of the step.
  - **Qwen3.8 Flash Next 125B-A6B:** native 4.54 ms per step, 0.105% of the step. Its one-override run is within noise.
  - **RL:** at RL sizes the forward was 1.65x native, about 4 us per call (0e7b2f36 sweep).
- **History:**
  - #5: the interface.
  - #46: the inductor_triton backend.
  - #330: benchmarked against strict-pointwise torch.compile.
  - #369: strided column-slice specializations.
- **Reconsider if:**
  - a model runs it at a much larger share of the step;
  - another backend needs the op. Restore the interface and tests.

## `qwen3_8_flash_next_rope`

- **Retired:** 2026-12-23, #487.
- **Code:** last at 087e548. Restore the files with
  `git checkout 087e548 -- torchtitan_kernels/interfaces/qwen3_8_flash_next_rope.py torchtitan_kernels/kernels/inductor_triton/qwen3_8_flash_next_rope tests/test_qwen3_8_flash_next_rope.py`.
  Then put back these entries:
  - its row in `interfaces/README.md`;
  - `"qwen3_8_flash_next_rope": "qwen3_8_flash_next_rope"` in `_OPS` in `benchmarks/e2e/e2e_kernels.py`, removed from `_NO_OP`;
  - `qwen3_8_flash_next_partial_rope.py`'s import of `native_qwen3_8_flash_next_rope`, in place of the `_rotate_rope` copy (with its `_cache_rows` and `_mrope_cache_rows`) that this retirement moved there;

  Reverting #487's merge commit does all of this at once.
- **What it was:**
  - The op: Qwen3.8 Flash Next's MRoPE rotation of the attention and indexer queries and keys, with text and multimodal positions. Qwen4 reuses it.
  - The torchtitan point: the `rope` region.
  - The kernels: an inductor_triton backend, bitwise with native, one int64-indexed specialization per layout.
  - **Still present:** its reference rotation lives on as `_rotate_rope` in `interfaces/qwen3_8_flash_next_partial_rope.py`, which `qwen3_8_flash_next_partial_rope` (kept) uses.
- **Why:** its best end-to-end gain is under 0.3% of the step, the retirement threshold. On the d2e40da0 profiles:
  - **Qwen4 35B-A3B:** native 3.72 ms per step, 0.131% of the step. The kernel took 0.47 ms and saved 0.114% of the step.
  - **Qwen3.8 Flash Next 125B-A6B:** native 6.73 ms per step, 0.155% of the step. Its one-override run is within noise.
  - **RL:** at RL sizes the forward was 3.65x native, about 21 us per call (0e7b2f36 sweep).
- **History:**
  - #52: the inductor_triton backend.
  - #255: one int64-indexed specialization per layout.
  - #326: the indexer query below 8k tokens saves only the inputs.
- **Reconsider if:**
  - a model runs it at a much larger share of the step;
  - another backend needs the op. Restore the interface and tests.

## `attn_output_gate_flat`

- **Retired:** 2026-12-23, #488.
- **Code:** last at d8c9549. Restore the files with
  `git checkout d8c9549 -- torchtitan_kernels/interfaces/attn_output_gate_flat.py torchtitan_kernels/kernels/inductor_triton/attn_output_gate_flat torchtitan_kernels/kernels/triton/attn_output_gate_flat tests/test_attn_output_gate_flat.py`.
  Then put back these entries:
  - its row in `interfaces/README.md`;
  - `"attn_output_gate_flat": "attn_output_gate_flat"` in `_OPS` in `benchmarks/e2e/e2e_kernels.py`, removed from `_NO_OP`;

  Reverting #488's merge commit does all of this at once.
- **What it was:**
  - The op: Kimi K3's attention output gate, `out_THV * sigmoid(gate_TD)` with the gate flat over heads.
  - The torchtitan point: Kimi's `attn_output_gate` region.
  - The kernels: an inductor_triton backend and a hand-written Triton backend, both bitwise with native.
  - **Not this op:** Qwen3.5's gate, the `attn_output_gate` interface on torchtitan's `qwen3_5_attn_output_gate` point, is a separate interface and stays.
- **Why:** its best end-to-end gain is under 0.3% of the step, the retirement threshold. On the d2e40da0 profiles:
  - **Kimi K3 512 4k, last PP stage:** native 8.73 ms per step, 0.347% of the step. The kernel took 4.48 ms and saved 0.169%.
  - **The other three Kimi configs:** native 0.08-0.24% of the step, saving 0.045-0.117%.
  - **RL:** at RL sizes the forward was 1.71x native, about 8 us per call (0e7b2f36 sweep).
- **History:**
  - #2: the interface.
  - #36: the inductor_triton backend.
  - #161: one int64 specialization per layout.
  - #323: Kimi's head shape pinned.
  - #426: the Triton backend, bitwise with native.
  - #436: the sigmoid backward in ATen's order.
- **Reconsider if:**
  - a model runs it at a much larger share of the step;
  - another backend needs the op. Restore the interface and tests.

## `residual_sum_and_rmsnorm`

- **Retired:** 2026-12-23, #489.
- **Code:** last at d8c9549. Restore the files with
  `git checkout d8c9549 -- torchtitan_kernels/interfaces/residual_sum_and_rmsnorm.py torchtitan_kernels/kernels/triton/residual_sum_and_rmsnorm tests/test_residual_sum_and_rmsnorm.py`.
  Then put back these entries:
  - its row in `interfaces/README.md`;
  - `"residual_sum_and_rmsnorm": ("weight_D",)` in `FSDP_BF16_PARAMETERS` in `tests/contract.py`;
  - `"residual_sum_and_rmsnorm": "residual_sum_and_rmsnorm"` in `_OPS` in `benchmarks/e2e/e2e_kernels.py`, removed from `_NO_OP`;

  Reverting #489's merge commit does all of this at once.
- **What it was:**
  - The op: the residual add followed by a weighted RMSNorm, `h = residual + delta; rms_norm(h, weight)`, returning both.
  - The torchtitan point: the fork's `residual_sum_and_rmsnorm` override point. It covers an RMSNorm with a weight inside upstream's `residual_sum_and_norm` region, in DeepSeek V3, gpt-oss, Kimi K2.7, Llama 3, Qwen3 and others.
  - The kernels: a hand-written Triton backend, bitwise with native.
- **Why:** its best end-to-end gain is under 0.3% of the step, the retirement threshold. On the d2e40da0 profiles:
  - **Training:** in the six priority configs, native is 0.25-1.07% of the step, but the fused kernel saves little of it. The best is DeepSeek V3 671B, first PP stage: 4.89 ms native, 4.29 ms kernel, 0.129% of the step. Llama 3 405B saved 0.017%, Qwen3 235B 0.053%.
  - **Why the ceiling is low:** the fused forward moves 8 bytes per element against native's 10, so it can't beat native by more than 1.25x. It landed under a gate exception (forward 1.2x native, backward 1.55x).
  - **RL:** at RL sizes the forward was 1.22x native, about 2 us per call (0e7b2f36 sweep).
- **History:**
  - #310: the Triton backend.
  - #417: rereads h and the weight at D = 16384.
  - #435: the backward prefetches the next row into L2.
  - #443 and #457: bitwise at D in (3072, 4096) and D <= 512, including with a frozen weight.
  - #456: native's backward on an output gradient that isn't 16-byte aligned.
- **Reconsider if:**
  - a model runs it at a much larger share of the step;
  - another backend needs the op. Restore the interface and tests.

# Do we need the `*_int64_indexing` kernel variants?

2026-12-17, measured on GB300 (torch 2.17.0.dev20261215, Triton 3.9.0 unless
noted).

## Verdict

**Replace each op's int32 + int64 pair with one int64 specialization per
layout**, compiled with Inductor's `avoid_32bit_indexing_guards`, and keep
gating against plain `torch.compile` (every removal PR passes it).

| Question | Answer |
|---|---|
| Do real runs pass 2^31 elements per call? | Yes, for dense FFNs: four recipes run swiglu past 2^31 within GB300 memory (Llama 3 70B 1M tokens TP8: 3.5x; Qwen3 14B: 2.7x, up to 5.3x; Qwen3.5 9B RL: 1.5x; Llama 3 8B at its 81,920 max: 1.09x), and Kimi K3's 1M-token config by 3% on its one dense layer. Every Dist-MoE production config stays below half the limit. So coverage past 2^31 is needed, but only rarely exercised. |
| What does int64 cost? | Tuned single int64 specialization vs tuned int32: **1.03x per kernel** (geomean, 5 non-rope ops, 4k-256k tokens). Exceptions: cos_sin_rope **1.08x at 4k to 1.20x at 64k+** and the partial ropes 1.04-1.09x (per-element div/mod by runtime sizes in the index math), and gdn_split_in_proj's backward **1.1-1.4x** (a six-input cat whose address math becomes the bottleneck). complex_rope, once tuned, is faster in int64. Inductor's own static-shape int64 build costs 1.015x over 8 ops, and nothing for the ropes (division by constants). |
| Does it move a training step? | No: these ops are 0.3-5% of a step; even today's *untuned* int64 copies forced on every call cost at most +0.35% of step time on any recipe modeled; tuned, under 0.1%. One op is the exception: gdn_split_in_proj's backward pays 1.1-1.4x for int64 (a six-input cat whose address math becomes the bottleneck), ~0.2-0.3% of a Qwen3.5/3.6 step (#180). |
| What does the pair cost us? | 53 of 128 generated files; int64 copies tuned only at their huge compile size (forced onto smaller cases: up to 3.45x slower); reductions whose copy sums in another order (results change when a batch grows past 2^31); and coverage gaps (several layouts had no copy and raised). |

**Rope exception.** For ops whose index math divides by symbolic sizes per
element (cos_sin_rope, partial_rope, the flash_next ropes), first
compile the dims every model fixes as constants (in progress for
cos_sin_rope; it's what closed mla_qk's gap in #82), which removes the
division. Keep an int32 path only if a measured model step moves; today none
does (rope ops are ~0.3% of a step).

complex_rope, the worst as-is case (bwd 1.40x), is no exception once tuned: the single int64 specialization is 0.98x fwd / 0.905x bwd against the tuned baseline (1.02x / 0.99x at 4k; 0.97x / 0.80x at 256k, where the baseline runs its copies). Its as-is penalty was the copies' configs, not int64.

## 1. What the variants are

Each `inductor_triton` op compiles a specialization with every dim symbolic at
a small size hint (4096 tokens). Inductor then indexes with int32 and records
guards like `s39*s6 <= 2147483647`, which the runtime checks per call. For
larger inputs, recipes add a copy compiled at 2^31 elements, where Inductor
indexes with int64 and records no such guard: `bf16` + `bf16_int64_indexing`.
The kernel code differs mechanically (`tl.program_id(0).to(tl.int64)`,
`tl.arange(...).to(tl.int64)`, int args annotated `tl.int64`), but the copy is
a separate compile: its own launch configs (tuned only at its compile size),
sometimes its own fusion (cos_sin_rope: 2 kernels vs 4), and for reductions
its own summation order.

- 26 recipes on main have int64 copies; 53 of 128 generated files were copies
  (at ccf3387).
- Without a fitting specialization the runtime raises `ValueError`; the
  interfaces don't fall back to native, so a run would crash.
- Coverage gaps: complex_rope `one_kv_head` / `query_rows_one_head`,
  qwen3_8_flash_next_rope indexer specs, residual_sum `bf16_1024`, generic-D
  specs, situ_glu `bf16_unbounded_up`, muse_spark_attention_output
  `token_major_ungated`, fp32_to_bf16_split `hi_mid_lo_rows` had no copy, and
  several copies still guard a second tensor (rope keys) at 2^31.
  `avoid_32bit_indexing_guards` removes every one of these: the regenerated
  specializations carry zero `2147483647` guards.

## 2. Where real runs reach 2^31

### Per-call token counts (torchtitan main)

With `Tmb = num_tokens_per_microbatch_per_dp_rank` (one forward, one DP rank,
shared by the TP and CP groups; PP and grad accumulation never split it):

| Op kind | Shape per call |
|---|---|
| norms, residual adds | `[Tmb/(cp*tp), D]` (sequence parallel) |
| RoPE, attention gates, GDN split, MLA kv | `[Tmb/cp, H/tp, ...]` |
| dense / shared-expert FFN activation | `[Tmb/cp, 2, F/tp]` |
| routed-expert activation | rows on the EP rank (~`Tmb/(cp*tp) * top_k`); **never called under Dist-MoE**, which runs its own kernels |
| LM head ops (logit postprocess, LM-head fp32 split) | `[Tmb/(cp*8), V/tp]`: one of 8 `ChunkedLossWrapper` chunks |

### Recipes (77 training recipes)

Joined with each op's exact threshold (binary search of
`REGION.specialization()` on fake inputs, at each recipe's sharding): 307
(recipe, op) checks; 8 recipes cross, 60 stay below 0.25 of the limit.

| ratio | recipe | op | per-call T | int64 from | memory-grounded? |
|---:|---|---|---:|---:|---|
| 3.50 | `llama3_70b` (by name: 1M tokens, TP8) | swiglu | 1,048,576 | 299,594 | **fits: 267.6 GiB (memory-maxed)** |
| 2.66 | `qwen3_14b` (by name, full remat) | swiglu | 163,840 | 61,681 | **fits: 139 GiB; 327,680 fits at 247 GiB (5.3x)** |
| 1.75 | `llama3_8b` (by name: 128K) | swiglu | 131,072 | 74,899 | **OOM; max fit 81,920 (1.09x)** |
| 1.50 | Qwen3.5 9B RL recipe | swiglu | 131,072 | 87,382 | **fits: 83 GiB** (pretraining equivalent) |
| 1.12 | `deepseek_v3_671b` (by name: EP2, no PP) | dense swiglu | 65,536 | 58,255 | **not viable: at capacity by 8,192; OOM at 28,672** |
| 1.03 | Kimi K3, 1M-token config, 512 GPUs | situ_glu (1 dense layer) | 32,768 | 31,776 | measured 216 GiB |
| 0.52 | Kimi K3, 16k / 256k configs | situ_glu dense | 16,384 | 31,776 | measured 221-231 GiB |
| <=0.13 | every Dist-MoE production config (DSV3 671B, Kimi K3 4k/64k, Muse Spark, Qwen3.5 397B, Qwen4, Flash Next, Qwen3 235B) | — | — | — | measured 210-269 GiB |

GB300 memory (fake process group, one real rank, real recipe config): four of the five by-name recipes run swiglu past 2^31 within
GB300 memory. Llama 3 8B (default remat) fits 81,920 tokens/rank at 246-259
GiB and runs out at 90,112 (the by-name 128K doesn't fit), still 1.09x past
swiglu's limit. Qwen3 14B (full remat) fits 163,840 at 139 GiB and 327,680 at
247 GiB. Llama 3 70B (TP8) fits its 1M tokens at 267.6 GiB. Qwen3.5 9B (RL
recipe, as a pretraining equivalent) fits 131,072 at 83 GiB. DeepSeek-V3
671B's by-name parallelism is at capacity by 8,192 tokens (and at 65,536 cuDNN
varlen attention hits its own int32 limit first). Measured production configs sit at 216-269
GiB of 276.6 with 4K-32K tokens per CP rank, far below every MoE op's limit.

MODEL_DIMS entries that overstate the risk: Llama 3 405B and Qwen3.8 2.4T
unsharded (no real recipe; real runs are TP8/TP4), LM-head ops (T is a loss
chunk, Tmb/8), norm/residual ops (T is the SP shard), routed-expert entries
(Dist-MoE recipes never call them).

## 3. What int64 costs

Noise floor (same kernel in both runs): geomean 1.002x, p5-p95 0.95-1.04x.

**Today's int64 copies, forced** (905 fwd/bwd cases where the default would
run int32; `bench_int32.csv` vs `bench_int64.csv`): 1.068x geomean, 1.064x
time-weighted. **Tuned single int64 specialization** (regenerated with
`avoid_32bit_indexing_guards`, both arms generated and tuned with the same
torch; `bench_regen_wt*.csv`): 1.03x for non-rope ops.

| op | as-is int64 fwd | as-is int64 bwd | as-is worst | tuned single-int64 fwd | tuned bwd | tuned worst |
|---|---:|---:|---:|---:|---:|---:|
| attn_output_gate | 1.041 | 0.999 | 1.15 | – | – | – |
| attn_output_gate_flat | 1.037 | 1.001 | 1.08 | – | – | – |
| clamped_swiglu | 1.123 | 1.066 | 1.14 | – | – | – |
| complex_rope | 0.883 | 1.401 | 1.59 | – | – | – |
| cos_sin_rope | 1.143 | 1.048 | 1.83 | 1.118 | 1.203 | 1.41 |
| fp32_to_bf16_split | 1.012 | – | 1.16 | – | – | – |
| gated_residual_add_residuals | 0.972 | 1.187 | 1.62 | – | – | – |
| gated_residual_read_streams | 0.994 | 1.027 | 1.07 | – | – | – |
| gdn_split_projections | 1.004 | 1.068 | 1.12 | 0.988 | 1.049 | 1.12 |
| limited_swiglu | 0.999 | 1.015 | 1.04 | – | – | – |
| mla_kv | 1.014 | 1.024 | 1.07 | – | – | – |
| muse_glimmer_logit_postprocess | 1.014 | 1.003 | 1.01 | – | – | – |
| muse_spark_attention_output | 0.989 | 1.026 | 1.16 | – | – | – |
| muse_spark_input_scaled_rmsnorm | 0.985 | 1.283 | 2.33 | – | – | – |
| muse_spark_logit_postprocess | 1.009 | 1.007 | 1.03 | 1.003 | 0.999 | 1.02 |
| muse_spark_residual | 1.003 | 1.101 | 1.37 | – | – | – |
| partial_rope | 1.031 | 1.023 | 1.11 | – | – | – |
| ple_conv | 1.033 | 1.101 | 1.23 | 1.019 | 1.084 | 1.23 |
| qwen3_8_flash_next_partial_rope | 1.272 | 1.061 | 1.44 | – | – | – |
| qwen3_8_flash_next_rope | 1.014 | 1.013 | 1.07 | – | – | – |
| residual_sum_and_offset_rmsnorm | 1.007 | 1.024 | 1.09 | 1.012 | 1.020 | 1.33 |
| situ_glu | 1.064 | 1.041 | 1.15 | – | – | – |
| swiglu | 1.086 | 1.073 | 3.45 | 1.036 | 1.034 | 1.35 |

Tuning removes the as-is outliers (swiglu's 3.45x was a config tuned at
F=8192 running F=256; complex_rope's bwd 1.40x becomes 0.905x: the tuned single
int64 specialization is faster than the tuned baseline, 96 cases, 0.98x fwd).
What remains is cos_sin_rope: 1.078x at 4k, 1.159x at 16k, 1.199x at 64k,
1.207x at 256k.

**Inductor's own int64 cost** (`torch.compile`, static shapes, int32 vs every
kernel forced to int64; `bench_compile_i*.csv`): 8 ops at 16k and 64k tokens, 422 fwd/bwd cases: **1.015x geomean**.

| op | compile int64/int32 fwd | bwd | worst |
|---|---:|---:|---:|
| attn_output_gate | 0.999 | 0.994 | 1.01 |
| complex_rope | 0.997 | 1.000 | 1.04 |
| cos_sin_rope | 1.039 | 0.981 | 1.23 |
| gdn_split_projections | 1.013 | 1.218 | 1.35 |
| muse_spark_logit_postprocess | 0.993 | 0.999 | 1.00 |
| partial_rope | 0.980 | 0.991 | 1.00 |
| residual_sum_and_offset_rmsnorm | 0.992 | 0.972 | 1.05 |
| swiglu | 1.067 | 1.044 | 1.72 |

At static shapes the ropes divide by constants (a multiply-shift), and int64
costs them nothing. So our frozen cos_sin_rope's 1.12-1.20x comes from int64
division by *runtime* sizes, not from the index width itself: making the dims
static removes it.

## 4. Does it move a step?

Per-microbatch time from measured tokens/s/GPU (or estimated where noted);
op time = calls per microbatch x (fwd+bwd) at each recipe's per-call shape.
Ratios here are today's *untuned* int64 copies, an upper bound.

| recipe | microbatch | int64-capable ops' share | int64 delta (untuned) | throughput source |
|---|---:|---:|---:|---|
| Kimi K3, 1M tokens, 512 GPUs | 86.69 s | 0.29% | +0.004% | measured |
| Kimi K3, 16k tokens, 512 GPUs | 9.85 s | 1.29% | +0.032% | measured |
| Muse Spark 816B-A42B, Dist-MoE, 64 GPUs | 1.85 s | 1.57% | +0.323% | measured |
| Qwen4 35B-A3B | 1.82 s | 4.89% | +0.185% | measured |
| Qwen3.8 Flash Next 125B, Dist-MoE | 1.42 s | 5.17% | +0.346% | est. from measured 416 TFLOP/s |
| Llama 3 8B @8K/rank | 0.39 s | 3.68% | +0.066% | est. 45% MFU |
| `llama3_8b` by name @128K | 10.92 s | 1.89% | +0.056% | est. 45% MFU |
| `qwen3_14b` by name @160K | 25.21 s | 1.37% | +0.049% | est. 45% MFU |

## 5. Options

| Option | Variants | Cost | Coverage | Batch invariance at 2^31 |
|---|---|---|---|---|
| Today: int32 + int64 copy | 2 per layout | none below 2^31 | gaps | breaks for reductions |
| **1. One int64 spec (`avoid_32bit_indexing_guards`)** | **1** | **~3%/kernel, <0.1% step** | **complete** | **holds** |
| 2. One source, constexpr int32/int64 switch (needs generate to post-process) | 1 file, 2 compiles | none | complete | holds if the transform keeps the config |
| 3. int32 only + native fallback past 2^31 | 1 | none | via native | breaks (native differs) |

## 6. Methodology note: the gate baseline

At static shapes `torch.compile` picks int32 whenever sizes fit, so the gate's
`torch.compile` row is an int32 baseline: an int64-only kernel spends ~1.5%
(up to 4-7% for swiglu) of the 1.10x budget on index width alone. #151 first
added a `torch.compile (int64)` bench row for this; it was dropped at review,
and every removal PR passes against plain `torch.compile` anyway.

## 7. Does `avoid_32bit_indexing_guards` do what it should?

Yes, checked three ways on the 14 migrated ops (#157-#180):

- **What it does** (Inductor `expr_fits_within_32bit`): a size Inductor can't
  prove fits in int32 gets int64 indexing and no guard; without the option it
  reads the size hint, picks int32 and guards `<= 2147483647`.
- **Generated code:** all 242 kernels index with int64
  (`tl.program_id(..).to(tl.int64)`), every integer argument is annotated
  `tl.int64` (so products of sizes in the index math are 64-bit), no index is
  cast to int32, and no specialization keeps a `2147483647` guard.
- **Real runs past 2^31:** each of the 49 specializations ran on GB300 at
  the smallest token count that puts its largest tensor past 2^31 elements,
  forward and backward, against native: all bitwise identical (84 model
  layouts, plus test-case layouts for the 12 specializations no model reaches).
  The ops' `test_int64_indexing` tests check dispatch on meta tensors only; this
  is the first numerics check past 2^31.

One trap found on the way: the rope tests' cos/sin cache has 4096 rows, and
`mrope_positions(T)` produces positions up to ~T, so a multimodal case built at
1M tokens indexes past the cache and trips a device-side assert. The check
tiles a 2048-token multimodal row instead.

## Caveats

- The regeneration experiment used torch 2.16.0.dev20261105 for both
  arms; the manifests pin 2.17.0.dev20261215. Removal PRs regenerate with the
  pinned nightly.
- residual_sum_and_offset_rmsnorm's generic all-symbolic-D spec failed
  "kernel differs from the compiled reference" in the int64 regeneration
  (passed in the int32 baseline): likely the reduction tuner's known
  sum-order admission bug (#118), now superseded for reductions by the
  bitwise-with-ATen design. Its D-pinned specs, which models use, passed.
- Step-time shares use calls/layer and layer counts from the configs and, for
  three rows, MFU-based throughput estimates.
- Memory probes use torchtitan's fake process group (one real rank, logical
  world size 8 or 64): activation memory is real; communication buffers are not.

## PRs

- **#151** (merged): `AGENTS.md` with the index-width rules (four bullets),
  and the README Shapes section. Its first version also added a
  `torch.compile (int64)` bench row; that was dropped at review.
- **Per-op migrations**, drafts, one op each: `avoid_32bit_indexing_guards`
  in the recipe, `*_int64_indexing` specs and files deleted, regenerated with
  the pinned torch 2.17.0.dev20261215 / Triton 3.9.0 on GB300, op tests green,
  every case's kernel int64. Time ratios (geomean over each op's cases, 4k-256k
  tokens; lower is faster for this PR):

| PR | op | vs main's kernel fwd / bwd | vs `torch.compile` fwd / bwd |
|---|---|---|---|
| #157 | situ_glu | 1.056 / 0.987 | 1.064 / 0.988 |
| #158 | muse_spark_logit_postprocess | 0.994 / 1.002 | 0.996 / 0.986 |
| #159 | limited_swiglu | 1.003 / 1.010 | 1.010 / 0.991 |
| #160 | muse_glimmer_logit_postprocess | 1.002 / 1.000 | 1.001 / 1.000 |
| #161 | attn_output_gate_flat | 1.040 / 0.999 | 1.049 / 0.997 |
| #162 | gdn_split_projections | 0.997 / 1.052 | 0.910 / 0.992 |
| #164 | gated_residual_read_streams | 0.996 / 1.010 | 0.961 / 0.996 |
| #169 | swiglu | 1.018 / 1.031 | 1.075 / 0.368 |
| #173 | mla_kv | 1.018 / 0.988 | 1.005 / 0.904 |
| #174 | mla_qk | 0.934 / 1.032 | 0.650 / 0.757 |
| #175 | partial_rope | 1.046 / 1.037 | 1.066 / 1.078 |
| #177 | qwen3_8_flash_next_partial_rope | 1.023 / 1.093 | 0.878 / 1.068 |
| #179 | complex_rope | 0.922 / 0.897 | 0.496 / 0.399 |
| #180 | gdn_split_in_proj | 1.004 / 1.155 | 0.758 / 0.902 |

Every PR passes the gate against `torch.compile` (geomean <= 1.10x, no case
> 1.25x). Notes:

- **gdn_split_in_proj (#180) is the one real int64 cost: backward 1.10-1.43x
  of main's int32 kernel** (geomean 1.16x; forward 1.00x). Its backward is a
  cat of six gradients per key head (six masked loads per element), and int64
  address math makes it instruction-bound: re-pinned to main's tile the int64
  kernel takes 536 us vs main's 275 us (Qwen3.5 27B, 16k tokens), and the
  tuner's tile (387 us) was the best of eight tried, so it isn't a tuning
  miss. It's still 0.56-1.06x of `torch.compile` per case. Step share of the
  extra time: ~0.2-0.3% for Qwen3.5 0.8B-27B and Qwen3.6 (45% MFU estimate),
  the largest of any op but within the <=0.35% that section 4 treats as not
  moving a step. Recommendation: merge as is; keep main's pair for this op
  only if you set the bar below ~0.3%. The few cases at 0.86x of native
  (Qwen3.8 2.4T, >= 64k tokens) are the same on main (native's backward
  switches to a faster path at those sizes), not this PR.
- **vs main's kernel** is within 0.99-1.04x for most ops. Above that:
  situ_glu fwd 1.06x and gdn_split_projections bwd 1.05x (both well inside
  the gate, 1.06x / 0.99x of compile), and the two partial ropes
  (#175 1.05x / 1.04x, #177 1.02x / 1.09x): the rope exception, index math
  that divides by runtime sizes. Rope ops are ~0.3% of a step, so this is
  ~0.01-0.03% of step time; compiling their fixed dims as constants
  (`SPECIALIZATION_STATIC_DIMS`) is the follow-up that removes the division.
  complex_rope (#179) gets *faster* (0.92x / 0.90x): main's copies were
  mistuned, as the regeneration experiment found.
- **Gate margins:** worst case vs `torch.compile` is 1.16x (complex_rope,
  one case), worst geomean 1.08x (partial_rope bwd); native
  speedup is >= 1.80x geomean and >= 1.05x on every case except
  gdn_split_in_proj's pre-existing 0.86x above.
- **swiglu bwd 0.365x vs compile** (#169) is not an int64 effect:
  `torch.compile`'s swiglu backward is ~2.7x slower than the frozen kernel in
  both widths (the recipe writes both gradient halves from one kernel).
- **mla_qk / complex_rope** are far ahead of compile (0.40-0.75x) because of
  earlier recipe work (#82 constant dims, 2D tiling), unchanged by int64.

**Not yet migrated** (not in these PRs): cos_sin_rope (the 1.08-1.20x rope
cost applies; constant dims first), clamped_swiglu, the reductions
(residual_sum_and_offset_rmsnorm, muse_spark_residual,
muse_spark_input_scaled_rmsnorm, gated_residual_add_residuals,
muse_spark_attention_output, ple_conv), attn_output_gate, fp32_to_bf16_split
and qwen3_8_flash_next_rope.

# What ptxv can verify about our kernels

2026-12-19, GB300 (sm_103), torch 2.17.0.dev20261215, Triton 3.9.0,
[ptxv](https://github.com/meta-pytorch/ptxv) 0.1.0 at 87630cb (main,
2026-12-09; the latest commit).

Our tests check numerics on sampled inputs: bitwise with native,
deterministic (two runs agree), batch invariant. ptxv is a model checker for
Blackwell kernels. This log covers what it checks, what it found on planted
bugs and on every merged Triton kernel, and which properties we could adopt.

## Verdict

- **Execution safety works today and is cheap.** For one captured launch, ptxv
  explores every schedule the hardware may pick and reports out-of-bounds
  accesses, data races, deadlocks, reads of uninitialized memory and
  nondeterminism. It caught 6 of the 7 planted bugs, including 5 that our tests
  miss. On 41 of the 51 forward and backward passes of the 26 merged Triton ops,
  it checked every kernel at a 16-token model shape: median 3.4 s per kernel,
  9 minutes for everything.
- **Merged kernels: no memory, race or deadlock finding in our code**, in the
  triton backends or the inductor_triton ones.
  - What it did report is in the SASS that ptxas generated: register
    scoreboard hazards in 21 of 71 Triton kernels. Under ptxv's GB300
    hardware profile 12 remain. Every such kernel's GPU output is bitwise
    equal to native in our tests, so these need triage with the ptxv authors
    before we treat them as bugs.
  - 10 passes couldn't be checked: ptxv doesn't yet model an operand modifier
    (`FADD2 ... .NP`) that Triton 3.9 emits.
- **Equivalence proofs mostly don't apply yet.** ptxv can prove that two
  kernels compute bitwise-identical outputs for *every* input of the captured
  shape. That would turn our sampled bitwise check into a proof. But it
  doesn't yet track bf16 outputs that combine several inputs. It also refuses
  kernels whose control flow depends on the data, and `exp`, `sigmoid` and
  division all branch on their input. No merged op got a proof (section 6).
- **Proposal** (section 7): adopt five execution properties now, measured per
  kernel at a model shape and reported, not gated. Make it a gate once the
  scoreboard findings are triaged. Track equivalence and NaN/Inf as opt-in.

## 1. What ptxv is

ptxv captures one kernel launch from a running PyTorch program, with its
machine code, launch shape and input bytes. It lifts the SASS to its own IR and
simulates the machine: every warp, the async units, barriers, and the PTX
memory model. It then explores the orders in which the hardware may schedule
the warps, checking properties on every state it reaches. When every barrier
and wait is determined, a certificate shows that one run decides every schedule
(`certified`), which is what makes our kernels take seconds.

It works on SASS, so it checks what actually runs, compiler included. It
needs no source. Every verdict holds for the captured launch shape and input
bytes only. Its README warns that a `clean` verdict is not a proof: a finding
comes with a schedule you can replay; a clean result could be a model gap.

## 2. The properties

| Property | ptxv's check | For which inputs and schedules | Our tests today |
|---|---|---|---|
| No out-of-bounds access | `fault`: a global access outside every captured allocation, shared memory outside its size, TMA outside its box | captured inputs, every schedule | none; an out-of-bounds read inside the caching allocator's block doesn't crash |
| No data race | `race`: two conflicting accesses not ordered by happens-before (global, shared, TMEM, async units vs registers) | captured inputs, every schedule | the determinism test, when the race shows up in two runs |
| No deadlock or livelock | `deadlock`: no actor can move before every thread exits, or a fair cycle makes no progress; `--residency` limits how many CTAs are resident | captured inputs, every schedule | a test hangs |
| No read of uninitialized memory | `violation` (S-INIT): an output depends on bytes nothing wrote, or a read of unwritten shared memory | captured inputs, every schedule | none |
| Deterministic | `nondeterministic`: two schedules compute an output with different operations (fp atomics) | every schedule | two runs agree |
| Barrier, TMA, TMEM, cluster protocols | `violation` / `contract`: mbarrier counts and parity, `expect_tx` bytes, TMEM alloc/dealloc, proxy fences, `.aligned` by a partial warp, a CTA exiting while a peer uses its memory | captured inputs, every schedule | none |
| SASS register hazards | `contract` / `violation`: a register read or overwritten while a variable-latency instruction may still be using it (from the control bits ptxas wrote) | every path of the kernel | none |
| The model matches the GPU | `sim_equals_gpu`: the simulated outputs equal the captured GPU outputs bit for bit | captured inputs | n/a |
| No NaN / Inf from finite inputs | `nonfinite-output` (opt-in): names the instruction that produced the first Inf or NaN (overflow, 0/0, inf - inf) | captured inputs | none |
| Bitwise equal to native | `compare` level L0: equal for **every** input of the captured shape | every input of that shape | sampled inputs |
| Same function, bounded difference | L1 (same exact function, with a proven per-output bound), L2 (no less accurate than the reference) | every input of that shape | none |
| Elementwise functions | every input value of a one-input elementwise function, swept exhaustively (2^32 f32 or 2^16 bf16 values) | every value | none |
| Error distribution | `errdist`: P(output bits differ), quantiles of the error in ULPs, under an input distribution | a distribution | none |
| Test-input coverage | input-dependent branches the captured inputs never took (e.g. a division's slow path); `--concolic` builds inputs that take them | captured inputs | none |

A memory-safety proof for *every* input exists (`--strict`, proven in Lean),
but only for a scalar subset of raw PTX, not for Triton kernels. Nothing
generalizes across shapes: loop cutoffs that would cover every K are designed
but not implemented.

## 3. Running it

`verification/ptxv_verify.py` (prototype) does it per op:

1. builds inputs from the op's test contract, at a model's dims and a token
   count (16 here);
2. captures native and the backend on the same tensors: the forward, and with
   `--backward` the gradients;
3. runs `ptxv check` on each kernel the backend launches;
4. runs `ptxv compare` of the backend against native, one output at a time.

Notes from getting it to work:
- Outputs must be captured as write-only (they start as zeros). Otherwise an
  output's stale caching-allocator bytes become an "input": the two captures
  differ, and an Inf left over from an earlier run turns a NaN/Inf finding into
  a note.
- The backward is captured on `torch.autograd.grad` with the graph kept.
  ptxv's own warm-up restores inputs with `copy_`, which bumps the version of
  tensors autograd saved, so the script warms up itself.
- ptxv's Python session runs each job under `systemd-run` with a memory cap
  unless `mem_cap=None`. The script passes `None`.
- Building ptxv needs a Rust toolchain and the CUDA 13 toolkit. Behind an
  intercepting proxy, cargo needs `CARGO_HTTP_CAINFO` and `CARGO_HTTP_PROXY`.

## 4. Planted bugs

Seven small Triton kernels (`verification/ptxv_planted_bugs.py`), each one bug
away from a correct copy kernel (`x * 2`, 1000 floats, 8 programs of 128):

| Bug | GPU behavior | Our tests | ptxv |
|---|---|---|---|
| (correct kernel) | | pass | `clean`, certified, 1.6 s |
| load without its mask | runs; reads 24 floats past `x`; output correct | pass | `fault`: "global address ... is outside every allocation" at the `LDG` |
| store without its mask | runs; writes 24 floats past `out` | pass (the damage is elsewhere) | `fault` at the `STG` |
| two programs write the same block | 1000 distinct outputs in 1000 runs | the determinism test fails | `race`: write-write race on `out`, with the two instructions |
| float `atomic_add` into one sum | **1 distinct output in 1000 runs** | **the determinism test passes** | `nondeterministic` |
| reads `out` (from `torch.empty`) before writing it | output correct unless stale bytes are Inf/NaN | pass | `violation`: the store "leaves undefined data in out" |
| `exp(100 x)` | Inf in about 19% of the outputs | not checked | `--nonfinite`: every Inf birth at `MUFU.EX2`, with its operand |
| program 0 spins until the last program sets a flag | finishes: all 8 programs are resident | pass | not caught (below) |

The last one would hang if the last program couldn't be resident while program
0 spins. ptxv's default check assumes every CTA is resident. `--residency auto`
answered "no cross-CTA waits (no poll loop on global memory)", because the
spin reads the flag with an atomic, not a load. `--residency 1` gave no verdict
in 15 minutes. This is a gap to report; our kernels have no cross-CTA waits.

## 5. Every merged Triton kernel

The 26 ops with a `triton` backend on main (885924a), each at its first model's
dims and 16 tokens, forward and backward: 51 passes, 86 kernel launch shapes
(71 Triton kernels, plus 15 ATen or CUTLASS kernels some backends call).

| | strict (PTX contract) | GB300 hardware profile |
|---|---|---|
| Triton kernels `clean` | 50 | 59 |
| `contract` (SASS scoreboard hazards) | 17 | 8 |
| `violation` (SASS scoreboard hazards) | 1 | 3 |
| `contract` + `violation` | 3 | 1 |
| ATen / CUTLASS kernels `clean` | 11 | 14 |
| ATen `fault` | 1 | 1 |
| passes not checked (lift gap) | 10 | |

- **Every schedule is covered.** Every checked verdict is complete: 70 of the
  71 Triton kernels by the certificate, one by exhaustive search.
- **The model matches the GPU** (`sim_equals_gpu`) for all but two:
  - one is a scoreboard finding, where ptxv treats the register as undefined;
  - the other is the ATen fault below.
- **No out-of-bounds access, race, deadlock or uninitialized read in our
  kernels.**
- **Every finding in a Triton kernel is a SASS register hazard, or follows
  from one.** Most are a
  register overwritten while an `STS` without a read scoreboard may still be
  reading it, e.g.
  `R8 overwritten at SHFL.BFLY while STS.64 [R11+UR4], R8 may not have read it yet`.
  A few read an `LDS` or `I2F.U16` result with no scoreboard wait.
  - The hardware profile (assumptions measured on GB300) clears 9 of the 21.
  - All 21 kernels give native's exact bits on GB300 across our tests.
  - The hazards are in ptxas's instruction scheduling, not in the Triton
    source, so a kernel author can't act on them.
  - ptxv's scoreboard rules came from a mutation sweep on GB300, and its
    assumption log records earlier false positives of this kind.
  - Triage them with the ptxv authors before trusting either way.
- **What the hazards look like.** There are 86 scoreboard findings in the 21
  kernels, in three shapes:
  1. **A store's source register is overwritten (64).** An `STS`, `STSM` or
     `STG` has no read scoreboard, and a later instruction overwrites its data
     register before ptxv can show the store has read it. The overwriter is
     another memory-pipe instruction (`SHFL`, `LDS`, `LDG`) in 27 of them, and
     an ALU instruction (`PRMT`, `IMAD`, `FFMA`, `SEL`, `CS2R`, ...) in 33.
  2. **An `LDS` result is used too early (16).** A later memory-pipe
     instruction (`SHFL`, `STG`) reads or overwrites it with no wait, and the
     `LDS` has no write scoreboard.
  3. **An `I2F.U16` or `MUFU.RSQ` result is read with no wait (6).** ptxv
     counts these as variable-latency.

  Memory-pipe instructions issue and read their operands in order, and ptxas
  leaves out scoreboards that ordering implies. ptxv's rules order an
  untracked read against later reads, but, as far as we can tell, not a later
  memory-pipe instruction against an earlier one's result or source. That
  would explain the first two shapes when the overwriter or consumer is in the
  memory pipe. The ALU cases and the third shape depend on each instruction's
  latency class on sm_103.

  A register ptxv considers not yet written is undefined, and that spreads:
  - `muse_spark_input_scaled_rmsnorm`'s forward reads an undefined predicate
    `P1` at a branch, and its stores "leave undefined data";
  - `ple_conv`'s `_grad_normed_kernel` is the one kernel whose simulated
    output differs from the GPU's.
- **ATen fault:** in PyTorch's own `reduce_kernel` (called by
  `cross_entropy_and_logsumexp`'s forward), "shfl reads lane 16, which is not
  executing it". It's undefined in the PTX model, and most likely a result
  CUB-style code discards. It's not ours.
- **Lift gap:** `FADD2 R, R.F32x2.HI_LO.NP, ...` isn't modeled, and ptxv refuses
  rather than guessing. The 10 passes it blocks (8 ops) include the backwards
  of `sigmoid_gated_rmsnorm`, `silu_gated_rmsnorm` and
  `input_dtype_sigmoid_gated_rmsnorm`, and both passes of
  `muse_spark_attention_qk` and `sparse_indexer_scores`.
- **Input coverage:** on random inputs most kernels leave input-dependent
  branches untaken: a division's slow path (`FCHK`), `exp` range guards
  (`|x| >= 2^100`), NaN handling. Our special-value tests cover some of these
  on purpose; ptxv lists exactly which ones the captured inputs missed.

### The inductor_triton backends

Every `inductor_triton` backend on main (25d0346) went through the same check:
25 ops, forward and backward, each op's first model at 16 tokens. `mse_loss`
ran at 512 tokens, since at 16 its Flux case has one image, which the kernel
rejects by design.

- **48 passes, 69 kernel launch shapes. 39 passes are clean, certified, and
  the simulator matches the GPU.**
- **No race, deadlock, fault, uninitialized read or nondeterminism in any of
  them.**
- **7 kernels in 5 passes have SASS scoreboard hazards** of the same kind as
  above. The GB300 profile clears 4, which leaves `gdn_split_in_proj`'s
  backward (`cat_slice_view_0`) and two of `ple_hash_ids`' kernels flagged.
- **The forwards of `mla_qk`, `partial_rope` and
  `qwen3_8_flash_next_partial_rope` can't be checked one kernel at a time.**
  A `cat` kernel there rewrites bytes another kernel of the region writes, so
  alone it has no output of its own (`CaseError: no output`). The verifier now
  checks the region's launches together when that happens:
  - both partial ropes: clean, certified, and the simulator matches the GPU;
  - `mla_qk`: certified with the simulator matching the GPU, but one
    scoreboard WAR, which the GB300 profile clears.
- **`mla_kv`'s backward doesn't lift**: the same `FADD2 ... .NP` gap.

So after these, the inductor_triton backends have no finding besides
scoreboard hazards. Four kernels are still flagged under the GB300 profile:
`mla_qk`'s forward, `gdn_split_in_proj`'s backward, and two of
`ple_hash_ids`'.

## 6. Equivalence with native

`ptxv compare` of each backend output against native: each op's forward, at its first model's dims and 16 tokens (the gradients
too for `shared_expert_gate`). The same inputs feed both sides, and the GPU
outputs are bitwise equal in every pair:

| op | outputs | result | first blocker ptxv names |
|---|---|---|---|
| shared_expert_gate | 1 (+2 gradients) | not proven | `sigmoid` branches on its input; bf16 output of two inputs |
| gdn_gate | 2 | not proven | `softplus` branches on its input (14 guards in native, 8 in ours); bf16 outputs |
| offset_rmsnorm | 1 | not proven | input-dependent branches |
| microbatch_load_balance_local_stats | 2 | not proven | input-dependent addresses (counts indexed by expert id) |
| mse_loss | 1 (f32) | not proven | "the exact forms differ, and no witness input shows the functions differ" |
| muse_spark_residual, gated_residual_add_residuals, grouped_offset_rmsnorm | | no result in 5–10 min per output | |
| cross_entropy_loss, muse_spark_attention_output | | not compared | the prototype couldn't line up the output buffers |

No pair is proven, and none is refuted.

Why they stay unproven:
- **bf16 outputs.** The numerics normal forms express f32 outputs. A bf16
  output is covered only when it is one input element's function (exhaustive
  sweep) or a fixed set of forms. Most of our outputs are bf16 functions of
  several inputs, e.g. `sigmoid(gate) * x`.
- **Data-dependent control flow.** `exp`, `sigmoid` and IEEE division branch
  on their input (range guards, the division's slow path). A proof for every
  input needs every branch to be input-independent ("the taint check refuses a
  proof for every input").
- **Different exact forms.** For `mse_loss`: "the exact forms differ, and no
  witness input shows the functions differ".

Where a proof isn't possible, `compare` still reports the GPU comparison on
the captured inputs (e.g. "32768/32768 outputs bitwise equal"), which is what
our bitwise test already checks.

## 7. Proposed properties

**Adopt now: execution properties, one row per backend kernel at a model
shape.** All five come from one `ptxv check` of the captured launch, covering
every schedule (certified or complete).

| Property | Meaning | ptxv |
|---|---|---|
| `memory_safe` | no out-of-bounds global or shared access | no `fault` |
| `race_free` | no data race | no `race` |
| `terminates` | no deadlock or livelock | no `deadlock`, verdict complete |
| `initialized` | no output depends on uninitialized memory | no S-INIT `violation` |
| `schedule_deterministic` | every schedule computes each output the same way | not `nondeterministic` |

Plus `sim_equals_gpu` as the model's sanity check: a verdict on a kernel the
simulator doesn't reproduce isn't trusted.

These complement our numerics properties rather than replace them:
- `schedule_deterministic` is stronger than our two-run determinism test (the
  atomics kernel above passes 1000 runs);
- `memory_safe` and `initialized` cover bugs no numerics test sees.

They hold for the captured shape only, so check each model's dims at a few
token counts (one block, several blocks, a partial last block).

Start as a report on the dashboard, next to deterministic / bitwise / batch
invariant. Make them a landing gate after:
1. the scoreboard findings are triaged with the ptxv authors (real hazards or
   model gaps);
2. the `FADD2 .NP` lift gap is closed, so every kernel can be checked.

**Opt-in, per op:**
- `no_nonfinite_birth`: no Inf or NaN from finite inputs (`--nonfinite`). Worth
  it for kernels with `exp` or division on the forward path.
- `proven_bitwise` (L0 for every input of the shape). It upgrades `is_bitwise`
  from sampled inputs to a proof, where ptxv can do it: f32 outputs,
  input-independent control flow, elementwise ops. Re-run as ptxv's bf16
  support grows.
- Input coverage: report the untaken branches of our test inputs, and use
  `--concolic` to generate inputs for them.

**Not available:** memory safety for every input or every shape, and any
property at a shape we didn't capture.

## 8. To raise with the ptxv authors

- The scoreboard findings in section 5, with the kernels' SASS and the GB300
  results.
- `FADD2 ... .NP` operands (Triton 3.9).
- `--residency auto` missing a spin-wait on an atomic.
- `compare` for bf16 outputs of several inputs. Most of our kernels are this.

## Reproduce

```sh
# ptxv: needs cargo and the CUDA 13 toolkit
git clone https://github.com/meta-pytorch/ptxv && cd ptxv && source env.sh
cargo build --release
export PYTHONPATH=$PWD/python:$PYTHONPATH PTXV_BIN=$PWD/target/release/ptxv
cd torchtitan_kernels
python verification/ptxv_planted_bugs.py
python verification/ptxv_verify.py shared_expert_gate --backward --tokens 16
python verification/ptxv_verify.py OP ... --backend triton --backward --no-compare
```

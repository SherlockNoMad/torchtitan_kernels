# Verification with ptxv

[ptxv](https://github.com/meta-pytorch/ptxv) model-checks the SASS of one
captured kernel launch over every schedule the hardware may pick, and tries to
prove two kernels equivalent. What it checks, what it found on our kernels, and
why we adopted the properties below are in
[devlog/ptxv_verification.md](../devlog/ptxv_verification.md).

## Declared safety

Each kernel backend of an op declares a `Safety`
(`torchtitan_kernels/interfaces/safety.py`), next to its `Numerics`:
`memory_safe`, `race_free`, `terminates`, `initialized`,
`schedule_deterministic`. The op's record, `records/OP.json`, backs it: the
ptxv checks it was derived from, and a fingerprint of the kernel sources they
ran on.

`tests/test_safety.py` runs with the other tests. It needs no GPU and no ptxv:
it checks that each declaration is what its record supports, and that the
record was made on the backend's current sources. **When you change a kernel**
(its package under `torchtitan_kernels/kernels/<backend>/<op>/`, or a
`@triton.jit` module it imports), it fails until you re-record on a GPU with
ptxv:

```sh
python verification/ptxv_verify.py OP --backend BACKEND --record
python verification/ptxv_verify.py --stale    # every missing or stale record
```

If the claims changed, the test prints the `Safety(...)` the new record
supports, and why each false claim is false. Update the declaration and
commit both files. A claim that drops is a finding to fix, or to explain in
the PR.

What `--record` checks, for each distinct `MODEL_DIMS` case, forward and
backward:
1. **The launch ladder.** `launch_ladder.py` records the backend's launches
   (kernel, grid, block) with the profiler, at 1 to 262145 tokens.
2. **The plan** (`records.plan`):
   - every launch at 1 and 129 tokens;
   - at 2049 tokens, the launches whose grid stayed fixed, since they loop
     over more rows;
   - every other kernel variant (name and block) at the first count it runs
     at, if ptxv can simulate it (`records.THREAD_CAP` threads). Larger ones
     are listed as `uncovered`, and an uncovered kernel of ours makes every
     claim false.
3. **The claims** (`records.safety`). A kernel's verdict is ptxv's GB300
   hardware profile's whenever the strict one isn't clean. Each of our
   kernels must be checked on every schedule, with ptxv's simulation
   reproducing the GPU's output. A check that runs past `--check-timeout`
   (30 min) counts as unchecked. A PyTorch or cuBLAS kernel the backend calls
   is checked too, and a finding in it counts.

Outputs are captured as write-only, and ptxv's simulation starts them as
zeros. An output's buffer can be larger than what the kernels write (the rest
of its allocator block, or rows an op leaves unset), so the script zeroes the
caching allocator's free blocks after warm-up, and those bytes match on the
GPU too.

A kernel checked alone can fail for want of the other launches: it has no
output of its own (it rewrites bytes a later kernel finishes), or the other
launches write the rest of its output (each slice of a `cat`), so its
simulation can't match the GPU's final bytes. The script then also checks the
backend's launches together, as one case (`<N launches together>`). That
check then replaces the kernels' own errors and simulation mismatches; their
findings still count.

ptxv snapshots whole CUDA allocations, up to 1G each. A small tensor carved
out of a larger cached segment, left over from a bigger case, isn't
snapshotted, and a kernel's write to it goes unseen ("no output"). So the
script returns the allocator's cached segments to CUDA before each case and
each capture.

SASS scoreboard hazards (`contract`) are recorded but aren't a claim yet; they
await triage with the ptxv authors (devlog, section 8).

## Scripts

- `ptxv_verify.py OP [OP ...]`: without `--record`, for each backend of each
  op, captures native and the backend on the same inputs (from the op's test
  contract), runs `ptxv check` on every kernel the backend launches and
  `ptxv compare` against native, per output. `--backward` adds the gradients,
  `--no-compare` only checks, `--all-models` / `--tokens N ...` choose the
  shapes, and `--json` writes every result.
- `ptxv_planted_bugs.py`: small Triton kernels with planted bugs
  (out-of-bounds load and store, a race, float atomics, a read before write,
  an overflow, a cross-program spin-wait), and what ptxv reports on each.

Requirements: a ptxv build (`cargo build --release` in its checkout; it needs
the CUDA 13 toolkit), with its `python/` directory on `PYTHONPATH` and
`PTXV_BIN` set to `target/release/ptxv`. Capturing needs a GPU; the checks run
on the CPU, one core each (`--workers` at a time). Every verdict holds for the
captured shapes and inputs only.

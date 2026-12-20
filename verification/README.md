# Verification with ptxv (prototype)

[ptxv](https://github.com/meta-pytorch/ptxv) model-checks the SASS of one
captured kernel launch over every schedule the hardware may pick, and tries to
prove two kernels equivalent. What it checks, what it found on our kernels, and
the properties we propose to adopt are in
[devlog/ptxv_verification.md](../devlog/ptxv_verification.md).

- `ptxv_verify.py OP [OP ...]`: for each backend of each op, captures native
  and the backend on the same inputs (from the op's test contract), runs
  `ptxv check` on every kernel the backend launches and `ptxv compare` against
  native, per output. `--backward` adds the gradients, `--no-compare` only
  checks, `--all-models` / `--tokens N ...` choose the shapes, and `--json`
  writes every result.
- `ptxv_planted_bugs.py`: small Triton kernels with planted bugs
  (out-of-bounds load and store, a race, float atomics, a read before write,
  an overflow, a cross-program spin-wait), and what ptxv reports on each.

Requirements: a ptxv build (`cargo build --release` in its checkout; it needs
the CUDA 13 toolkit), with its `python/` directory on `PYTHONPATH` and
`PTXV_BIN` set to `target/release/ptxv`. Capturing needs a GPU; the checks run
on the CPU. Every verdict holds for the captured shape and inputs only.

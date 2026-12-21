# End-to-end benchmark: native eager vs kernel overrides

For the production distributed configs of every model variant (tier 1: the
variant's reference config, one per variant; tier 2: the others), `run.py` trains a few
steps of one rank of the config's full world on one GPU, under torchtitan's fake
process group, and compares:

- **native**: torchtitan's eager code, no `local_compile` region, no kernel;
- **all**: every torchtitan `@kernel_override` point this repo has a bitwise
  kernel for ([`e2e_kernels.py`](e2e_kernels.py)), each on a backend bound
  explicitly: `triton`, else `inductor_triton`, whichever the interface declares
  bitwise with native (many interfaces default to `native`). An op with no such
  backend counts as "no kernel";
- **only:<name>**: one override at a time, for each one the model calls, which
  attributes the gain to the kernels.

It records per step the wall time (device synchronized), peak allocated and
reserved memory, and the loss and grad norm as exact floats. A deterministic
run of native and of all (4 steps each) checks that loss and grad norm are
bitwise identical, and so is each parameter's gradient (this rank's shard,
hashed as the optimizer receives it): loss and grad norm alone can miss a
difference in small gradients. Accelerator (CUDA) graphs are on wherever the recipe allows
them; a case whose run fails with graphs reruns without and says so.

A bound kernel can still run native's code: an interface's kernel backend runs
`native_<op>` for inputs its kernels don't take (`covers`), and a few triton
backends run native's backward ops for a non-contiguous tangent. The result is
the same bits, so the bitwise check can't tell; the step then times native.
Each run counts, per step and per override, the calls that did, and records
each distinct input signature (shapes, strides, dtypes, scalars), which names
the layout or specialization the kernel lacks
([`e2e_fallbacks.py`](e2e_fallbacks.py)); the page shows them in red on the
override's row. `E2E_STRICT_KERNELS=1` makes a run fail on the first one
instead, with its signature. `tests/test_no_native_fallback.py` checks the
same statically: every bound backend takes every `MODEL_DIMS` entry's inputs.

Under the fake process group collectives do nothing, so a step is the rank's
compute and host time: the gains here are upper bounds for a real run, where
communication also takes time.

## Cases

[`e2e_cases.py`](e2e_cases.py) lists them, with their layouts.
[`e2e_recipes/`](e2e_recipes) holds each case's recipe: torchtitan's verified
recipe with the changes one GPU needs (test tokenizer and dataset, one
microbatch per step, Dist-MoE scratch sized for the fake EP peers). With
pipeline parallelism a case runs the last stage, which computes the loss, or
the stage its `pp_rank` names; a stage other than the last records the -1
sentinel for its loss, so its bitwise check compares the grad norm alone.

## Requirements

- torchtitan: [SherlockNoMad/torchtitan](https://github.com/SherlockNoMad/torchtitan)
  branch `kernel-override-all` (the kernel-override mechanism and every fork
  PR that declares a point).
- PyTorch nightly and Triton as in this repo's manifests, plus `torchao`,
  `torchvision`, `transformers`, `tokenizers` (< 1.0, as torchtitan pins),
  [`dist_moe`](https://github.com/meta-pytorch/dist_moe), `attn_gym` and
  `spmd_types`.

## Running

```bash
export E2E_TORCHTITAN=/path/to/torchtitan          # kernel-override-all checkout
export E2E_PYTHON=/path/to/python                  # default: the current one
export E2E_PYTHONPATH=/path/to/overlay             # optional extra packages
# optional: a command that picks a free GPU and sets CUDA_VISIBLE_DEVICES
export E2E_GPU_RUN=/path/to/gpu_run.sh
python benchmarks/e2e/run.py OUT --cases llama3_8b,flux_flux_dev --gpus 0,1,2,3
python benchmarks/e2e/collect.py e2e.json OUT [OUT2 ...]
python benchmarks/dashboard/render.py RUN.json --e2e e2e.json -o dashboard.html
```

`run.py` resumes: a run whose `OUT/<case>/<run>/e2e.json` finished without an
error is not repeated. Several machines can each run a subset of `--cases` into
their own `OUT`; `collect.py` merges the directories. A repeat pass
(`run.py OUT2 --timing-only`: native, all and the one-override runs, no
deterministic runs) gives each timing run another sample; `collect.py` takes
the fastest repeat of each, and the bitwise pairs from one directory.

Host-bound cases (accelerator graphs off) time how fast the main thread runs,
so each run pins its threads to its GPU's NUMA node, and a machine-wide lock
keeps timed steps from overlapping another run's startup and warm-up
(`e2e_host.py`; `E2E_PIN=0`, `E2E_GATE=0` turn them off). Startups may overlap
each other, and timed steps each other, so a host's lanes stay busy. Don't mix
this version with an older one on the same host: older versions used an
exclusive lock under other file names.

A step that shares its GPU with another job's process (nvidia-smi, at the step's
start and end) is left out of the step time while three timed steps remain;
otherwise the timing is marked `shared_gpu`, and `run.py` sets the run aside
(`<run>.shared<k>`) and runs it again, up to `E2E_SHARED_RETRIES` (2) times.

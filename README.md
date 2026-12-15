# torchtitan_kernels

Opt-in kernels for [torchtitan](https://github.com/pytorch/torchtitan). torchtitan
marks a function that a kernel may replace with `@kernel_override("name")`; a
user maps the name to an op from this repo, and inside training the function
runs the op instead, forward and backward. Nothing here runs unless asked for.

| Op | Replaces (`@kernel_override` name) | Backends (default first) |
|---|---|---|
| [`attn_output_gate`](torchtitan_kernels/interfaces/attn_output_gate.py) | `qwen3_5_attn_output_gate` (`Qwen35Attention._apply_output_gate`) | `inductor_triton`, `native` |

The other ops have no `@kernel_override` point in torchtitan yet. Every op, with
its torchtitan region and numerics, is listed in
[`interfaces/README.md`](torchtitan_kernels/interfaces/README.md#ops).

## Use

Requires torchtitan with `kernel_override` ([pytorch/torchtitan#6772](https://github.com/pytorch/torchtitan/pull/6772), branch `kernel-override`).

```bash
pip install git+https://github.com/SherlockNoMad/torchtitan_kernels

python -m torchtitan.train --module torchtitan_recipes.tests.models.qwen3_5 --config qwen35_debugmodel \
    --override qwen3_5_attn_output_gate:torchtitan_kernels.interfaces.attn_output_gate.attn_output_gate
```

`--override name:module.attribute` is the same flag as torchtitan's config
overrides; kernel overrides are the entries with a `name:`. In a Python recipe,
set the same mapping on the config:

```python
config.override.kernels["qwen3_5_attn_output_gate"] = "torchtitan_kernels.interfaces.attn_output_gate.attn_output_gate"
```

The trainer runs training inside `override_kernels(config.override.kernels)`.
Scripts and tests can use the context manager directly, e.g. to A/B a kernel:

```python
from torchtitan.distributed.kernel_override import override_kernels

with override_kernels({"qwen3_5_attn_output_gate": "torchtitan_kernels.interfaces.attn_output_gate.attn_output_gate"}):
    loss = model(tokens).sum()
loss.backward()  # the kernel's backward runs here too: autograd recorded it in forward
```

## Contract

An op is a callable that takes the overridden function's arguments (including
`self` for methods) and returns its outputs. Every op here:

- **Has a native reference.** `native_<op>` in its interface module is eager
  PyTorch with the same ops as the torchtitan function, so the same bits; its
  tests check that against torchtitan.
- **Declares each backend's numerics.** `get_numerics(backend)` returns a
  `Numerics` record (`torchtitan_kernels/interfaces/numerics.py`):
  - **`is_deterministic`** -- the same inputs give the same bits, run to run and
    rank to rank;
  - **`is_bitwise`** -- outputs and gradients are bitwise identical to the
    native backend;
  - **`is_batch_invariant`** -- a token's results don't depend on the rest of the
    batch.

  The op's tests check each declared property, and the op raises if torchtitan
  runs in a mode (deterministic, batch invariant) the chosen backend doesn't
  support.
- **Runs non-native backends as custom ops.** `torch.library` custom ops with
  fake (meta) implementations, so they work under `torch.compile`, graph
  tracing, fake process groups, and CUDA graphs. The backend handles autograd,
  so forward and backward are both replaced.
- **States its target.** A generated backend's `manifest.json` records the
  hardware and compiler versions its numerics were verified on. Running
  elsewhere raises.
- **Fails loudly.** An unknown backend, or inputs the backend does not support
  (shape, dtype, layout), raise `ValueError`. It never falls back to another
  backend.

## Layout

Grouped like a custom-op library: one interface module per op, one
subpackage per backend.

```
torchtitan_kernels/
  interfaces/
    numerics.py               Numerics: what each backend declares
    attn_output_gate.py       one op: Backend, native_attn_output_gate,
                              get_numerics, attn_output_gate(..., backend=)
    README.md                 the ops and their backends
  kernels/
    inductor_triton/          backend: Inductor's Triton kernels, frozen
      runtime.py              runs generated modules (custom ops, autograd)
      generate.py             generates a kernel's generated/ from its recipe.py
      attn_output_gate/       recipe.py, manifest.json, generated/, README.md
    <backend>/                later: triton (hand-written), inductor_helion,
                              ROCm or TPU kernels
tests/contract.py             the checks every op's tests run (OpContract)
tests/test_<op>.py            every backend of the op against native
benchmarks/bench.py           every backend of an op at its models' dims
```

A backend is how kernels are made and for which hardware, so new hardware is
a new backend, not a new tree. A backend owns its runtime and tools and
registers its custom ops in its own namespace
(`torchtitan_kernels_<backend>`), so adding one doesn't touch the others; the
op's interface adds it to its `Backend` enum and numerics table.

## How the `inductor_triton` backend makes kernels

The reference is the op's native backend. `generate` compiles it with `torch.compile` and Inductor, as a kernel
generator: for each specialization in a kernel's `recipe.py`, it compiles the
reference with every input dim dynamic, captures Inductor's forward and
backward wrapper code and Triton kernels, writes them as one standalone module
in `generated/`, and tunes each kernel's launch configs (below). The recipe sets the Inductor config and any
extra decompositions; `attn_output_gate` uses `strict_pointwise`, which
makes Inductor round and compute as eager does, and a `sigmoid_backward` that
rounds as ATen's does. The tool then checks the frozen module bitwise against
the compiled reference on the same inputs, checks the backend's `is_bitwise`
claim against native at several token counts, and records the
target, the Inductor config, the decompositions, and file hashes in
`manifest.json`.

This is how a function moves off torchtitan's `local_compile`: drop its
`@local_compile` region for a `@kernel_override` point, add the op here with
a native reference that matches it, and generate the compiled kernel ahead of
time. torchtitan's default then runs its eager function; users who want the
fused kernel opt in.

At run time no Dynamo, AOTAutograd, or Inductor runs: the op's forward
and backward are two custom ops that launch the frozen Triton kernels with
configs fixed at generation time; nothing tunes at load or run time. That makes the kernel deterministic, identical on every rank,
and stable across PyTorch upgrades; only a Triton or GPU change can change its
numerics, which is why `manifest.json` pins both.

### Shapes

`generate` compiles every input dim symbolic (a recipe can pin some with
`STATIC_DIMS`), so a specialization covers every value of them, as a
hand-written kernel that takes sizes as runtime arguments does; in practice
an op needs one specialization per dtype and input layout, plus one compiled
at 2^31 elements, where Inductor indexes with int64, for inputs that big
(the others guard `s47*s50*s77 <= 2147483647`). The generated module recomputes
symbolic sizes and strides from its inputs and passes them to the kernels at
launch. Each specialization records the size and stride pattern its inputs
must match, with symbols and expressions such as `s50 * s77`; at a call, the
runtime picks the specialization whose pattern fits (fewest symbols first)
and raises `ValueError` if none does. Symbolic sizes must be at least 2, as
Inductor assumes, and must satisfy the guards the compile recorded, which the
runtime checks at each call: int32 indexing (`s47*s50*s77 <= 2147483647`),
divisibility of a size Inductor splits, and the like. A kernel whose index
math would divide by a symbolic size can ask Inductor for 2D tiling
(`triton.prefer_nd_tiling`) to avoid it.

### Launch configs

Inductor picks a kernel's launch config by trying two or three at one size
hint, and one config then serves every size: for `attn_output_gate` with a
contiguous gate, its forward config ran up to 1.95x slower than the best one.
So `generate` tunes instead, offline, on the target GPU: it runs the module at
every shape in the recipe's `TUNE_CASES` (each model's dims at 4k to 1M
tokens, as far as tuning fits in GPU memory), and for each kernel launch times
a grid of tile sizes and `num_warps` (the trimmed mean of CUDA-graph replays
with L2 flushed), keeping only configs whose output is bitwise identical to
Inductor's config's. Each kernel gets a table of `(max_numel, config)` pairs.
Configs within 3% of the fastest at a size count as tied; the sampled sizes
are split into as few ranges as possible such that one config ties at every
size of a range, each range gets its first tied config in a fixed order
(Inductor's first), and ranges switch halfway between sampled sizes. At a
launch, the runtime picks the config by the kernel's problem size (`xnumel`,
times `ynumel` for a 2D grid). Pointwise kernels are tuned; a kernel with
other block-size constexprs, such as a reduction's `R0_BLOCK`, keeps
Inductor's config, since those set its summation order.

Timing noise decides between near-equal configs, so tuning twice can give
different tables. Regenerating therefore keeps the table of every tuned kernel
whose code is unchanged, and tunes only new or changed kernels; changing
`TUNE_CASES` retunes every kernel, and so does `--retune` (after changing how
`generate` tunes).

### Model specializations

The generic specializations take every dim at run time. A model's dims other
than its token counts never change, so a recipe can also list
`MODEL_SPECIALIZATIONS`: candidates compiled with one model's dims fixed and
only the `TOKEN_DIMS` dynamic, which lets Inductor fold those sizes into the
index math. Tuning times every `TUNE_CASES` shape on each specialization that
runs it, and `generate` keeps a model specialization only if its models'
shapes, forward plus backward with tuned configs, run at least 3% faster on it
than on the generic ones. `manifest.json` records each decision with the
measured ratio and a hash of the kernels it compared; regenerating repeats a
decision without timing while that hash is unchanged, for the same reason it
keeps tables. At a call the runtime prefers the specialization with the fewest
symbolic sizes, so a kept model specialization runs for its model and the
generic one for every other shape. Every specialization is checked bitwise
against native, so which one runs never changes the result.

```bash
# On the target GPU, with torchtitan importable:
python -m torchtitan_kernels.kernels.inductor_triton.generate torchtitan_kernels.kernels.inductor_triton.attn_output_gate
pytest tests
```

Generated files are kept exactly as written: each one is checked against its
sha256 in `manifest.json` when the kernel loads.

## Limitations

- Host overhead: a frozen kernel's forward costs ~90 us of host time per call
  against ~36 us for `torch.compile` (Triton's Python launch path and the
  custom-op wrapper). It matters without CUDA graphs and for small kernels.
- Each rank still builds the frozen Triton source with Triton on its first
  launch. Shipping the compiled binaries would remove that step.
- The `inductor_triton` backend supports references whose Inductor output is Triton
  kernels only (no extern calls such as matmuls), with 1D or 2D grids, and whose
  outputs and gradients do not alias their inputs.
- Inductor's caches key on the graph, not on custom decompositions, so
  `generate` compiles into an empty cache directory.

## License

BSD 3-Clause, see [LICENSE](LICENSE). The code derives from torchtitan, which
uses the same license.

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

Requires torchtitan with `kernel_override` ([pytorch/torchtitan#6772](https://github.com/pytorch/torchtitan/pull/6772), branch `kernel-override`),
and PyTorch nightly: kernels are generated, and checked bitwise against the
eager native references, with the nightly each kernel's `manifest.json`
records.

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
  support. A backend with several kernels (an `inductor_triton` backend's
  specializations) declares what every kernel guarantees. A specialization
  can declare more (`SPECIALIZATION_NUMERICS` in its `recipe.py`), and the
  tests check each kernel's own claims.
- **Runs non-native backends as custom ops.** `torch.library` custom ops with
  fake (meta) implementations, so they work under `torch.compile`, graph
  tracing, fake process groups, and CUDA graphs. The backend handles autograd,
  so forward and backward are both replaced.
- **States its target.** A generated backend's `manifest.json` records the
  hardware and compiler versions its numerics were verified on. Running
  elsewhere raises. A hand-written kernel's README names its target instead
  (bitwise with a native that is itself a fused kernel can depend on the GPU
  and library versions); nothing checks it at run time.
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
    custom_ops.py             how every backend registers its custom ops
    inductor_triton/          backend: Inductor's Triton kernels, frozen
      runtime.py              runs generated modules (custom ops, autograd)
      generate.py             generates a kernel's generated/ from its recipe.py
      attn_output_gate/       recipe.py, manifest.json, generated/, README.md
    triton/                   backend: hand-written Triton kernels
      runtime.py              TritonOp: an op's kernels as custom ops, autograd
      <op>/                   the kernels, __init__.py (its TritonOp), README.md
    <backend>/                later: inductor_helion, ROCm or TPU kernels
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
in `generated/` (with a copy of each `torch._inductor` Triton helper the
kernels call, such as `div_floor_integer`, so the module doesn't import
`torch._inductor`), and tunes each kernel's launch configs (below). The recipe sets the Inductor config and any
extra decompositions; `attn_output_gate` uses `strict_pointwise`, which
makes Inductor round and compute as eager does. For every recipe, `generate`
also multiplies and divides a bf16 or fp16 tensor by a Python scalar in fp32,
as eager does (`strict_pointwise` alone rounds the scalar to bf16 first),
computes the fp32 `tanh`, `sigmoid` and `silu` backward with eager's formulas,
fma included (`strict_pointwise` alone orders and rounds them differently),
and decomposes an
integer `cummax` into max scans, which Inductor splits across programs (it
can't split cummax's scan of values and indices, so it would call ATen's
serial cummax kernel at large sizes). The tool then checks the frozen module bitwise against
the compiled reference on the same inputs, checks the backend's `is_bitwise`
claim against native at several token counts, and records the
target, the Inductor config, the decompositions, and file hashes in
`manifest.json`.

A norm's backward reduces over each row (the input gradient) and over the rows
(the weight gradient). With the row size static, Inductor can fuse both into
one mix-order reduction kernel, which writes one column partial sum per
`RSPLIT_SIZE` rows into a workspace; the wrapper adds the partials with an
eager `.sum(dim=0)`, which the generated wrapper keeps. That sum is
deterministic for a given row count; the number of partials grows with it, so
the weight gradient's order of addition depends on the row count, as any sum
over rows does. Inductor fuses only above size
thresholds that it records as guards on the row count (at least 4096 rows), so
a recipe that wants the fusion sets `triton.mix_order_reduction_non_strict_mode`,
which fuses at any size without a guard.

This is how a function moves off torchtitan's `local_compile`: drop its
`@local_compile` region for a `@kernel_override` point, add the op here with
a native reference that matches it, and generate the compiled kernel ahead of
time. torchtitan's default then runs its eager function; users who want the
fused kernel opt in.

At run time no Dynamo, AOTAutograd, or Inductor runs: the op's forward
and backward are two custom ops that launch the frozen Triton kernels with
configs fixed at generation time; nothing tunes at load or run time. That makes the kernel deterministic, identical on every rank,
and stable across PyTorch upgrades; only a Triton or GPU change can change its
numerics, which is why `manifest.json` pins both. A reduction kernel is also
compiled with exactly the argument specializations Inductor used
(`do_not_specialize` for the sizes and strides it left unspecialized): Triton
would otherwise specialize a size on its value (a multiple of 16) at launch,
which can change the order in which the reduction adds, and so its bits, with
the token count. Pointwise kernels keep Triton's specializations, which change
only their speed. An int64-indexed kernel's int arguments that Inductor
compiled as int64 are annotated `tl.int64`: Triton would type one int32 below
2^31, and its `10240*ks0` would wrap. An int32-indexed kernel's stay int32
(Inductor types its `ks*` int64 too): its specialization's guards keep every
numel below 2^31, and int64 index math is slower.

### Shapes

`generate` compiles every input dim symbolic (a recipe can pin some with
`STATIC_DIMS`, or for one specialization with `SPECIALIZATION_STATIC_DIMS`), so
a specialization covers every value of them, as a
hand-written kernel that takes sizes as runtime arguments does; in practice
an op needs one specialization per dtype and input layout. Recipes compile
with `avoid_32bit_indexing_guards`, so Inductor indexes with int64 wherever it
can't prove a size fits in int32 and the specialization runs every size
([AGENTS.md](AGENTS.md), index width). Without it, Inductor indexes with int32
and guards the sizes (`s47*s50*s77 <= 2147483647`), and an op needed a second
specialization compiled at 2^31 elements for inputs that big; recipes not yet
migrated still have those `*_int64_indexing` copies. The generated module recomputes
symbolic sizes and strides from its inputs and passes them to the kernels at
launch. Each specialization records the size and stride pattern its inputs
must match, with symbols and expressions such as `s50 * s77`; at a call, the
runtime picks the specialization whose pattern fits (fewest symbols first)
and raises `ValueError` if none does. Symbolic sizes must be at least 2, as
Inductor assumes, and must satisfy the guards the compile recorded, which the
runtime checks at each call: int32 indexing (`s47*s50*s77 <= 2147483647`),
divisibility of a size Inductor splits, and the like. A kernel whose index
math would divide by a symbolic size can ask Inductor for 2D tiling
(`triton.prefer_nd_tiling`) to avoid it. A reduction over a dim every model
fixes runs faster compiled with that dim static (Inductor can keep a row in
registers), so a recipe can pin it in one specialization and keep a dynamic one
for inputs where it differs. Inductor also splits a reduction with few outputs
over many tokens (a weight gradient) into as many partial sums as suit the
compile's token count, and the frozen kernel keeps that count at every size:
a per-head parameter gradient gets 32 compiled at 4k tokens, where
`torch.compile` picks 2048 at 256k. A recipe can add a copy compiled at a large
token count that runs only inputs at least that large there
(`SPECIALIZATION_MIN_SIZES`), listed before the specialization it takes them
from (of the fitting specializations with the fewest symbols, the first listed
runs). Its sums over tokens add in another order, so they change at the
boundary. Inductor compiles such a specialization knowing the minimum, which
can matter on its own: it computes a softmax's max and sum of exponentials in
one pass over the row only if it can prove the row at least
`unroll_reductions_threshold` (8) long, so a symbolic vocab dim with that
minimum reads the logits once, where an unbounded one reads them twice.
Likewise a recipe can declare a symbolic size or stride a multiple of 16
(`SPECIALIZATION_MULTIPLE_OF`, e.g. every model's vocab but one): Triton then
knows a row starts aligned and its mask is constant over 16 elements, and
loads 16 bytes at a time instead of one element (logsumexp over a bf16 vocab
row: 1.9x faster). Each fact is a guard of its specialization; inputs that
break it run another one.

### Scalar arguments

A reference's non-tensor arguments (an `eps`, `alpha` and `limit`, a list of
split sizes) compile as constants, as Inductor compiles Python scalars, so the
kernels hold their values. A recipe case passes them as the op's tests do:
positional ones among what `make_primals` returns, keyword ones as the case's
`scalars` (`scalars={"alpha": 1.702, "limit": 7.0}`). Each generated module
records them (`SCALARS`). The interface calls the region with the arguments it
passes native, and a specialization runs only a call with exactly its scalars
(same type, equal value); any other value raises `ValueError`. A recipe
therefore has one specialization per set of values its models use. An
optional tensor argument passed as None is such a constant too: a call with
a tensor there needs a specialization compiled with one.

### Launch configs

Inductor picks a kernel's launch config by trying two or three at one size
hint: for `attn_output_gate` with a contiguous gate, its forward config ran up
to 1.95x slower than the best one. So `generate` tunes instead, offline, on the
target GPU. It runs the module at every shape in the recipe's `TUNE_CASES`
(each model's dims at the token counts it runs), and each specialization at its
own compile case unless `TUNE_CASES` lists it (no model case reaches an
int64-indexed specialization below 2^31 elements, and Inductor's config for
one ran up to 15x slower than the tuned one), and for each kernel launch,
just before it runs, times a grid of tile sizes and `num_warps` on copies of
its arguments (the trimmed mean of CUDA-graph replays with L2 flushed),
keeping only configs whose output is bitwise identical to Inductor's config's. The kernel gets the config whose worst
slowdown against the fastest at any tuned shape is smallest; for
`attn_output_gate`'s kernels, 0-3.6% from 4k to 256k tokens, so per-size
configs wouldn't pay for themselves. Looped reductions are tuned the same way,
but their tile sizes and `num_warps` can change the order in which Triton adds,
so the bitwise check does more work there: it keeps only the configs that add
in Inductor's order at every tuned shape. Persistent reductions (each row held
whole, so `R0_BLOCK` is fixed in the code) are tuned over `XBLOCK` and
`num_warps` with the same check; a mix-order one keeps its `RSPLIT_SIZE`
(which sizes the wrapper's workspace), and the check covers its workspace of
partial sums too. Scans keep Inductor's config.

Timing noise decides between near-equal configs, so tuning twice can pick
different ones. Regenerating therefore keeps the config of every tuned kernel
whose code is unchanged, and tunes only new or changed kernels. Inductor picks
a reduction's config by timing too, and a different pick can add in a
different order; a kept config is checked to write what this run's Inductor
config writes at every tuned shape, and the kernel is retuned if not (or if
the kept config's `RSPLIT_SIZE` isn't this compile's), so a regeneration can
change configs even when the code is unchanged. Changing
`TUNE_CASES`, the GPU or the Triton version retunes every kernel, and so does
`--retune` (after changing how `generate` tunes); changing a compile case that
`TUNE_CASES` doesn't list retunes that specialization's kernels.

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
  kernels only (no extern calls such as matmuls), with 1D or 2D grids, split
  scans or mix-order reductions, and whose outputs do not alias their inputs, and whose gradients do
  not alias the backward's inputs, except a gradient that is a tangent itself
  (`x`'s in `x + f(y)`), which is passed on as eager autograd does. Gradients
  that are views of one buffer (`cat`'s backward) are rebuilt from it at run
  time, aliasing as eager's do, and so are outputs that are views of an input
  (`split`'s), which the autograd function returns, as AOTAutograd does: the
  backward takes their tangents.
- Inductor runs every op on a complex tensor as an ATen call, so `generate`
  rewrites complex `mul` (rounded as eager's, with the same FMAs), `conj`,
  `index`, `view` and `slice` as float ops on `view_as_real` views; a complex
  input is passed to the kernels as its `view_as_real`. Other complex ops, and
  complex outputs or gradients, are unsupported.
- Inductor's caches key on the graph, not on custom decompositions, so
  `generate` compiles into an empty cache directory.

## License

BSD 3-Clause, see [LICENSE](LICENSE). The code derives from torchtitan, which
uses the same license.

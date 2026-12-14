# torchtitan_kernels

Opt-in kernels for [torchtitan](https://github.com/pytorch/torchtitan). torchtitan
marks a function that a kernel may replace with `@kernel_override("name")`; a
user maps the name to a kernel from this repo, and inside training the function
runs the kernel instead, forward and backward. Nothing here runs unless asked
for.

| Kernel | Replaces (`@kernel_override` name) | Hardware | Backend | Deterministic | Bitwise with eager | Batch invariant |
|---|---|---|---|---|---|---|
| [`gpu.inductor.swiglu`](torchtitan_kernels/gpu/inductor/swiglu/README.md) | `fused_binary_activation` (`SwiGLU` only) | GPU | Inductor (frozen Triton) | yes | yes | yes |

## Use

Requires torchtitan with `kernel_override` ([pytorch/torchtitan#6772](https://github.com/pytorch/torchtitan/pull/6772), branch `kernel-override`).

```bash
pip install git+https://github.com/SherlockNoMad/torchtitan_kernels

python -m torchtitan.train --module torchtitan_recipes.tests.models.llama3 --config llama3_debugmodel \
    --override fused_binary_activation:torchtitan_kernels.gpu.inductor.swiglu.swiglu
```

`--override name:module.attribute` is the same flag as torchtitan's config
overrides; kernel overrides are the entries with a `name:`. In a Python recipe,
set the same mapping on the config:

```python
config.override.kernels["fused_binary_activation"] = "torchtitan_kernels.gpu.inductor.swiglu.swiglu"
```

The trainer runs training inside `override_kernels(config.override.kernels)`.
Scripts and tests can use the context manager directly, e.g. to A/B a kernel:

```python
from torchtitan.distributed.kernel_override import override_kernels

with override_kernels({"fused_binary_activation": "torchtitan_kernels.gpu.inductor.swiglu.swiglu"}):
    loss = model(tokens).sum()
loss.backward()  # the kernel's backward runs here too: autograd recorded it in forward
```

## Contract

A kernel is a callable that takes the overridden function's arguments
(including `self` for methods) and returns its outputs. Every kernel here:

- **Is a custom op.** Its computation runs through `torch.library` custom ops
  with fake (meta) implementations, so it works under `torch.compile`, graph
  tracing, fake process groups, and CUDA graphs. Autograd is handled by the
  kernel, so forward and backward are both replaced.
- **Declares its numerics.** Every kernel declares all three properties in a
  `Numerics` record (`torchtitan_kernels/numerics.py`):
  - **`is_deterministic`** -- the same inputs give the same bits, run to run and
    rank to rank;
  - **`is_bitwise`** -- outputs and gradients are bitwise identical to
    the eager reference, the overridden torchtitan function run without
    `torch.compile`;
  - **`is_batch_invariant`** -- a token's results don't depend on the rest of the
    batch.

  Its tests check each declared property, and the kernel raises if torchtitan
  runs in a mode (deterministic, batch invariant) it does not support.
- **States its target.** `manifest.json` records the hardware and compiler
  versions its numerics were verified on. Running elsewhere raises.
- **Fails loudly.** Inputs it does not support (shape, dtype, layout, or a
  module it does not implement) raise `ValueError`. It never falls back to
  another implementation silently.

## Layout

Kernels are grouped by hardware, then by backend (how the kernel is made), then
by kernel:

```
torchtitan_kernels/
  numerics.py                 Numerics: the properties every kernel declares
  gpu/
    inductor/                 backend: kernels frozen from Inductor output
      runtime.py              runs generated modules (custom ops, autograd)
      dump_local_compile.py   generates a kernel's generated/ from a region
      swiglu/                 one kernel: __init__.py (the kernel), README.md,
                              dump.py, manifest.json, generated/
    <backend>/                e.g. hand-written Triton or CuTe DSL kernels
  <hardware>/                 e.g. tpu/
tests/<hardware>/<backend>/
```

Several backends can implement the same `@kernel_override` name; the user picks
one by its import path (`torchtitan_kernels.gpu.<backend>.swiglu.swiglu`). A
backend owns its runtime and tools and registers its custom ops in its own
namespace (`torchtitan_kernels_<hardware>_<backend>`), so adding one doesn't
touch the others. Kernels on other hardware follow the same layout and contract.

## How the Inductor backend makes kernels

torchtitan already compiles small regions of the model with Inductor
(`local_compile`). `dump_local_compile` uses that as a kernel generator: for
each specialization in a kernel's `dump.py`, it compiles the region through
torchtitan's own `local_compile` path, captures Inductor's forward and backward
wrapper code and Triton kernels together with the launch config Inductor picked
for each kernel, and writes them as one standalone module in `generated/`. The
kernel's `dump.py` can set Inductor config for the compile; `swiglu` uses
`strict_pointwise`, which makes Inductor round and compute as eager does. The
tool then checks the frozen region bitwise against the compiled one on the same
inputs, checks the kernel's `is_bitwise` claim against the eager reference, and
records the target, the Inductor config, and file hashes in `manifest.json`.

At run time no Dynamo, AOTAutograd, or Inductor runs: the region's forward and
backward are two custom ops that launch the frozen Triton kernels with fixed
configs. That makes the kernel deterministic, identical on every rank, and
stable across PyTorch upgrades; only a Triton or GPU change can change its
numerics, which is why `manifest.json` pins both.

```bash
# On the target GPU, with torchtitan importable:
python -m torchtitan_kernels.gpu.inductor.dump_local_compile torchtitan_kernels.gpu.inductor.swiglu
pytest tests/gpu
```

Generated files are kept exactly as written: each one is checked against its
sha256 in `manifest.json` when the kernel loads.

## Limitations

- Inductor-backend specializations are static: a kernel covers the exact input shapes, strides,
  and dtypes it was dumped at, and raises for others.
- Each rank still builds the frozen Triton source with Triton on its first
  launch. Shipping the compiled binaries would remove that step.
- The Inductor backend supports regions whose Inductor output is Triton kernels only
  (no extern calls such as matmuls), with 1D or 2D grids, and whose outputs and
  gradients do not alias their inputs.

## License

BSD 3-Clause, see [LICENSE](LICENSE). The code derives from torchtitan, which
uses the same license.

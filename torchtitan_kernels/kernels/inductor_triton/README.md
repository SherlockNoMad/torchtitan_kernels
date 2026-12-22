# The `inductor_triton` backend

Inductor's Triton kernels for an op's native reference, generated ahead of
time and frozen. At run time no Dynamo, AOTAutograd or Inductor runs: the op's
forward and backward are two custom ops that launch the frozen kernels with
launch configs fixed at generation time.

Each kernel package (`<op>/`) holds:

- `recipe.py`: what to generate (specializations, Inductor config, tune and
  verify cases);
- `generated/`: one standalone module per specialization;
- `manifest.json`: the target, the config and the files' hashes;
- `README.md`: the kernel's specializations and numbers.

```bash
# On the target GPU, with torchtitan importable:
python -m torchtitan_kernels.kernels.inductor_triton.generate torchtitan_kernels.kernels.inductor_triton.attn_output_gate
pytest tests
```

## Generating a kernel

`generate` uses `torch.compile` and Inductor as a kernel generator. For each
specialization in the recipe it:

1. compiles the reference (the op's native backend) with every input dim
   dynamic;
2. captures Inductor's forward and backward wrapper code and Triton kernels,
   and writes them as one standalone module in `generated/`. The module
   carries a copy of each `torch._inductor` Triton helper its kernels call
   (such as `div_floor_integer`), so it doesn't import `torch._inductor`;
3. tunes each kernel's launch config ([below](#launch-configs));
4. checks the frozen module bitwise against the compiled reference on the
   same inputs, and the backend's `is_bitwise` claim against native at
   several token counts;
5. records the target, the Inductor config, the decompositions and the file
   hashes in `manifest.json`.

A forward that also writes tensors for the backward (`complex_rope`'s
conjugated cache rows, say) does needless work on a call that needs no
gradient (grad disabled, or no input requiring grad), where `torch.compile`
runs its inference graph. For such a specialization, `generate` also compiles
the reference with grad disabled and writes that forward, which writes only
the outputs, as `generated/<spec>_no_grad.py`: tuned and verified as the
others, and checked bitwise against the specialization's outputs. Calls that
need no gradient run it. It is kept only if it is faster than the forward
(geometric mean over the specialization's tuned shapes): an intermediate the forward
writes once can be cheaper than recomputing it for every output element
(`qwen3_8_flash_next_rope`'s gathered cos and sin, read by each of up to 24
attention heads, below 32k tokens).

The recipe sets the Inductor config and any extra decompositions. A
specialization can replace some of those options for itself
(`SPECIALIZATION_INDUCTOR_CONFIG`, e.g. no 2D tiling where its 1D kernels
are faster), and can declare more numerics than the backend
(`SPECIALIZATION_NUMERICS`); the tests check each kernel's own claims.
`attn_output_gate` uses `strict_pointwise`, which makes Inductor round and
compute as eager does. For every recipe, `generate` also:

- multiplies and divides a bf16 or fp16 tensor by a Python scalar in fp32, as
  eager does (`strict_pointwise` alone rounds the scalar to bf16 first);
- computes the fp32 `tanh`, `sigmoid` and `silu` backward with eager's
  formulas, fma included (`strict_pointwise` alone orders and rounds them
  differently);
- decomposes an integer `cummax` into max scans, which Inductor splits across
  programs (it can't split cummax's scan of values and indices, so it would
  call ATen's serial cummax kernel at large sizes).

Inductor's caches key on the graph, not on custom decompositions, so
`generate` compiles into an empty cache directory.

Generated files are kept exactly as written: each one is checked against its
sha256 in `manifest.json` when the kernel loads.

## Run time

The frozen kernels are deterministic, identical on every rank, and stable
across PyTorch upgrades. Only a Triton or GPU change can change their
numerics, which is why `manifest.json` pins both; running on another target
raises. Nothing tunes at load or run time.

A reduction kernel is compiled with exactly the argument specializations
Inductor used (`do_not_specialize` for the sizes and strides it left
unspecialized). Otherwise Triton would specialize a size on its value (a
multiple of 16) at launch, which can change the order in which the reduction
adds, and so its bits, with the token count. Pointwise kernels keep Triton's
specializations, which change only their speed.

An int64-indexed kernel's int arguments are annotated `tl.int64`, as Inductor
compiled them: Triton would type one int32 below 2^31, and its `10240*ks0`
would wrap. An int32-indexed kernel's stay int32 (Inductor types its `ks*`
int64 too): its specialization's guards keep every numel below 2^31.

### Norm backwards

A norm's backward reduces over each row (the input gradient) and over the rows
(the weight gradient). With the row size static, Inductor can fuse both into
one mix-order reduction kernel. It writes one column partial sum per
`RSPLIT_SIZE` rows into a workspace, and the wrapper adds the partials with an
eager `.sum(dim=0)`, which the generated wrapper keeps. That sum is
deterministic for a given row count. The number of partials grows with the
row count, so the weight gradient's order of addition depends on it, as any
sum over rows does.

Inductor fuses only above size thresholds that it records as guards on the
row count (at least 4096 rows). A recipe that wants the fusion sets
`triton.mix_order_reduction_non_strict_mode`, which fuses at any size without
a guard.

## Shapes

`generate` compiles every input dim symbolic, so a specialization covers every
value of them, as a hand-written kernel that takes sizes as runtime arguments
does. A recipe can pin dims with `STATIC_DIMS`, or for one specialization
with `SPECIALIZATION_STATIC_DIMS`. In practice an op needs one specialization
per dtype and input layout.

The generated module recomputes symbolic sizes and strides from its inputs
and passes them to the kernels at launch. Each specialization records the
size and stride pattern its inputs must match, with symbols and expressions
such as `s50 * s77`. At a call, the runtime picks the specialization whose
pattern fits (fewest symbols first, then the first listed) and raises
`ValueError` if none does.

Symbolic sizes must be at least 2, as Inductor assumes, and must satisfy the
guards the compile recorded, which the runtime checks at each call (for
example, divisibility of a size Inductor splits).

**Index width.** Recipes compile with `avoid_32bit_indexing_guards`, so
Inductor indexes with int64 wherever it can't prove a size fits in int32, and
the specialization runs every size ([AGENTS.md](../../../AGENTS.md)). Without
it, Inductor indexes with int32 and guards the sizes
(`s47*s50*s77 <= 2147483647`), and an op needs a second specialization
compiled at 2^31 elements for inputs that big; recipes not yet migrated still
have those `*_int64_indexing` copies. A kernel whose index math would divide
by a symbolic size can ask Inductor for 2D tiling (`triton.prefer_nd_tiling`)
to avoid the division.

**Static reduction dims.** A reduction over a dim every model fixes runs
faster compiled with that dim static (Inductor can keep a row in registers).
A recipe can pin it in one specialization and keep a dynamic one for inputs
where it differs.

**Split reductions and minimum sizes.** Inductor splits a reduction with few
outputs over many tokens (a weight gradient) into as many partial sums as
suit the compile's token count, and the frozen kernel keeps that count at
every size: a per-head parameter gradient gets 32 compiled at 4k tokens,
where `torch.compile` picks 2048 at 256k. A recipe can add a copy compiled at
a large token count that runs only inputs at least that large
(`SPECIALIZATION_MIN_SIZES`), listed before the specialization it takes them
from. Its sums over tokens add in another order, so they change at the
boundary.

Inductor compiles such a specialization knowing the minimum, which can matter
on its own. It computes a softmax's max and sum of exponentials in one pass
over the row only if it can prove the row at least
`unroll_reductions_threshold` (8) long. So a symbolic vocab dim with that
minimum reads the logits once, where an unbounded one reads them twice.

**Alignment.** A recipe can declare a symbolic size or stride a multiple of
16 (`SPECIALIZATION_MULTIPLE_OF`, e.g. every model's vocab but one). Triton
then knows a row starts aligned and its mask is constant over 16 elements,
and loads 16 bytes at a time instead of one element (logsumexp over a bf16
vocab row: 1.9x faster).

Each of these facts is a guard of its specialization; inputs that break it
run another one.

## Scalar arguments

A reference's non-tensor arguments (an `eps`, `alpha` and `limit`, a list of
split sizes) compile as constants, as Inductor compiles Python scalars, so
the kernels hold their values. A recipe case passes them as the op's tests
do: positional ones among what `make_primals` returns, keyword ones as the
case's `scalars` (`scalars={"alpha": 1.702, "limit": 7.0}`). Each generated
module records them (`SCALARS`).

The interface calls the region with the arguments it passes native, and a
specialization runs only a call with exactly its scalars (same type, equal
value); any other value raises `ValueError`. A recipe therefore has one
specialization per set of values its models use. An optional tensor argument
passed as None is such a constant too: a call with a tensor there needs a
specialization compiled with one.

## Launch configs

Inductor picks a kernel's launch config by trying two or three at one size
hint: for `attn_output_gate` with a contiguous gate, its forward config ran up
to 1.95x slower than the best one. So `generate` tunes instead, offline, on
the target GPU:

- It runs the module at every shape in the recipe's `TUNE_CASES` (each
  model's dims at the token counts it runs). A specialization no tune case
  reaches is tuned at its own compile case: a `*_int64_indexing` copy, which
  only inputs past 2^31 elements reach, got a config from Inductor up to 15x
  slower than the tuned one.
- For each kernel launch, just before it runs, it times a grid of tile sizes
  and `num_warps` on copies of its arguments, keeping only configs whose
  output is bitwise identical to Inductor's config's. A config's time is the
  trimmed mean of CUDA-graph replays, each launching it once on every copy
  in turn (enough copies to span 512 MiB, more than L2, but at most 100),
  so every launch reads its inputs from DRAM and a replay is long enough to
  time. Timing one launch per replay couldn't tell a short kernel's configs
  apart: CUDA event times move in steps of about 2 us, and the replay added
  about 5 us.
- The kernel gets the config whose worst slowdown against the fastest at any
  tuned shape is smallest. For `attn_output_gate`'s kernels that's 0-3.6%
  from 4k to 256k tokens, so per-size configs wouldn't pay for themselves.

Looped reductions are tuned the same way, but their tile sizes and
`num_warps` can change the order in which Triton adds, so the bitwise check
keeps only the configs that add in Inductor's order at every tuned shape.
Persistent reductions (each row held whole, so `R0_BLOCK` is fixed in the
code) are tuned over `XBLOCK` and `num_warps` with the same check. A
mix-order one keeps its `RSPLIT_SIZE` (which sizes the wrapper's workspace),
and the check covers its workspace of partial sums too. Scans keep Inductor's
config.

**Regenerating.** Timing noise decides between near-equal configs, so tuning
twice can pick different ones. Regenerating therefore keeps the config of
every tuned kernel whose code is unchanged, and tunes only new or changed
kernels. Inductor picks a reduction's config by timing too, and a different
pick can add in a different order. So a kept config is checked to write what
this run's Inductor config writes at every tuned shape, and the kernel is
retuned if not (or if the kept config's `RSPLIT_SIZE` isn't this compile's);
a regeneration can change configs even when the code is unchanged.

These retune every kernel: changing `TUNE_CASES`, the GPU or the Triton
version, and `--retune` (after changing how `generate` tunes). Changing a
compile case that `TUNE_CASES` doesn't list retunes that specialization's
kernels.

## What it supports

- References whose Inductor output is Triton kernels only (no extern calls
  such as matmuls), with 1D or 2D grids, split scans or mix-order reductions.
- Outputs that don't alias their inputs, and gradients that don't alias the
  backward's inputs, except a gradient that is a tangent itself (`x`'s in
  `x + f(y)`), which is passed on as eager autograd does, or a slice of one
  (an input's gradient in `cat`'s backward, a slice of the output's), which
  the runtime narrows from the tangent, aliasing it as eager's does.
- Gradients that are views of one buffer (`cat`'s backward) are rebuilt from
  it at run time, aliasing as eager's do. So are outputs that are views of an
  input (`split`'s), which the autograd function returns, as AOTAutograd does:
  the backward takes their tangents.
- Inductor runs every op on a complex tensor as an ATen call, so `generate`
  rewrites complex `mul` (rounded as eager's, with the same FMAs), `conj`,
  `index`, `view` and `slice` as float ops on `view_as_real` views. A complex
  input is passed to the kernels as its `view_as_real`. Other complex ops,
  and complex outputs or gradients, are unsupported.

## Moving a function off `local_compile`

Drop its `@local_compile` region in torchtitan for a `@kernel_override`
point, add the op here with a native reference that matches it, and generate
the compiled kernel ahead of time. torchtitan's default then runs its eager
function; users who want the fused kernel opt in.

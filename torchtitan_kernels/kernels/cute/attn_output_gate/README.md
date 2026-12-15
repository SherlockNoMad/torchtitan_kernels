# kernels/cute/attn_output_gate

The `cute` backend of
[`interfaces.attn_output_gate`](../../../interfaces/README.md#attn_output_gate):
hand-written CuTe DSL kernels (nvidia-cutlass-dsl 4.8), one forward and one
backward, bitwise identical to native.

`kernel.py` (sha256 `feb38a663b6156f7c8ef61756e283a1d1fea3635c3b9fe2c73116a475588931f`)
was written by the autokernel workflow's kernel-generation step (a writer
agent, against the native reference and an exactness harness) and passed by a
separately spawned verifier agent; it is kept byte-identical to the verified
file. `__init__.py` registers it as `torchtitan_kernels_cute::attn_output_gate_forward`
and `..._backward` custom ops with fake implementations and autograd.

## Design

- Rows `r = t * H + h` of `V` elements; each thread moves 16-byte vectors (8
  bf16). `T`, `H`, `V` and the gate head stride `S` are runtime arguments: one
  compile per entry point and device (about 0.2 s, on the first call), no
  recompile for new shapes. Launched through TVM-FFI on torch's current stream:
  about 13 us (forward) and 18 us (backward) of host time per call.
- Every eager rounding point is reproduced: bf16 x bf16 products as
  `mul.rn.bf16x2` (the exact product fits in fp32, so fp32 multiply then
  round-to-bf16 rounds once too), `1 - s` as `fma.rn.bf16x2`, and the sigmoid as
  ATen's `1 / (1 + expf(-g))` in fp32 with IEEE division.
- Fast sigmoid (sm_103 only): `rcp.approx(1 + ex2.approx(...))` equals
  `torch.sigmoid` for every bf16 `g >= -87` and NaN; a thread uses it only when
  all its gate values are `>= -64`, otherwise ATen's exact formula. Other
  architectures always use the exact formula.

## Inputs

bf16; `out_THV` `[T, H, V]` contiguous; `gate_THV` with strides `(H * S, S, 1)`,
`S >= V` (the chunked half of a `[T, H, 2V]` projection, or contiguous);
incoming gradient `[T, H * V]` (made contiguous if it isn't); `V % 8 == 0` and
16-byte-aligned rows. Any `T, H >= 1`. Anything else raises `ValueError`.

## Verification

On GB300 (sm_103), nvidia-cutlass-dsl 4.8.0, by the verifier (the writer's own
tests were not trusted):

- The exactness harness (every output byte-compared with native, output memory
  poisoned, rerun, metadata, alias and input-mutation checks): 70 cases x 8
  seeds, and 70 x 4 with NaN, +-inf, -0, subnormals and extremes, all exact.
- Exhaustive: the bf16 product and the `sigmoid_backward` chain on all 2^32
  operand pairs, through the real `forward`/`backward` too; the sigmoid on all
  2^16 inputs; the fast-path guard with every bf16 value at every lane of a
  thread's vector. Four broken guards and twelve other planted bugs (FMA
  contraction, skipped roundings, `rcp.approx.ftz`, tail off-by-ones) caught.
- 615 more shapes (head strides, storage offsets, partial tiles, up to 2^31
  elements); 37 out-of-contract inputs raise `ValueError`.
- compute-sanitizer memcheck, racecheck and initcheck: 0 errors (planted
  out-of-bounds bugs flagged).
- CUDA graphs (several calls per graph, neighbours writing inputs and reading
  outputs, the very first call inside capture), tensors on a non-current
  device, determinism and batch invariance.

`tests/test_attn_output_gate.py` re-checks bitwise equality, determinism, batch
invariance, opcheck, `torch.compile`, CUDA graphs and unsupported inputs.

## Performance

GB300, bf16, gate the chunked half of `[T, H, 2V]`; GPU time per call (CUDA
graph, median of two verifier runs) and host time per eager call:

| T x H x V | | `cute` | `inductor_triton` |
|---|---|---|---|
| 16384 x 16 x 256 | fwd | 62.0-62.5 us, host 14 us | 64.4-65.7 us, host 75 us |
| | bwd | 99.8-100.4 us, host 19-21 us | 100.4-100.9 us, host 83-86 us |
| 2048 x 4 x 64 | fwd / bwd | 10-11 us (launch floor), host 14 / 19 us | 10-11 us, host 67-79 us |

Both are DRAM-bound at the large shape (back to back, `cute` moves 7.06-7.10
TB/s forward and 6.99-7.05 TB/s backward).

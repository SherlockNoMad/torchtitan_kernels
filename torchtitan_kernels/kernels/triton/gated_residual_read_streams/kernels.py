# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``gated_residual_read_streams`` that match its native
reference bit for bit.

Native (eager) runs three bf16 ops, each computing in fp32 and rounding its
result to bf16:

- ``sig = sigmoid(l)``: ATen's ``div.rn(1, 1 + expf(-l))`` with libdevice's
  (non-FTZ) ``expf``;
- ``p_s = sig_s * x_s``, the fp32 product of the two bf16 values of stream s;
- the mean over the 4 streams: ATen's reduction adds each ``p_s`` to its own
  fp32 accumulator, which starts at +0, combines the accumulators in order and
  multiplies by its factor 0.25: ``(((v_0 + v_1) + v_2) + v_3) * 0.25`` with
  ``v_s = 0 + p_s``. ``0 +`` only turns a -0 into +0, so this is the in-order
  sum with +0 added to ``p_0``: the mean of four -0 products is +0.

Its backward (eager autograd), for the output's gradient ``t``: the mean's
``g = bf16(t * 0.25)`` (the expanded gradient divided by 4, which ATen
computes as a product with the reciprocal), the product's ``grad_x =
bf16(g * sig)`` and ``grad_sig = bf16(g * x)``, and ATen's sigmoid backward
``a * (1 - b) * b``: ``grad_l = bf16((grad_sig * (1 - sig)) * sig)`` in fp32.
That order matters where ``grad_l`` is subnormal (fewer fp32 bits, so the
bf16 rounding sees the intermediate's).

These kernels recompute every intermediate with the same roundings, in the
same order, with no fma contraction (``enable_fp_fusion=False``) and no flush
to zero.

- Forward: each program takes BLOCK consecutive columns of one token's output
  row, loads the 8 matching BLOCK-wide slices of the read logits and the
  streams (16 or 8 bytes per thread per load) and writes one bf16 slice. Its
  sigmoid is ``exact_div.sigmoid_rn``: libdevice's ``expf`` and ``div.rn``'s
  fast path on packed pairs, bit for bit ATen's fp32 sigmoid at a fraction of
  the cost of ``div.rn``'s branches, which made the forward (4 sigmoids per
  output element) bound by instruction issue rather than memory.
- Backward: each program takes BLOCK consecutive elements of one stream of
  one token (a slice of the flattened ``[T, 4 * D]``), loads them and the
  output gradient's slice, and writes both gradients' slices. With one
  sigmoid per 8.5 bytes moved (the forward: 4.5) it is bound by memory, so it
  computes the sigmoid as Inductor writes it, ``rcp.rn(1 + expf(-l))`` (bit
  for bit ``div.rn``).

D is a compile-time constant, so a program's token and column are a division
by a constant; the token's offset is int64 (``T * 4 * D`` can pass 2^31), the
columns within it int32.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl
from triton import knobs
from triton.language.extra import libdevice
from triton.runtime import driver

from torchtitan_kernels.kernels.triton.exact_div import sigmoid_rn

NUM_STREAMS = 4
_S = tl.constexpr(NUM_STREAMS)
# Launch shapes, tuned on GB300 at D = 2048 and 2560; they don't change the
# bits. The forward takes 4 columns per thread (8-byte loads) up to 2^22
# output elements, where more programs finish sooner, and 8 (16-byte loads)
# above; the backward 16 elements per thread, one warp per program (Inductor's
# launch config for it).
_SMALL_FORWARD = 2**22
_FORWARD_SMALL_BLOCK, _FORWARD_SMALL_WARPS = 256, 2
_FORWARD_BLOCK, _FORWARD_WARPS = 512, 2
_BACKWARD_BLOCK, _BACKWARD_WARPS = 512, 1
# D must be a multiple of every block, so a block never crosses a row.
DIM_MULTIPLE = 512
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@triton.jit
def _bf16(x):
    # Round to bf16 and back: an eager bf16 op's result.
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _gated(logits, x):
    # p = bf16(bf16(sigmoid(l)) * x)
    return _bf16(_bf16(sigmoid_rn(logits.to(tl.float32))) * x.to(tl.float32))


@triton.jit
def _forward_kernel(L, X, OUT, D: tl.constexpr, BLOCK: tl.constexpr):
    CHUNKS: tl.constexpr = D // BLOCK
    pid = tl.program_id(0)
    row = (pid // CHUNKS).to(tl.int64)
    cols = (pid % CHUNKS) * BLOCK + tl.arange(0, BLOCK)
    lp = L + row * (_S * D) + cols
    xp = X + row * (_S * D) + cols
    l0 = tl.load(lp)
    x0 = tl.load(xp)
    l1 = tl.load(lp + D)
    x1 = tl.load(xp + D)
    l2 = tl.load(lp + 2 * D)
    x2 = tl.load(xp + 2 * D)
    l3 = tl.load(lp + 3 * D)
    x3 = tl.load(xp + 3 * D)
    # ATen's mean: +0 + p_0 (a -0 becomes +0), the other streams in order,
    # times 0.25
    acc = _gated(l0, x0) + 0.0
    acc = acc + _gated(l1, x1)
    acc = acc + _gated(l2, x2)
    acc = acc + _gated(l3, x3)
    tl.store(OUT + row * D + cols, (acc * 0.25).to(tl.bfloat16))


@triton.jit
def _backward_kernel(G, L, X, GL, GX, D: tl.constexpr, BLOCK: tl.constexpr):
    CHUNKS: tl.constexpr = D // BLOCK
    pid = tl.program_id(0)
    # BLOCK consecutive elements of [T, 4 D], within one stream of one token
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = (pid // (_S * CHUNKS)).to(tl.int64)
    cols = (pid % CHUNKS) * BLOCK + tl.arange(0, BLOCK)
    # The output gradient is loaded twice, as Inductor's kernel does: kept in
    # L2 for the other streams' programs (evict_last), then again (an L1 hit)
    # for the streams' gradient. Bound by memory, this order measured up to
    # 0.5% faster on GB300 than one load (or than exact_div.sigmoid_rn).
    t = tl.load(G + row * D + cols, eviction_policy="evict_last").to(tl.float32)
    logits = tl.load(L + offs).to(tl.float32)
    t_x = tl.load(G + row * D + offs % D).to(tl.float32)
    x = tl.load(X + offs).to(tl.float32)
    sig = _bf16(libdevice.rcp_rn(1.0 + libdevice.exp(-logits)))
    grad_x = _bf16(t * 0.25) * sig
    grad_sig = _bf16(_bf16(t_x * 0.25) * x)
    # ATen's sigmoid backward, a * (1 - b) * b: (a * (1 - b)) * b
    grad_l = (grad_sig * (1.0 - sig)) * sig
    tl.store(GX + offs, grad_x.to(tl.bfloat16))
    tl.store(GL + offs, grad_l.to(tl.bfloat16))


def covers(
    read_logits_TC: torch.Tensor, x_norm_TC: torch.Tensor, num_streams: int
) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 CUDA
    ``[T, 4 * D]`` read logits and streams of one shape, with T >= 1, D a
    multiple of ``DIM_MULTIPLE`` and ``num_streams`` 4."""
    return (
        isinstance(num_streams, (int, torch.SymInt))
        and num_streams == NUM_STREAMS
        and read_logits_TC.dim() == 2
        and x_norm_TC.shape == read_logits_TC.shape
        and read_logits_TC.shape[0] >= 1
        and read_logits_TC.shape[1] % (NUM_STREAMS * DIM_MULTIPLE) == 0
        and read_logits_TC.shape[1] > 0
        and read_logits_TC.dtype == torch.bfloat16
        and x_norm_TC.dtype == torch.bfloat16
        and read_logits_TC.is_cuda
        and x_norm_TC.device == read_logits_TC.device
        and read_logits_TC.is_contiguous()
        and x_norm_TC.is_contiguous()
    )


# Kernels compiled for 16-byte aligned tensors, by kernel, device, D, block
# and warps: everything else Triton specializes them on is fixed (bf16
# tensors, no integer arguments).
_COMPILED: dict[tuple, triton.compiler.CompiledKernel] = {}


def _launch(
    kernel: triton.runtime.JITFunction,
    num_programs: int,
    tensors: tuple[torch.Tensor, ...],
    dim: int,
    block: int,
    warps: int,
) -> None:
    """Launch ``kernel`` on ``tensors`` with ``num_programs`` programs on the
    current stream.

    A ``JITFunction`` launch specializes its arguments on every call, about
    10 us more host time than the kernel takes on the GPU at RL decode sizes
    (as ``mask_padded_routes``): aligned tensors launch the kernel compiled
    for them directly, as ``JITFunction.run`` does after its lookup.
    """
    device = tensors[0].device.index
    aligned = all(t.data_ptr() % 16 == 0 for t in tensors)
    key = (kernel, device, dim, block, warps)
    compiled = _COMPILED.get(key) if aligned else None
    # With a launch hook (a profiler's), JITFunction.run's path, which builds
    # the launch metadata the hook reads.
    hooked = (
        knobs.runtime.launch_enter_hook.calls or knobs.runtime.launch_exit_hook.calls
    )
    if compiled is None or hooked:
        launched = kernel[(num_programs,)](
            *tensors, D=dim, BLOCK=block, num_warps=warps, **_OPTIONS
        )
        if aligned:
            _COMPILED[key] = launched
        return
    # TODO: CompiledKernel's launcher signature and HookChain.calls are
    # private to Triton; a public low-overhead launch API in Triton would
    # replace them.
    compiled.run(
        num_programs,
        1,
        1,
        driver.active.get_current_stream(device),
        compiled.function,
        compiled.packed_metadata,
        None,  # no launch metadata or hooks
        None,
        None,
        *tensors,
        dim,
        block,
    )


def forward(read_logits_TC: torch.Tensor, x_norm_TC: torch.Tensor) -> torch.Tensor:
    """native's output, a contiguous bf16 ``[T, D]``."""
    num_tokens, channels = read_logits_TC.shape
    dim = channels // NUM_STREAMS
    out_TD = read_logits_TC.new_empty(num_tokens, dim)
    if num_tokens * dim <= _SMALL_FORWARD:
        block, warps = _FORWARD_SMALL_BLOCK, _FORWARD_SMALL_WARPS
    else:
        block, warps = _FORWARD_BLOCK, _FORWARD_WARPS
    _launch(
        _forward_kernel,
        num_tokens * (dim // block),
        (read_logits_TC, x_norm_TC, out_TD),
        dim,
        block,
        warps,
    )
    return out_TD


def backward(
    grad_TD: torch.Tensor, read_logits_TC: torch.Tensor, x_norm_TC: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The read logits' and the streams' gradients for the output gradient
    ``grad_TD`` (contiguous), contiguous bf16 ``[T, 4 * D]`` each."""
    num_tokens, channels = read_logits_TC.shape
    dim = channels // NUM_STREAMS
    grad_logits_TC = torch.empty_like(read_logits_TC)
    grad_x_TC = torch.empty_like(x_norm_TC)
    _launch(
        _backward_kernel,
        num_tokens * (channels // _BACKWARD_BLOCK),
        (grad_TD, read_logits_TC, x_norm_TC, grad_logits_TC, grad_x_TC),
        dim,
        _BACKWARD_BLOCK,
        _BACKWARD_WARPS,
    )
    return grad_logits_TC, grad_x_TC

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``attn_output_gate`` that match its native reference bit
for bit.

Native (eager) runs two bf16 ops, each computing in fp32 and rounding its
result to bf16 (the reshape to ``[T, H * V]`` of a head-major product is a
copy, exact):

- ``sig = sigmoid(g)``: ATen's ``div.rn(1, 1 + expf(-g))`` with libdevice's
  (non-FTZ) ``expf``;
- ``y = o * sig``, the fp32 product of two bf16 values.

Its backward (eager autograd), for the output's gradient ``t``: the product's
``grad_o = bf16(t * sig)`` and ``grad_sig = bf16(t * o)``, and ATen's sigmoid
backward ``a * (1 - b) * b``: ``grad_g = bf16((grad_sig * (1 - sig)) * sig)``
in fp32. That order matters where ``grad_g`` is subnormal (fewer fp32 bits,
so the bf16 rounding sees the intermediate's); Inductor's ``a * (b * (1 -
b))`` rounds differently there.

These kernels recompute every intermediate with the same roundings, in the
same order, with no fma contraction (``enable_fp_fusion=False``) and no flush
to zero. Each program takes ROWS consecutive rows (token, head) of V
elements (``_config`` picks the tiles):

- Forward: loads the rows of ``out_THV`` and of ``gate_THV``, writes the
  rows of the output.
- Backward: loads the rows of ``t``, ``out_THV`` and ``gate_THV``, writes
  both gradients' rows.

The forward's sigmoid is ``exact_div.sigmoid_rn``: libdevice's ``expf`` and
``div.rn``'s fast path on packed pairs, bit for bit ATen's fp32 sigmoid, with
no branch per element (the full path runs for all four elements of a call,
behind one branch, only for ``1 + expf(-g)`` at or past 2^126). Inductor's
``rcp.rn`` wraps each element's reciprocal in a range check, a branch and a
slow-path call: Inductor's forward kernels take 1.03-1.09x this forward's
time after an L2 flush and 1.29-1.36x right after GEMMs (lower clocks). The
backward, bound by memory (86-92% of the DRAM roofline from 64k tokens),
runs ``sigmoid_rn`` with a packed gate from 2^26 elements and Inductor's
``rcp.rn`` otherwise (see ``_config``).

``out_THV`` is token-major (contiguous ``[T, H, V]``, Qwen3.5's attention)
or head-major (a contiguous ``[H, T, V]`` transposed, QSA's), ``gate_THV``
contiguous (QSA's) or packed (the second half of a contiguous ``[T, H, 2V]``
query/gate projection, Qwen3.5's); the output and the gradients are
contiguous (``[T, H * V]``, ``[T, H, V]``). H and V are compile-time
constants (one compile per head shape and layout), so a row's token and head
(for a head-major ``out_THV``) are an int32 division by a constant; offsets
are int64 (``T * H * V`` can pass 2^31).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103), Triton 3.9.0.
"""

import functools

import torch
import triton
import triton.language as tl
from triton import knobs
from triton.language.extra import libdevice
from triton.runtime import driver

from torchtitan_kernels.kernels.triton.exact_div import sigmoid_rn

# The largest head dim the kernels take (a tile holds whole heads, padded to
# a power of 2).
MAX_HEAD_DIM = 1024
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@triton.jit
def _bf16(x):
    # Round to bf16 and back: an eager bf16 op's result.
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _sigmoid(g, RCP: tl.constexpr):
    # ATen's fp32 sigmoid, div.rn(1, 1 + expf(-g)), bit for bit either way:
    # Inductor's rcp.rn (a range check, a branch and a slow-path call per
    # element) or exact_div.sigmoid_rn (div.rn's fast path on packed pairs,
    # one branch per four elements).
    if RCP:
        return libdevice.rcp_rn(1.0 + libdevice.exp(-g))
    else:
        return sigmoid_rn(g)


@triton.jit
def _tile(
    num_tokens,
    H: tl.constexpr,
    V: tl.constexpr,
    VB: tl.constexpr,
    ROWS: tl.constexpr,
    OUT_HEAD_MAJOR: tl.constexpr,
    GATE_PACKED: tl.constexpr,
):
    """This program's tile, ROWS consecutive rows (token, head) of V: its
    ``[T, H * V]`` offsets (the output's, the gradients'), its ``out_THV``
    and ``gate_THV`` offsets, and its mask."""
    # Rows count tokens times heads, at most 2^30 (covers); offsets are int64.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, VB)[None, :]
    flat = (rows.to(tl.int64) * V)[:, None] + cols
    if OUT_HEAD_MAJOR:
        # out_THV[t, h, v] at h * T * V + t * V + v
        token = rows // H
        head = rows - token * H
        row = head.to(tl.int64) * (num_tokens.to(tl.int64) * V) + token.to(tl.int64) * V
        out = row[:, None] + cols
    else:
        out = flat
    if GATE_PACKED:
        # gate_THV[t, h, v] at (t * H + h) * 2V + v
        gate = (rows.to(tl.int64) * (2 * V))[:, None] + cols
    else:
        gate = flat
    mask = (rows < num_tokens * H)[:, None]
    if VB != V:
        mask = mask & (cols < V)
    return flat, out, gate, mask


@triton.jit(do_not_specialize=["num_tokens"])
def _forward_kernel(
    O,
    G,
    Y,
    num_tokens,
    H: tl.constexpr,
    V: tl.constexpr,
    VB: tl.constexpr,
    ROWS: tl.constexpr,
    OUT_HEAD_MAJOR: tl.constexpr,
    GATE_PACKED: tl.constexpr,
    RCP: tl.constexpr,
):
    flat, out, gate, mask = _tile(
        num_tokens, H, V, VB, ROWS, OUT_HEAD_MAJOR, GATE_PACKED
    )
    o = tl.load(O + out, mask=mask).to(tl.float32)
    g = tl.load(G + gate, mask=mask, other=0.0).to(tl.float32)
    # y = bf16(o * bf16(sigmoid(g)))
    tl.store(Y + flat, (o * _bf16(_sigmoid(g, RCP))).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["num_tokens"])
def _backward_kernel(
    T_,
    O,
    G,
    GO,
    GG,
    num_tokens,
    H: tl.constexpr,
    V: tl.constexpr,
    VB: tl.constexpr,
    ROWS: tl.constexpr,
    OUT_HEAD_MAJOR: tl.constexpr,
    GATE_PACKED: tl.constexpr,
    RCP: tl.constexpr,
):
    flat, out, gate, mask = _tile(
        num_tokens, H, V, VB, ROWS, OUT_HEAD_MAJOR, GATE_PACKED
    )
    t = tl.load(T_ + flat, mask=mask).to(tl.float32)
    o = tl.load(O + out, mask=mask).to(tl.float32)
    g = tl.load(G + gate, mask=mask, other=0.0).to(tl.float32)
    sig = _bf16(_sigmoid(g, RCP))
    grad_sig = _bf16(t * o)
    # ATen's sigmoid backward, a * (1 - b) * b: (a * (1 - b)) * b
    grad_g = (grad_sig * (1.0 - sig)) * sig
    tl.store(GO + flat, (t * sig).to(tl.bfloat16), mask=mask)
    tl.store(GG + flat, grad_g.to(tl.bfloat16), mask=mask)


def _layouts(out_THV: torch.Tensor, gate_THV: torch.Tensor) -> tuple[bool, bool] | None:
    """(out_THV head-major, gate_THV packed) from their strides, or None for
    a layout the kernels don't take. ``out_THV`` is token-major (contiguous)
    or head-major (a contiguous ``[H, T, V]`` transposed), ``gate_THV``
    contiguous or packed (strides ``(2HV, 2V, 1)``). A size-1 dim's stride
    doesn't count: T = 1 or H = 1 is token-major, and contiguous where it
    can be."""
    num_tokens, num_heads, head_dim = out_THV.shape
    stride_t, stride_h, stride_v = out_THV.stride()
    if head_dim > 1 and stride_v != 1:
        return None
    if (num_heads == 1 or stride_h == head_dim) and (
        num_tokens == 1 or stride_t == num_heads * head_dim
    ):
        out_head_major = False
    elif (num_tokens == 1 or stride_t == head_dim) and (
        num_heads == 1 or stride_h == num_tokens * head_dim
    ):
        out_head_major = True
    else:
        return None
    stride_t, stride_h, stride_v = gate_THV.stride()
    if head_dim > 1 and stride_v != 1:
        return None
    for packed in (False, True):
        head_stride = head_dim * (2 if packed else 1)
        if (num_heads == 1 or stride_h == head_stride) and (
            num_tokens == 1 or stride_t == num_heads * head_stride
        ):
            return out_head_major, packed
    return None


def covers(out_THV: torch.Tensor, gate_THV: torch.Tensor) -> bool:
    """Whether these kernels take the inputs: bf16 CUDA ``[T, H, V]`` tensors
    of one shape on one device, with T, H >= 1, T * H <= 2^30 and 1 <= V <=
    ``MAX_HEAD_DIM``; ``out_THV`` contiguous or a contiguous ``[H, T, V]``
    transposed, ``gate_THV`` contiguous or the second half of a contiguous
    ``[T, H, 2V]`` (any storage offset)."""
    if out_THV.dim() != 3 or gate_THV.shape != out_THV.shape:
        return False
    num_tokens, num_heads, head_dim = out_THV.shape
    return (
        num_tokens >= 1
        and num_heads >= 1
        and 1 <= head_dim <= MAX_HEAD_DIM
        and num_tokens * num_heads <= 2**30
        and out_THV.dtype == torch.bfloat16
        and gate_THV.dtype == torch.bfloat16
        and out_THV.is_cuda
        and gate_THV.device == out_THV.device
        and _layouts(out_THV, gate_THV) is not None
    )


def _next_power_of_2(n: int) -> int:
    return 1 << (n - 1).bit_length()


# Element counts from which _config picks other tiles or the other sigmoid.
_SIZE_STEPS = (2**24, 2**26, 2**28)


@functools.cache
def _config(
    num_heads: int,
    head_dim: int,
    out_head_major: bool,
    gate_packed: bool,
    backward: bool,
    size: int,
) -> tuple[int, int, int, bool]:
    """(VB, ROWS, warps, RCP): the padded head dim, the rows of a tile, the
    warps of a program and the sigmoid (``_sigmoid``), for ``size``, the
    number of ``_SIZE_STEPS`` the element count reaches. Tuned on GB300 at
    the models' head shapes (V = 256, H = 6 to 64) at 4k to 256k tokens,
    after an L2 flush and right after GEMMs (the clocks a training step runs
    them at); they don't change the bits. Other head dims scale the tiles by
    256 / VB.

    Bound by memory, the backward takes the same time with either sigmoid
    after an L2 flush, at full clocks, but right after GEMMs ``sigmoid_rn``
    takes 0.85-0.90x the time of ``rcp.rn`` in the same tile. With a
    contiguous gate (QSA's) at H = 16, though, every tile with ``sigmoid_rn``
    measured 0.1-0.6% slower than the ``inductor_triton`` kernel after an L2
    flush, and so did a packed gate's below 2^26 elements; those run
    ``rcp.rn``."""
    vb = _next_power_of_2(head_dim)
    if not backward:
        # 4 rows on 4 warps (8 elements per thread), 8 rows (16) from 2^24
        # elements, sigmoid_rn
        rows, warps, rcp = (2048 if size >= 1 else 1024) // vb, 4, False
    elif gate_packed and size >= 2:
        # From 2^26 elements: 16 rows on 16 warps (8 elements per thread),
        # sigmoid_rn
        rows, warps, rcp = 4096 // vb, 16, False
    elif not gate_packed and size >= 3:
        # From 2^28 elements: 8 rows on 8 warps (8 elements per thread),
        # rcp.rn
        rows, warps, rcp = 2048 // vb, 8, True
    else:
        # 16 rows on 8 warps (16 elements per thread), rcp.rn
        rows, warps, rcp = 4096 // vb, 8, True
    rows = max(rows, 1)
    return vb, rows, max(1, min(warps, rows * vb // 256)), rcp


# Kernels compiled for 16-byte aligned tensors, by kernel, device, head shape,
# layouts, tile and index width of the token count: everything else Triton
# specializes them on is fixed (bf16 tensors, the token count not
# specialized).
_COMPILED: dict[tuple, triton.compiler.CompiledKernel] = {}


def _launch(
    kernel: triton.runtime.JITFunction,
    tensors: tuple[torch.Tensor, ...],
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    layouts: tuple[bool, bool],
    backward: bool,
) -> None:
    """Launch ``kernel`` on ``tensors`` on the current stream.

    A ``JITFunction`` launch specializes its arguments on every call, about
    10 us more host time than the kernel takes on the GPU at RL decode sizes
    (as ``mask_padded_routes``): aligned tensors launch the kernel compiled
    for them directly, as ``JITFunction.run`` does after its lookup.
    """
    out_head_major, gate_packed = layouts
    numel = num_tokens * num_heads * head_dim
    size = (
        (numel >= _SIZE_STEPS[0])
        + (numel >= _SIZE_STEPS[1])
        + (numel >= _SIZE_STEPS[2])
    )
    vb, rows, warps, rcp = _config(
        num_heads, head_dim, out_head_major, gate_packed, backward, size
    )
    num_programs = -(-num_tokens * num_heads // rows)
    constexprs = (num_heads, head_dim, vb, rows, out_head_major, gate_packed, rcp)
    device = tensors[0].device.index
    aligned = all(t.data_ptr() % 16 == 0 for t in tensors)
    key = (kernel, device, *constexprs, warps, num_tokens > 2**31 - 1)
    compiled = _COMPILED.get(key) if aligned else None
    # With a launch hook (a profiler's), JITFunction.run's path, which builds
    # the launch metadata the hook reads.
    hooked = (
        knobs.runtime.launch_enter_hook.calls or knobs.runtime.launch_exit_hook.calls
    )
    if compiled is None or hooked:
        launched = kernel[(num_programs,)](
            *tensors,
            num_tokens,
            H=num_heads,
            V=head_dim,
            VB=vb,
            ROWS=rows,
            OUT_HEAD_MAJOR=out_head_major,
            GATE_PACKED=gate_packed,
            RCP=rcp,
            num_warps=warps,
            **_OPTIONS,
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
        num_tokens,
        *constexprs,
    )


def forward(out_THV: torch.Tensor, gate_THV: torch.Tensor) -> torch.Tensor:
    """native's output, a contiguous bf16 ``[T, H * V]``."""
    num_tokens, num_heads, head_dim = out_THV.shape
    out_TD = out_THV.new_empty(num_tokens, num_heads * head_dim)
    _launch(
        _forward_kernel,
        (out_THV, gate_THV, out_TD),
        num_tokens,
        num_heads,
        head_dim,
        _layouts(out_THV, gate_THV),
        backward=False,
    )
    return out_TD


def backward(
    grad_TD: torch.Tensor, out_THV: torch.Tensor, gate_THV: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``out_THV``'s and ``gate_THV``'s gradients (contiguous ``[T, H, V]``)
    for the output gradient ``grad_TD`` (contiguous)."""
    num_tokens, num_heads, head_dim = out_THV.shape
    grad_out_THV = out_THV.new_empty(num_tokens, num_heads, head_dim)
    grad_gate_THV = out_THV.new_empty(num_tokens, num_heads, head_dim)
    _launch(
        _backward_kernel,
        (grad_TD, out_THV, gate_THV, grad_out_THV, grad_gate_THV),
        num_tokens,
        num_heads,
        head_dim,
        _layouts(out_THV, gate_THV),
        backward=True,
    )
    return grad_out_THV, grad_gate_THV

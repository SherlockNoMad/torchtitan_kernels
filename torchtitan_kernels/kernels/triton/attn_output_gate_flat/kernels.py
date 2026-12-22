# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``attn_output_gate_flat`` that match its native reference
bit for bit.

Native (eager) runs two bf16 ops, each computing in fp32 and rounding its
result to bf16 (``flatten`` of a head-major ``out_THV`` is a copy, exact):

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
to zero. Each program takes a tile of TB tokens by HB heads by the V
elements of a head (TB x HB rows of V), and the tiles run token by token,
each token's heads in order (``_config`` picks the tiles):

- Forward: loads the tile of ``gate_TD`` and of ``out_THV``, writes the tile
  of the output.
- Backward: loads the tiles of ``t``, ``out_THV`` and ``gate_TD``, writes
  both gradients' tiles.

Their sigmoid is ``exact_div.sigmoid_rn``: libdevice's ``expf`` and
``div.rn``'s fast path on packed pairs, bit for bit ATen's fp32 sigmoid, with
no branch per element (the full path runs for all four elements of a call,
behind one branch, only for ``1 + expf(-g)`` at or past 2^126). Inductor's
``rcp.rn`` wraps each element's reciprocal in a range check, a branch and a
slow-path call: with it, Kimi K3.1's head-major forward takes 1.06x the time
after an L2 flush, and both directions 1.1-1.25x right after GEMMs (lower
clocks). From 2^28 elements the token-major forward and the backward, bound
by memory at 91-93% of the DRAM roofline, run Inductor's tiles and ``rcp.rn``
(see ``_config``).

``out_THV`` is token-major (contiguous ``[T, H, V]``, Kimi K3) or head-major
(a contiguous ``[H, T, V]`` transposed, Kimi K3.1); the gate, the output and
the gradients are contiguous ``[T, H * V]`` (``out_THV``'s gradient is a
contiguous ``[T, H, V]``, as native's). H and V are compile-time constants
(one compile per head shape and layout), so a program's token and head are
divisions by constants; offsets are int64 (``T * H * V`` can pass 2^31).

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
    TB: tl.constexpr,
    HB: tl.constexpr,
    HEAD_MAJOR: tl.constexpr,
):
    """This program's tile: its ``[T, H * V]`` offsets (the gate's, the
    output's, the gradients'), its ``out_THV`` offsets, and its mask."""
    HEAD_TILES: tl.constexpr = (H + HB - 1) // HB
    pid = tl.program_id(0)
    if not HEAD_MAJOR and TB == 1 and VB == V and H % HB == 0:
        # HB * V consecutive elements of every tensor, unmasked
        flat = pid.to(tl.int64) * (HB * V) + tl.arange(0, HB * V)
        out = flat
        mask = tl.full([HB * V], True, tl.int1)
    else:
        rows = tl.arange(0, TB * HB)
        token = (pid // HEAD_TILES).to(tl.int64) * TB + rows // HB
        head = (pid % HEAD_TILES) * HB + rows % HB
        cols = tl.arange(0, VB)
        flat = (token * (H * V) + head * V)[:, None] + cols[None, :]
        if HEAD_MAJOR:
            # out_THV[t, h, v] at h * T * V + t * V + v
            row = head.to(tl.int64) * (num_tokens.to(tl.int64) * V) + token * V
            out = row[:, None] + cols[None, :]
        else:
            out = flat
        mask = tl.full([TB * HB, VB], True, tl.int1)
        if VB != V:
            mask = mask & (cols < V)[None, :]
        if H % HB != 0:
            mask = mask & (head < H)[:, None]
        if TB > 1:
            mask = mask & (token < num_tokens)[:, None]
    return flat, out, mask


@triton.jit(do_not_specialize=["num_tokens"])
def _forward_kernel(
    O,
    G,
    Y,
    num_tokens,
    H: tl.constexpr,
    V: tl.constexpr,
    VB: tl.constexpr,
    TB: tl.constexpr,
    HB: tl.constexpr,
    HEAD_MAJOR: tl.constexpr,
    RCP: tl.constexpr,
):
    flat, out, mask = _tile(num_tokens, H, V, VB, TB, HB, HEAD_MAJOR)
    g = tl.load(G + flat, mask=mask, other=0.0).to(tl.float32)
    o = tl.load(O + out, mask=mask).to(tl.float32)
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
    TB: tl.constexpr,
    HB: tl.constexpr,
    HEAD_MAJOR: tl.constexpr,
    RCP: tl.constexpr,
):
    flat, out, mask = _tile(num_tokens, H, V, VB, TB, HB, HEAD_MAJOR)
    t = tl.load(T_ + flat, mask=mask).to(tl.float32)
    o = tl.load(O + out, mask=mask).to(tl.float32)
    g = tl.load(G + flat, mask=mask, other=0.0).to(tl.float32)
    sig = _bf16(_sigmoid(g, RCP))
    grad_sig = _bf16(t * o)
    # ATen's sigmoid backward, a * (1 - b) * b: (a * (1 - b)) * b
    grad_g = (grad_sig * (1.0 - sig)) * sig
    tl.store(GG + flat, grad_g.to(tl.bfloat16), mask=mask)
    tl.store(GO + flat, (t * sig).to(tl.bfloat16), mask=mask)


def _layout(out_THV: torch.Tensor) -> bool | None:
    """Whether ``out_THV`` is head-major (a contiguous ``[H, T, V]``
    transposed: True), token-major (contiguous: False) or neither (None), from
    its strides (a size-1 dim's stride doesn't count, so T = 1 or H = 1 is
    token-major)."""
    num_tokens, num_heads, head_dim = out_THV.shape
    stride_t, stride_h, stride_v = out_THV.stride()
    if head_dim > 1 and stride_v != 1:
        return None
    if (num_heads == 1 or stride_h == head_dim) and (
        num_tokens == 1 or stride_t == num_heads * head_dim
    ):
        return False
    if (num_tokens == 1 or stride_t == head_dim) and (
        num_heads == 1 or stride_h == num_tokens * head_dim
    ):
        return True
    return None


def covers(out_THV: torch.Tensor, gate_TD: torch.Tensor) -> bool:
    """Whether these kernels take the inputs: bf16 CUDA tensors on one device,
    ``out_THV`` ``[T, H, V]`` contiguous or a contiguous ``[H, T, V]``
    transposed, ``gate_TD`` a contiguous ``[T, H * V]``, with T, H >= 1 and
    1 <= V <= ``MAX_HEAD_DIM``."""
    if out_THV.dim() != 3 or gate_TD.dim() != 2:
        return False
    num_tokens, num_heads, head_dim = out_THV.shape
    return (
        num_tokens >= 1
        and num_heads >= 1
        and 1 <= head_dim <= MAX_HEAD_DIM
        and gate_TD.shape[0] == num_tokens
        and gate_TD.shape[1] == num_heads * head_dim
        and out_THV.dtype == torch.bfloat16
        and gate_TD.dtype == torch.bfloat16
        and out_THV.is_cuda
        and gate_TD.device == out_THV.device
        and gate_TD.is_contiguous()
        and _layout(out_THV) is not None
    )


def _next_power_of_2(n: int) -> int:
    return 1 << (n - 1).bit_length()


# From this many elements (21846 tokens at Kimi K3's head shape), the
# token-major forward and the backward run Inductor's tiles and sigmoid (see
# _config).
_LARGE = 2**28


@functools.cache
def _config(
    num_heads: int, head_dim: int, head_major: bool, backward: bool, large: bool
) -> tuple[int, int, int, int, bool]:
    """(VB, TB, HB, warps, RCP): the padded head dim, the tokens and heads of a
    tile, the warps of a program and the sigmoid (``_sigmoid``). Tuned on
    GB300 at Kimi K3's head shape (H = 96, V = 128) at 16 to 256k tokens
    (``large``: ``_LARGE`` elements or more), after an L2 flush and right
    after GEMMs; they don't change the bits. Other head dims scale the tiles
    by 128 / VB.

    Bound by memory, these kernels take the same time with either sigmoid
    after an L2 flush, at full clocks, but right after GEMMs (the clocks a
    training step runs them at) ``sigmoid_rn`` takes 0.79-0.93x the time of
    Inductor's ``rcp.rn``. Only from ``_LARGE`` elements, where the
    token-major forward and the backward run at 91-93% of the DRAM roofline,
    did every tile with ``sigmoid_rn`` measure 0.2-1% slower than Inductor's
    kernel after an L2 flush; there they run Inductor's tile and ``rcp.rn``,
    the same time in both states."""
    vb = _next_power_of_2(head_dim)
    heads = _next_power_of_2(num_heads)
    if not backward and head_major:
        # 8 tokens of one head (2 KB of out_THV in one piece), sigmoid_rn
        tb, hb, warps, rcp = 1024 // vb, 1, 4, False
    elif not backward:
        if large:
            # Inductor's: 2048 consecutive elements on 2 warps, rcp.rn
            tb, hb, warps, rcp = 1, min(2048 // vb, heads), 2, True
        else:
            # 2 tokens of 8 heads, sigmoid_rn
            tb, hb, warps, rcp = 2, min(1024 // vb, heads), 8, False
    elif head_major:
        # 16 tokens of one head: on 4 warps with rcp.rn (Inductor's), on 8
        # warps with sigmoid_rn
        tb, hb, warps, rcp = 2048 // vb, 1, (4 if large else 8), large
    else:
        # 4096 consecutive elements on 16 warps (Inductor's tile)
        tb, hb, warps, rcp = 1, min(4096 // vb, heads), 16, large
    tb = max(tb, 1)
    hb = max(hb, 1)
    return vb, tb, hb, max(1, min(warps, tb * hb * vb // 256)), rcp


# Kernels compiled for 16-byte aligned tensors, by kernel, device, head shape,
# layout, tile and index width of the token count: everything else Triton
# specializes them on is fixed (bf16 tensors, the token count not
# specialized).
_COMPILED: dict[tuple, triton.compiler.CompiledKernel] = {}


def _launch(
    kernel: triton.runtime.JITFunction,
    tensors: tuple[torch.Tensor, ...],
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    head_major: bool,
    backward: bool,
) -> None:
    """Launch ``kernel`` on ``tensors`` on the current stream.

    A ``JITFunction`` launch specializes its arguments on every call, about
    10 us more host time than the kernel takes on the GPU at RL decode sizes
    (as ``mask_padded_routes``): aligned tensors launch the kernel compiled
    for them directly, as ``JITFunction.run`` does after its lookup.
    """
    large = num_tokens * num_heads * head_dim >= _LARGE
    vb, tb, hb, warps, rcp = _config(num_heads, head_dim, head_major, backward, large)
    num_programs = -(-num_tokens // tb) * -(-num_heads // hb)
    constexprs = (num_heads, head_dim, vb, tb, hb, head_major, rcp)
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
            TB=tb,
            HB=hb,
            HEAD_MAJOR=head_major,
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


def forward(out_THV: torch.Tensor, gate_TD: torch.Tensor) -> torch.Tensor:
    """native's output, a contiguous bf16 ``[T, H * V]``."""
    num_tokens, num_heads, head_dim = out_THV.shape
    out_TD = torch.empty_like(gate_TD)
    _launch(
        _forward_kernel,
        (out_THV, gate_TD, out_TD),
        num_tokens,
        num_heads,
        head_dim,
        _layout(out_THV),
        backward=False,
    )
    return out_TD


def backward(
    grad_TD: torch.Tensor, out_THV: torch.Tensor, gate_TD: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``out_THV``'s gradient (a contiguous ``[T, H, V]``) and ``gate_TD``'s
    (a contiguous ``[T, H * V]``) for the output gradient ``grad_TD``
    (contiguous)."""
    num_tokens, num_heads, head_dim = out_THV.shape
    # Allocated in the order Inductor's kernel allocates them: where the two
    # land in memory moved this backward by 0.7% at 64k tokens.
    grad_gate_TD = torch.empty_like(gate_TD)
    grad_out_THV = out_THV.new_empty(num_tokens, num_heads, head_dim)
    _launch(
        _backward_kernel,
        (grad_TD, out_THV, gate_TD, grad_out_THV, grad_gate_TD),
        num_tokens,
        num_heads,
        head_dim,
        _layout(out_THV),
        backward=True,
    )
    return grad_out_THV, grad_gate_TD

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel for ``fp32_to_bf16_split``, bitwise with its native reference.

Per element of fp32 ``x``: ``hi = bf16(x)``, ``mid = bf16(x - hi)`` and, with
3 pieces, ``lo = bf16(x - hi - mid)``, each cast rounding to nearest even
and each subtraction in fp32 (the bf16 -> fp32 widenings are exact, as
native's bit shifts). Piece p of element (t, o) goes to row ``p T + t`` of
``[P T, O]`` (``dim = 0``) or column ``p O + o`` of ``[T, P O]``
(``dim = 1``).

One launch, in the configs Inductor tunes for each (pieces, dim)
(``_CONFIGS``):
- ``dim = 0``: each piece has x's layout, so a program takes BLOCK
  consecutive elements of x (flat);
- ``dim = 1``: a program takes a tile of BLOCK / BLOCK_O rows by BLOCK_O
  columns, BLOCK_O O rounded up to a power of 2, at most 64 (3 pieces) or 128
  (2 pieces), columns past O masked; the grid runs the column tiles fastest.

The vectors come from what Triton knows of the sizes: T O (``dim = 0``) or O
(``dim = 1``) enters as a count of VEC-element vectors, VEC = 1 if the count
is a multiple of 16 (Triton specializes on that) and else its largest
power-of-2 factor up to 8; T itself isn't specialized (no recompile per token
count). With O a multiple of 8 (every model's) every load is a 16-byte vector
at any T.

The arithmetic is native's as written, bf16 -> fp32 by a 16-bit shift, with
the widened pieces stored and rounded to bf16 by the stores (exact).

Offsets are int64: any size runs (int32 offsets measured no faster).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl
from triton import knobs
from triton.runtime import driver

# By (pieces, dim): elements of x per program, the most columns per tile
# (dim 1) and warps; the configs Inductor tunes for each (the
# inductor_triton backend's kernels). A router's columns take smaller tiles
# at fewer elements (_column_block).
_CONFIGS = {
    (3, 0): (256, 1, 2),  # a router's rows: up to O tokens
    (2, 0): (512, 1, 1),  # an LM head's rows
    (3, 1): (2048, 64, 2),  # a router's columns
    (2, 1): (4096, 128, 8),  # an LM head's columns: O tokens or more
}
_MAX_VEC = 8
_MAX_GRID_Y = 65535


@triton.jit(do_not_specialize=["num_rows"])
def _split_kernel(
    x_ptr,
    hi_ptr,
    mid_ptr,
    lo_ptr,
    num_rows: tl.int64,
    num_vecs: tl.int64,
    P: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_O: tl.constexpr,
    VEC: tl.constexpr,
    EVEN_O: tl.constexpr,
):
    # num_vecs: O / VEC, or T O / VEC with dim 0
    num_cols = num_vecs * VEC
    if DIM == 0:
        # Each piece has x's layout: element i of piece p at p T O + i.
        size = num_cols
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < size
        x = tl.load(x_ptr + offs, mask=mask)
    else:
        # grid: (column tiles, row tiles split over y and z, as the y grid
        # stops at 65535)
        BLOCK_T: tl.constexpr = BLOCK // BLOCK_O
        row_tile = tl.program_id(1) + tl.program_id(2) * tl.num_programs(1)
        rows = row_tile.to(tl.int64) * BLOCK_T
        rows = rows + tl.arange(0, BLOCK_T)[:, None].to(tl.int64)
        cols = tl.program_id(0).to(tl.int64) * BLOCK_O
        cols = cols + tl.arange(0, BLOCK_O)[None, :].to(tl.int64)
        mask = rows < num_rows
        if not EVEN_O:
            mask = mask & (cols < num_cols)
        x = tl.load(x_ptr + (cols + num_cols * rows), mask=mask)
        offs = cols + P * num_cols * rows
    # Native's ops as written, bf16 -> fp32 by a 16-bit shift, with the
    # widened pieces stored (each exactly a bf16, so the store's rounding
    # keeps its bits). Written this way the compiler converts two values per
    # instruction: with direct casts to bf16 each launch took 0.1-0.25 us
    # more (CUPTI, 1k-8k tokens).
    hi = x.to(tl.bfloat16).to(tl.float32)
    rest = x - _widen(hi.to(tl.bfloat16))
    mid = rest.to(tl.bfloat16).to(tl.float32)
    tl.store(hi_ptr + offs, hi, mask=mask)
    tl.store(mid_ptr + offs, mid, mask=mask)
    if P == 3:
        lo = (rest - _widen(mid.to(tl.bfloat16))).to(tl.bfloat16).to(tl.float32)
        tl.store(lo_ptr + offs, lo, mask=mask)


@triton.jit
def _widen(x_bf16):
    """bf16 -> fp32 by shifting the bits, as native's _upcast_to_fp32_by_shift."""
    bits = x_bf16.to(tl.int16, bitcast=True).to(tl.int32) << 16
    return bits.to(tl.float32, bitcast=True)


def covers(x_TO: object, num_pieces: object, dim: object) -> bool:
    """Whether the kernel takes these inputs: a contiguous fp32 CUDA ``[T,
    O]`` (any T and O), 2 or 3 pieces and ``dim`` 0 or 1."""
    return (
        isinstance(x_TO, torch.Tensor)
        and x_TO.is_cuda
        and x_TO.dtype == torch.float32
        and x_TO.dim() == 2
        and x_TO.is_contiguous()
        and type(num_pieces) is int
        and num_pieces in (2, 3)
        and type(dim) is int
        and dim in (0, 1)
    )


def split_outputs(x_TO: torch.Tensor, num_pieces: int, dim: int) -> torch.Tensor:
    """The output, allocated: bf16 ``[P T, O]`` (``dim = 0``) or ``[T, P O]``
    (``dim = 1``)."""
    num_rows, num_cols = x_TO.shape
    if dim == 0:
        shape = (num_pieces * num_rows, num_cols)
    else:
        shape = (num_rows, num_pieces * num_cols)
    return torch.empty(shape, device=x_TO.device, dtype=torch.bfloat16)


def _block_o(num_cols: int, max_block_o: int) -> int:
    """Tile width with ``dim = 1``: O rounded up to a power of 2, at most
    ``max_block_o`` (columns past O masked), as Inductor tiles."""
    return min(1 << (num_cols - 1).bit_length(), max_block_o)


def _column_block(size: int) -> int:
    """Elements per program for a router's columns: enough programs to fill
    the GPU at RL's token counts (CUPTI over every router's O at 256 to 8192
    tokens: 512 below 256k elements, 1024 below 768k, else Inductor's 2048)."""
    if size < 2**18:
        return 512
    return 1024 if size < 3 * 2**18 else 2048


def split(x_TO: torch.Tensor, num_pieces: int, dim: int) -> torch.Tensor:
    """The pieces of ``x_TO`` concatenated along ``dim``, for inputs
    ``covers`` takes."""
    out = split_outputs(x_TO, num_pieces, dim)
    num_rows, num_cols = x_TO.shape
    if out.numel() == 0:
        return out
    block, max_block_o, num_warps = _CONFIGS[num_pieces, dim]
    if (num_pieces, dim) == (3, 1):
        block = _column_block(num_rows * num_cols)
    if dim == 0:
        block_o = 1  # unused
        grid = (-(-(num_rows * num_cols) // block), 1, 1)
    else:
        block_o = _block_o(num_cols, max_block_o)
        row_tiles = -(-num_rows // (block // block_o))
        z = -(-row_tiles // _MAX_GRID_Y)
        grid = (-(-num_cols // block_o), -(-row_tiles // z), z)
    # O (dim 1) or T O (dim 0) as a count of VEC-element vectors; VEC = 1 when
    # the count is a multiple of 16, which Triton then specializes on.
    count = num_rows * num_cols if dim == 0 else num_cols
    vec = 1 if count % 16 == 0 else min(count & -count, _MAX_VEC)
    constants = (num_pieces, dim, block, block_o, vec, num_cols % block_o == 0)
    # A pointer per piece (each piece's first element), as Inductor passes
    # them: with one pointer and in-kernel piece offsets ptxas keeps the
    # offset in a per-thread register, 0.01-0.05 us more per launch.
    piece = count  # elements from one piece's first element to the next's
    _launch(grid, x_TO, out, piece, num_rows, count // vec, constants, num_warps)
    return out


# _split_kernel compiled by device, x's and the pieces' 16-byte alignment,
# the vector count's Triton flags (1, a multiple of 16) and the constants.
_COMPILED: dict[tuple, triton.compiler.CompiledKernel] = {}


def _launch(
    grid: tuple[int, int, int],
    x_TO: torch.Tensor,
    out: torch.Tensor,
    piece: int,
    num_rows: int,
    num_vecs: int,
    constants: tuple,
    num_warps: int,
) -> None:
    """Launch ``_split_kernel`` on a ``grid`` of programs, the pieces of
    ``out`` starting every ``piece`` elements.

    A ``JITFunction`` launch specializes its arguments on every call: about
    20 us more host time than launching the compiled kernel, several times
    what the kernel takes on the GPU at RL's token counts. So the launch
    after the first with the same specialization is the compiled kernel's, as
    ``JITFunction.run`` does after its lookup, with the pointers as
    integers (which Triton's launcher takes as they are). The output is
    fresh, so 16-byte aligned; T isn't specialized; the vector count is, as
    Triton does.
    """
    device = torch.cuda.current_device()
    x_addr, out_addr = x_TO.data_ptr(), out.data_ptr()
    key = (
        device,
        x_addr % 16 == 0,
        piece % 8 == 0,  # the mid and lo pieces' 16-byte alignment
        num_vecs == 1,  # Triton's flags
        num_vecs % 16 == 0,
        *constants,
    )
    compiled = _COMPILED.get(key)
    # With a launch hook (a profiler's), JITFunction.run's path, which builds
    # the launch metadata the hook reads.
    hooked = (
        knobs.runtime.launch_enter_hook.calls or knobs.runtime.launch_exit_hook.calls
    )
    if compiled is None or hooked:
        flat = out.view(-1)
        lo = flat[2 * piece :] if constants[0] == 3 else flat[piece:]
        _COMPILED[key] = _split_kernel[grid](
            x_TO,
            out,
            flat[piece:],
            lo,
            num_rows,
            num_vecs,
            *constants,
            num_warps=num_warps,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
        return
    # TODO: CompiledKernel's launcher signature and HookChain.calls are
    # Triton-internal; a public low-overhead launch API in Triton would
    # replace them.
    compiled.run(
        *grid,
        driver.active.get_current_stream(device),
        compiled.function,
        compiled.packed_metadata,
        None,  # no launch metadata or hooks
        None,
        None,
        x_addr,
        out_addr,
        out_addr + 2 * piece,  # bf16: 2 bytes an element
        out_addr + (4 if constants[0] == 3 else 2) * piece,
        num_rows,
        num_vecs,
        *constants,
    )

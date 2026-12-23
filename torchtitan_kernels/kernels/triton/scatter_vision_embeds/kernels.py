# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels of ``scatter_vision_embeds``: one pass over the tokens each
way, every row finding its run in a table of the runs.

The run table holds the non-empty runs sorted by start, three values per run
(start, length, first vision row), then padding runs that start at T. A row
``t`` is in run ``k``, the last whose start is at most ``t``, if ``t <
start_k + length_k``; its vision row is then ``first_k + t - start_k``. A
launch takes the table one of two ways:

- up to ``MAX_ARG_RUNS`` runs, as kernel arguments, which each row scans;
- more, as int32 on the GPU, which each row binary-searches. The table is
  copied from pinned memory without blocking the host, about 10 us on the
  GPU before the forward can start, which the arguments avoid for small
  batches.

- Forward: ``out[t]`` is ``vision_embeds[v]`` cast to ``inputs_embeds``'
  dtype for a run row, ``inputs_embeds[t]`` for another; each element is read
  once, from one of the two. A program copies one block of one row's columns:
  it finds the row's run on scalars, then loads from that row's one source,
  every load in flight at once.
- Backward: ``grad_inputs[t]`` is +0.0 for a run row and ``grad[t]``
  otherwise; ``grad_vision[v] = grad[t]`` cast to ``vision_embeds``' dtype,
  with -0.0 written as +0.0 when the op has two entries or more (native sums
  one zero-padded gradient per entry). The runs consume every vision row once,
  so each is written once.
"""

import torch
import triton
import triton.language as tl

# Every launch: no FMA contraction (nothing here multiplies and adds floats;
# kept for the rule) and no flush of subnormals, which a copy must keep.
_OPTIONS = {"enable_fp_fusion": False, "enable_reflect_ftz": False}

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# The most runs a launch takes as arguments, and the argument counts it
# compiles (the runs padded to the next).
MAX_ARG_RUNS = 32
_ARG_RUN_COUNTS = (4, 8, 16, 32)


@triton.jit
def _search_table(RUNS, rows, num_runs, steps):
    """``(start, length, first)`` of each row's run (the last starting at or
    before it), from the table on the GPU; zeros for a row before every run.
    ``rows``: a block of rows or one row."""
    # Upper bound: the number of runs starting at or before each row.
    lo = tl.zeros_like(rows)
    hi = tl.zeros_like(rows) + num_runs
    for _ in range(steps):
        searching = lo < hi
        mid = (lo + hi) // 2
        start = tl.load(RUNS + 3 * mid, mask=searching, other=0)
        right = searching & (start <= rows)
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(searching & ~right, mid, hi)
    run = lo - 1
    found = run >= 0
    start = tl.load(RUNS + 3 * run, mask=found, other=0)
    length = tl.load(RUNS + 3 * run + 1, mask=found, other=0)
    first = tl.load(RUNS + 3 * run + 2, mask=found, other=0)
    return start, length, first


@triton.jit
def _scan_args(RUN_ARGS, rows, NUM_ARG_RUNS: tl.constexpr):
    """``_search_table``'s result from the runs passed as arguments, each value
    ``v`` as ``2 * v + 3`` (``arg_runs``)."""
    start = tl.zeros_like(rows)
    length = tl.zeros_like(rows)
    first = tl.zeros_like(rows)
    for i in tl.static_range(NUM_ARG_RUNS):
        run_start = (RUN_ARGS[3 * i] - 3) >> 1
        at_or_after = run_start <= rows
        start = tl.where(at_or_after, run_start, start)
        length = tl.where(at_or_after, (RUN_ARGS[3 * i + 1] - 3) >> 1, length)
        first = tl.where(at_or_after, (RUN_ARGS[3 * i + 2] - 3) >> 1, first)
    return start, length, first


@triton.jit
def _find_runs(RUNS, RUN_ARGS, rows, num_runs, steps, NUM_ARG_RUNS: tl.constexpr):
    """Whether each row is in a run, and its vision row if so."""
    if NUM_ARG_RUNS > 0:
        start, length, first = _scan_args(RUN_ARGS, rows, NUM_ARG_RUNS)
    else:
        start, length, first = _search_table(RUNS, rows, num_runs, steps)
    in_run = (start <= rows) & (rows < start + length)
    vision_row = first.to(tl.int64) + (rows - start)
    return in_run, vision_row


@triton.jit
def _forward_kernel(
    X,
    VISION,
    OUT,
    RUNS,
    RUN_ARGS,
    num_runs,
    steps,
    D: tl.constexpr,
    BD: tl.constexpr,
    NUM_ARG_RUNS: tl.constexpr,
):
    """One row (grid axis 0) and one block of its columns (axis 1) per
    program."""
    row32 = tl.program_id(0)
    in_run, vision_row = _find_runs(
        RUNS, RUN_ARGS, row32, num_runs, steps, NUM_ARG_RUNS
    )
    row = row32.to(tl.int64)
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    col_ok = None if D % BD == 0 else cols < D
    if in_run:
        v = tl.load(VISION + vision_row * D + cols, mask=col_ok)
        tl.store(OUT + row * D + cols, v.to(OUT.dtype.element_ty), mask=col_ok)
    else:
        x = tl.load(X + row * D + cols, mask=col_ok)
        tl.store(OUT + row * D + cols, x, mask=col_ok)


@triton.jit
def _backward_kernel(
    G,
    GRAD_X,
    GRAD_VISION,
    RUNS,
    RUN_ARGS,
    T,
    num_runs,
    steps,
    D: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
    NUM_ARG_RUNS: tl.constexpr,
    POSITIVE_ZERO: tl.constexpr,
):
    rows32 = tl.program_id(0) * BM + tl.arange(0, BM)
    row_ok = rows32 < T
    in_run, vision_row = _find_runs(
        RUNS, RUN_ARGS, rows32, num_runs, steps, NUM_ARG_RUNS
    )
    rows = rows32.to(tl.int64)
    to_vision = (row_ok & in_run)[:, None]
    for c in tl.static_range(0, D, BD):
        cols = c + tl.arange(0, BD)
        col_ok = (cols < D)[None, :]
        offsets = rows[:, None] * D + cols[None, :]
        g = tl.load(G + offsets, mask=row_ok[:, None] & col_ok)
        grad_x = tl.where(to_vision, tl.zeros_like(g), g)
        tl.store(GRAD_X + offsets, grad_x, mask=row_ok[:, None] & col_ok)
        grad_vision = g.to(GRAD_VISION.dtype.element_ty)
        if POSITIVE_ZERO:
            grad_vision = tl.where(
                grad_vision == 0, tl.zeros_like(grad_vision), grad_vision
            )
        tl.store(
            GRAD_VISION + vision_row[:, None] * D + cols[None, :],
            grad_vision,
            mask=to_vision & col_ok,
        )


def covers(inputs_embeds: torch.Tensor, vision_embeds: torch.Tensor) -> bool:
    """Whether the kernels take these inputs: contiguous ``[T, D]`` and ``[V,
    D]`` CUDA tensors of one D, each bf16, fp16 or fp32, with T >= 1."""
    return (
        inputs_embeds.dim() == 2
        and vision_embeds.dim() == 2
        and inputs_embeds.is_cuda
        and vision_embeds.device == inputs_embeds.device
        and inputs_embeds.dtype in _DTYPES
        and vision_embeds.dtype in _DTYPES
        and inputs_embeds.shape[0] >= 1
        and inputs_embeds.shape[1] >= 1
        and vision_embeds.shape[1] == inputs_embeds.shape[1]
        and inputs_embeds.is_contiguous()
        and vision_embeds.is_contiguous()
    )


def table_on_gpu(num_entries: int) -> bool:
    """Whether a launch takes the run table on the GPU (or as arguments), for
    an op with ``num_entries`` ``vision_positions`` entries."""
    return num_entries > MAX_ARG_RUNS


def num_table_runs(num_entries: int) -> int:
    """The run table's length: one run per ``vision_positions`` entry, padded
    to an argument count for arguments; at least one."""
    if table_on_gpu(num_entries):
        return num_entries
    return next(n for n in _ARG_RUN_COUNTS if n >= num_entries)


def run_table(positions: list[int], num_tokens: int, num_vision_rows: int) -> list[int]:
    """The run table, flat. ``positions`` holds each entry's start and length.
    Raises ``ValueError`` for runs that don't consume exactly
    ``num_vision_rows`` rows (native's error), or that leave the sequence or
    overlap."""
    runs, vision_offset = [], 0
    for start, length in zip(positions[::2], positions[1::2]):
        if length < 0 or start < 0 or start + length > num_tokens:
            raise ValueError(
                f"Vision placeholder run at {start} of {length} rows leaves the "
                f"{num_tokens}-token sequence."
            )
        if length:
            runs.append((start, length, vision_offset))
        vision_offset += length
    if vision_offset != num_vision_rows:
        raise ValueError(
            f"Vision placeholder runs consume {vision_offset} embeddings but "
            f"the packed vision output contains {num_vision_rows}."
        )
    runs.sort()
    for (start, length, _), (next_start, _, _) in zip(runs, runs[1:]):
        if next_start < start + length:
            raise ValueError(
                f"Vision placeholder runs at {start} and {next_start} overlap."
            )
    padding = num_table_runs(len(positions) // 2) - len(runs)
    runs += [(num_tokens, 0, 0)] * padding
    return [value for run in runs for value in run]


def upload(table: list[int], device: torch.device) -> torch.Tensor:
    """``table`` as int32 on ``device``, copied without blocking the host (from
    pinned memory, which a CUDA graph captured here keeps for its replays)."""
    host = torch.tensor(table, dtype=torch.int32, pin_memory=True)
    return host.to(device, non_blocking=True)


def arg_runs(table: list[int]) -> tuple[int, ...]:
    """``table`` as kernel arguments: each value ``v`` as ``2 * v + 3``, odd and
    at least 3, so that Triton, which specializes an integer argument that is 1
    or a multiple of 16, compiles one kernel per argument count."""
    return tuple(2 * value + 3 for value in table)


def _run_args(fallback: torch.Tensor, runs: torch.Tensor | tuple) -> tuple[list, int]:
    """The kernels' run arguments (``RUNS``, ``RUN_ARGS``, ``num_runs``,
    ``steps``: ``runs`` on the GPU, or as arguments with ``fallback`` for the
    unread table pointer), and ``NUM_ARG_RUNS``."""
    if isinstance(runs, torch.Tensor):
        num_runs = runs.numel() // 3
        return [runs, (3,), num_runs, num_runs.bit_length()], 0
    num_runs = len(runs) // 3
    return [fallback, runs, num_runs, 0], num_runs


def _launch(
    num_tokens: int, d: int, fallback: torch.Tensor, runs: torch.Tensor | tuple
) -> tuple[tuple[int], list, dict]:
    """The backward's grid, run arguments (``_run_args``) and constants."""
    # Launch shape only: tuned on GB300.
    bd = min(triton.next_power_of_2(d), 1024)
    bm = max(1, 4096 // bd)
    grid = (triton.cdiv(num_tokens, bm),)
    args, num_arg_runs = _run_args(fallback, runs)
    meta = {"D": d, "BM": bm, "BD": bd, "NUM_ARG_RUNS": num_arg_runs}
    return grid, args, {**meta, "num_warps": 4, **_OPTIONS}


def _forward_launch(
    num_tokens: int, d: int, fallback: torch.Tensor, runs: torch.Tensor | tuple
) -> tuple[tuple[int, int], list, dict]:
    """The forward's grid, run arguments (``_run_args``) and constants."""
    # Launch shape only: tuned on GB300. Fewer warps as the programs grow,
    # which keeps each thread's share of the run lookup small. (Copying all
    # of a few rows' column blocks in a program, one after another, each
    # block's loads waiting for the store before it, was 3.4x slower at 16
    # tokens and 1% slower at 64k.)
    bd = min(triton.next_power_of_2(d), 2048)
    grid = (num_tokens, triton.cdiv(d, bd))
    programs = grid[0] * grid[1]
    num_warps = 4 if programs <= 512 else 2 if programs < 2048 else 1
    args, num_arg_runs = _run_args(fallback, runs)
    meta = {"D": d, "BD": bd, "NUM_ARG_RUNS": num_arg_runs}
    return grid, args, {**meta, "num_warps": num_warps, **_OPTIONS}


def forward(
    inputs_embeds: torch.Tensor,
    vision_embeds: torch.Tensor,
    runs: torch.Tensor | tuple[int, ...],
) -> torch.Tensor:
    """The output: ``inputs_embeds`` with the run rows from ``vision_embeds``.
    ``runs`` is the run table on the GPU (``upload``) or as arguments
    (``arg_runs``)."""
    num_tokens, d = inputs_embeds.shape
    out = torch.empty_like(inputs_embeds)
    grid, args, meta = _forward_launch(num_tokens, d, inputs_embeds, runs)
    _forward_kernel[grid](inputs_embeds, vision_embeds, out, *args, **meta)
    return out


def backward(
    grad: torch.Tensor,
    vision_embeds: torch.Tensor,
    runs: torch.Tensor | tuple[int, ...],
    positive_zero: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(grad_inputs, grad_vision)`` from the output's contiguous gradient."""
    num_tokens, d = grad.shape
    grad_inputs = torch.empty_like(grad)
    grad_vision = torch.empty_like(vision_embeds)
    grid, args, meta = _launch(num_tokens, d, grad, runs)
    _backward_kernel[grid](
        grad,
        grad_inputs,
        grad_vision,
        *args[:2],
        num_tokens,
        *args[2:],
        POSITIVE_ZERO=positive_zero,
        **meta,
    )
    return grad_inputs, grad_vision

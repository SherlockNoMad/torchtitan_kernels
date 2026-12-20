# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Planted bugs: what ptxv reports on small Triton kernels, each one bug away
from a correct one (devlog/ptxv_verification.md, section 4).

    python verification/ptxv_planted_bugs.py [KIND ...]

Each kernel computes ``out = x * 2`` over 1000 floats with 8 programs of 128,
except for its bug. The script runs each once on the GPU, captures the launch
and prints ``ptxv check``'s verdict and findings (``--nonfinite`` for the
overflow kernel).
"""

import ptxv  # noqa: I001 -- ptxv's capture must load before the first CUDA work

import sys

import torch
import triton
import triton.language as tl

N = 1000
BLOCK = 128


@triton.jit
def good(x, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(out + i, tl.load(x + i, mask=m) * 2.0, mask=m)


@triton.jit
def oob_read(x, out, n, BLOCK: tl.constexpr):
    # the load has no mask: the last program reads past the end of x
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + i, tl.load(x + i) * 2.0, mask=i < n)


@triton.jit
def oob_write(x, out, n, BLOCK: tl.constexpr):
    # the store has no mask: the last program writes past the end of out
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + i, tl.load(x + i, mask=i < n, other=0.0) * 2.0)


@triton.jit
def race(x, out, n, BLOCK: tl.constexpr):
    # programs 2k and 2k + 1 both write block k, with different values
    pid = tl.program_id(0)
    i = (pid // 2) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(out + i, tl.load(x + i, mask=m) + pid.to(tl.float32), mask=m)


@triton.jit
def atomic_sum(x, out, n, BLOCK: tl.constexpr):
    # float atomics: the order of the sum depends on the schedule
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.atomic_add(out, tl.sum(tl.load(x + i, mask=i < n, other=0.0)))


@triton.jit
def uninit(x, out, n, BLOCK: tl.constexpr):
    # reads out (torch.empty) before writing it
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    v = tl.load(x + i, mask=m) + tl.load(out + i, mask=m) * 0.0
    tl.store(out + i, v, mask=m)


@triton.jit
def overflow(x, out, n, BLOCK: tl.constexpr):
    # exp overflows to inf on finite inputs
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(out + i, tl.exp(tl.load(x + i, mask=m) * 100.0), mask=m)


@triton.jit
def spin(x, out, flag, n, BLOCK: tl.constexpr):
    # program 0 spins until the last program sets a flag: it finishes only if
    # both are resident at once (here the GPU has room for every program)
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    if pid == 0:
        while tl.atomic_add(flag, 0) == 0:
            pass
    tl.store(out + i, tl.load(x + i, mask=m) * 2.0, mask=m)
    if pid == tl.num_programs(0) - 1:
        tl.atomic_xchg(flag, 1)


KINDS = [
    "good",
    "oob_read",
    "oob_write",
    "race",
    "atomic_sum",
    "uninit",
    "overflow",
    "spin",
]


def capture(kind: str):
    """The kernel's launch, with ``out`` allocated inside the capture (so it is
    an output) and starting as zeros in the case (write-only)."""
    x = torch.randn(N, device="cuda")
    grid = (triton.cdiv(N, BLOCK) * (2 if kind == "race" else 1),)

    def run(x):
        out = (
            torch.zeros(1, device="cuda")
            if kind == "atomic_sum"
            else torch.empty(N, device="cuda")
        )
        if kind == "spin":
            flag = torch.zeros(1, device="cuda", dtype=torch.int32)
            spin[grid](x, out, flag, N, BLOCK=BLOCK)
        else:
            globals()[kind][grid](x, out, N, BLOCK=BLOCK)
        return out

    # uninit reads out on purpose: its stale bytes are the bug, so keep them
    write_only = () if kind == "uninit" else ("out",)
    group = ptxv.capture_call(run, {"x": x}, write_only=write_only)
    return next(k for k in group.capture.kernels if k.name == kind)


def main() -> None:
    kinds = sys.argv[1:] or KINDS
    with ptxv.Session(mem_cap=None, workers=4):
        for kind in kinds:
            kernel = capture(kind)
            v = kernel.check(max_states=200_000, nonfinite=kind == "overflow")
            findings = [f for f in v.findings or [] if f.kind != "note"]
            print(
                f"{kind:11s} {','.join(v.classes):18s}"
                f"{' certified' if v.certified else ''}"
                f"{'' if v.complete else ' incomplete'}"
            )
            for f in findings[:2]:
                print(f"    {f.kind}: {f.msg[:150]}")
            if v.nonfinite and v.nonfinite.get("births"):
                b = v.nonfinite["births"][0]
                print(f"    nonfinite: {b['count']} x {b['kind']} at {b['at']}")


if __name__ == "__main__":
    main()

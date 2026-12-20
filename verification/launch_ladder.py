# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The launches (kernel, grid, block) of an op's backend at each of a ladder of
token counts, forward and backward, read from the PyTorch profiler.

    python verification/launch_ladder.py OP BACKEND MODEL OUT.json

``ptxv_verify.py --record`` runs it in a subprocess (ptxv's capture and the
profiler both use CUPTI) to find where the backend's launches change with the
number of tokens: a kernel that only runs above some size has to be checked at
that size.
"""

import gc
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
from torch.profiler import profile, ProfilerActivity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from contract import as_tuple, OpContract  # noqa: E402

# Odd counts: Triton specializes integer arguments divisible by 16, and a
# partial last block is the case worth having.
LADDER = (
    1,
    3,
    17,
    129,
    513,
    1025,
    2049,
    4097,
    8193,
    16385,
    32769,
    65537,
    131073,
    262145,
)


def _contract(op: str) -> OpContract:
    module = importlib.import_module(f"test_{op}")
    (cls,) = [
        v
        for v in vars(module).values()
        if isinstance(v, type) and issubclass(v, OpContract) and v is not OpContract
    ]
    return cls()


def _launches(fn) -> list[list]:
    fn()  # compile, autotune
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "trace.json")
        prof.export_chrome_trace(path)
        with open(path) as f:
            events = json.load(f)["traceEvents"]
    kernels = sorted(
        (e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"]
    )
    return [[e["name"], e["args"].get("grid"), e["args"].get("block")] for e in kernels]


def _leaf(p):
    if isinstance(p, torch.Tensor):
        return p.detach().requires_grad_(p.requires_grad)
    if isinstance(p, (list, tuple)):
        return type(p)(_leaf(q) for q in p)
    return p


def _tensors(p):
    if isinstance(p, torch.Tensor):
        return [p]
    if isinstance(p, (list, tuple)):
        return [t for q in p for t in _tensors(q)]
    return []


def ladder(op: str, backend: str, model: str) -> list[dict]:
    """``[{"tokens", "forward", "backward"}]``, or ``{"tokens", "error"}`` for a
    count the op can't take (the ladder stops at the first out-of-memory)."""
    module = importlib.import_module(f"torchtitan_kernels.interfaces.{op}")
    test = _contract(op)
    rows = []
    for tokens in LADDER:
        try:
            case = test.model_case(model, module.MODEL_DIMS[model], tokens)
            primals, tangents = test.make_inputs(case)
            scalars = test.scalars(case)
            with torch.no_grad():
                forward = _launches(
                    lambda: test.OP(*primals, backend=backend, **scalars)
                )
            backward = None
            if any(t is not None for t in tangents):
                leaves = [_leaf(p) for p in primals]
                outs = as_tuple(test.OP(*leaves, backend=backend, **scalars))
                pairs = [(o, t) for o, t in zip(outs, tangents) if t is not None]
                wrt = [t for t in _tensors(leaves) if t.requires_grad]
                if wrt:
                    backward = _launches(
                        lambda: torch.autograd.grad(
                            [o for o, _ in pairs],
                            wrt,
                            [t for _, t in pairs],
                            retain_graph=True,
                            allow_unused=True,
                        )
                    )
            rows.append({"tokens": tokens, "forward": forward, "backward": backward})
        except Exception as e:  # inputs the op doesn't take, or too large
            rows.append({"tokens": tokens, "error": f"{type(e).__name__}: {e}"[:300]})
            if isinstance(e, torch.OutOfMemoryError):
                break
        finally:
            primals = tangents = leaves = outs = pairs = wrt = None
            gc.collect()
            torch.cuda.empty_cache()
    return rows


if __name__ == "__main__":
    op, backend, model, out = sys.argv[1:]
    Path(out).write_text(json.dumps(ladder(op, backend, model)))

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``python -m torchtitan.train --module e2e_entry --config e2e``: one e2e run.

run.py sets the environment: E2E_CASE, E2E_VARIANT, E2E_OUT, E2E_STEPS,
E2E_GRAPHS (0/1), E2E_DETERMINISTIC (0/1), E2E_META (JSON), E2E_GPU_WAIT_S (how
long a timing run waits for other sessions' processes to leave its GPU before
its timed steps; default 600); E2E_STRICT_KERNELS=1 (passed through) fails the
run on the first call whose bound kernel runs native's code.
"""

import importlib
import json
import os

from e2e_cases import BY_ID
from e2e_host import pin_to_gpu_numa_node, StartupGate
from e2e_kernels import declare_all, kernels_for, KNOWN_FAILURES
from e2e_trainer import configure_e2e


def _fill_fake_pp_receives() -> None:
    """Under the fake process group a pipeline receive never writes its buffer
    (``torch.empty_strided``), so a later stage would read stale memory as its
    input activations and can produce a non-finite loss. Fill each receive
    buffer as the receive would: N(0, 0.02) for floats, zeros otherwise. The
    fill draws from the seeded generator in the same order in every run of a
    case, so native and kernel runs see the same inputs."""
    import torch
    from torch.distributed.pipelining import _recv_buffers
    from torch.utils._python_dispatch import _disable_current_modes

    make = _recv_buffers._make_tensor_from_meta

    def make_filled(meta, device):
        buffer = make(meta, device)
        with _disable_current_modes(), torch.no_grad():
            if buffer.is_floating_point():
                buffer.normal_(0.0, 0.02)
            else:
                buffer.zero_()
        return buffer

    _recv_buffers._make_tensor_from_meta = make_filled


def _audit_uninitialized(out_dir: str, fill: bool) -> None:
    """Experiment (``E2E_AUDIT_FAKE=1``; ``E2E_FILL_EMPTY=1`` also fills):
    count every fake process group collective by method, with how many left
    an output unwritten (a non-root scatter, a receive), and with ``fill``
    zero every tensor ``torch.empty``-like ops return, so no read of
    uninitialized memory from a torch allocation can differ between runs.
    Writes the counts to ``<out_dir>/uninitialized_audit.json`` at exit."""
    import atexit
    import collections
    import functools
    import inspect
    import sys

    import torch
    from torch.distributed._backends import fake
    from torch.utils._python_dispatch import TorchDispatchMode

    calls: collections.Counter = collections.Counter()
    unwritten: collections.Counter = collections.Counter()
    cls = fake.FakeProcessGroup
    methods = [
        name
        for name, value in vars(cls).items()
        if not name.startswith("_")
        and inspect.isfunction(value)
        and name not in ("split", "supports_splitting", "set_timeout", "getBackendName")
    ]

    def counting(name, method):
        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            calls[name] += 1
            work = method(self, *args, **kwargs)
            # Outputs the fake backend leaves untouched: a non-root scatter's,
            # a receive's (fill them as zeros).
            leave = (name == "scatter" and args and len(args) > 1 and not args[1]) or (
                name in ("recv", "recv_anysource")
            )
            if leave:
                unwritten[name] += 1
                if fill:
                    for t in torch.utils._pytree.tree_leaves(args[0]):
                        if isinstance(t, torch.Tensor):
                            t.zero_()
            return work

        return wrapper

    for name in methods:
        setattr(cls, name, counting(name, vars(cls)[name]))

    zeroed: collections.Counter = collections.Counter()
    aten = torch.ops.aten
    empties = {
        aten.empty.memory_format,
        aten.empty_strided.default,
        aten.empty_like.default,
        aten.empty_permuted.default,
        aten.new_empty.default,
        aten.new_empty_strided.default,
    }

    skip = tuple(p for p in os.environ.get("E2E_FILL_SKIP", "").split(",") if p)

    def skipped() -> bool:
        # An allocation made by code under one of E2E_FILL_SKIP's paths (a
        # library that writes its buffers on another stream, which the fill
        # on the allocating stream would race with).
        frame = sys._getframe(2)
        for _ in range(12):
            if frame is None:
                return False
            if any(p in frame.f_code.co_filename for p in skip):
                return True
            frame = frame.f_back
        return False

    class ZeroEmpty(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func in empties and isinstance(out, torch.Tensor):
                if skip and skipped():
                    zeroed["skipped"] += 1
                else:
                    zeroed[str(func)] += 1
                    out.zero_()
            return out

    if fill:
        ZeroEmpty().__enter__()  # for the process's life, on its main thread

    def report() -> None:
        try:
            cudnn = torch.backends.cudnn.version()
        except Exception as e:  # a runtime/compile-time mismatch
            cudnn = f"{type(e).__name__}: {e}"[:200]
        with open(os.path.join(out_dir, "uninitialized_audit.json"), "w") as f:
            json.dump(
                {
                    "fill": fill,
                    "cudnn": cudnn,
                    "fake_collectives": dict(sorted(calls.items())),
                    "fake_unwritten_outputs": dict(sorted(unwritten.items())),
                    "zeroed_empties": dict(sorted(zeroed.items())),
                },
                f,
                indent=1,
            )

    atexit.register(report)


def _deterministic_varlen_attention() -> None:
    """Experiment (``E2E_DET_ATTN=1``): run every varlen attention through
    torchtitan's ``DeterministicVarlenInnerAttention`` (Flash, backward
    deterministic in any mode) instead of its cuDNN-first backends, whose
    backward isn't deterministic, leaving every other kernel as default mode
    has it."""
    from torchtitan.models.common.attention import attention as attn
    from torchtitan.tools.utils import activate_cuda_flash_attention_impl

    activate_cuda_flash_attention_impl()

    # The parameter names are the original's: sharding wrappers read them.
    def forward(
        self,
        q_THK,
        k_THK,
        v_THV,
        *,
        attention_metadata,
        scale=None,
        out_transform=None,
        **kwargs,
    ):
        if out_transform is not None:
            raise ValueError("E2E_DET_ATTN: out_transform isn't supported")
        return attn.DeterministicVarlenInnerAttention.forward(
            self,
            q_THK,
            k_THK,
            v_THV,
            attention_metadata=attention_metadata,
            scale=scale,
        )

    attn.VarlenInnerAttention.forward = forward


def e2e():
    case = BY_ID[os.environ["E2E_CASE"]]
    pinned = pin_to_gpu_numa_node()
    gate = StartupGate()
    gate.startup()  # held through the warm-up steps (e2e_trainer)
    if case.fake_pp_rank is not None:
        _fill_fake_pp_receives()
    fill = os.environ.get("E2E_FILL_EMPTY") == "1"
    if fill or os.environ.get("E2E_AUDIT_FAKE") == "1":
        _audit_uninitialized(os.environ["E2E_OUT"], fill)
    if os.environ.get("E2E_DET_ATTN") == "1":
        _deterministic_varlen_attention()
    import_errors = declare_all()
    config = importlib.import_module(f"e2e_recipes.{case.id}").build()
    meta = json.loads(os.environ.get("E2E_META", "{}"))
    meta["declare_import_errors"] = import_errors
    meta["cpu_pinning"] = pinned
    meta["excluded_kernels"] = KNOWN_FAILURES.get(case.id, {})
    return configure_e2e(
        config,
        os.environ["E2E_OUT"],
        kernels=kernels_for(os.environ["E2E_VARIANT"], case.id),
        steps=int(os.environ["E2E_STEPS"]),
        graphs=os.environ["E2E_GRAPHS"] == "1",
        deterministic=os.environ["E2E_DETERMINISTIC"] == "1",
        meta=meta,
        max_num_documents=(
            int(os.environ["E2E_MAX_DOCS"]) if os.environ.get("E2E_MAX_DOCS") else None
        ),
        gate=gate,
        strict_kernels=os.environ.get("E2E_STRICT_KERNELS") == "1",
        gpu_wait_s=float(os.environ.get("E2E_GPU_WAIT_S") or 600),
    )

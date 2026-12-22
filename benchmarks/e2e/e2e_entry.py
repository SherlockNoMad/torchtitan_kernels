# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``python -m torchtitan.train --module e2e_entry --config e2e``: one e2e run.

run.py sets the environment: E2E_CASE, E2E_VARIANT, E2E_OUT, E2E_STEPS,
E2E_GRAPHS (0/1), E2E_DETERMINISTIC (0/1), E2E_META (JSON), E2E_GPU_WAIT_S (how
long a timing run waits for other sessions' processes to leave its GPU before
its timed steps; default 600), E2E_SHADOW (0/1: compare each bound kernel's
calls with its op's native backend, e2e_shadow); E2E_STRICT_KERNELS=1 (passed
through) fails the run on the first call whose bound kernel runs native's code.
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


def e2e():
    case = BY_ID[os.environ["E2E_CASE"]]
    pinned = pin_to_gpu_numa_node()
    gate = StartupGate()
    gate.startup()  # held through the warm-up steps (e2e_trainer)
    if case.fake_pp_rank is not None:
        _fill_fake_pp_receives()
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
        shadow=os.environ.get("E2E_SHADOW") == "1",
    )

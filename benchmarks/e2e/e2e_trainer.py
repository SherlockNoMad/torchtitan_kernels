# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A recipe's trainer, instrumented to time each step and record its loss and grad norm.

``configure_e2e(config, ...)`` returns the recipe's config for a subclass of its
trainer class (``Trainer``, ``FluxTrainer``, ...) that writes ``e2e.json`` to
the run's folder: per step the wall time (device synchronized before and
after), the peak allocated and reserved device memory, the loss and the grad
norm (exact, as float hex), and how often each ``@kernel_override`` point ran.
"""

import collections
import dataclasses
import json
import os
import subprocess
import time
import traceback
from typing import Any

import torch
from e2e_host import WARMUP_STEPS
from torchtitan.distributed import kernel_override as _ko
from torchtitan.trainer import Trainer

_GIB = 2**30


class _CountingTable(dict):
    """kernel_override's active-kernel table, counting lookups: every call of a
    declared function looks its name up once, with or without a kernel."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.calls: collections.Counter = collections.Counter()

    def get(self, key: Any, default: Any = None) -> Any:
        self.calls[key] += 1
        return super().get(key, default)


def _gpu_uuid() -> str | None:
    try:
        u = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    except Exception:
        return None
    return u if u.startswith("GPU-") else "GPU-" + u


def _gpu_neighbors(uuid: str | None) -> tuple[int, float] | None:
    """Processes of other sessions on this GPU (count, GiB they use), or None when
    nvidia-smi can't tell: another job's kernels skew a step's time."""
    if uuid is None:
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,gpu_uuid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except Exception:
        return None
    me = os.getsid(0)
    n, mib = 0, 0.0
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 3 or parts[1] != uuid:
            continue
        try:
            ours = os.getsid(int(parts[0])) == me
        except (OSError, ValueError):
            ours = False  # not visible from here: not ours
        if not ours:
            n += 1
            mib += float(parts[2]) if parts[2].replace(".", "", 1).isdigit() else 0.0
    return n, mib / 1024


def _exact(x: Any) -> tuple[float | None, str | None]:
    if x is None:
        return None, None
    if hasattr(x, "full_tensor"):
        x = x.full_tensor()
    v = float(x.detach().double().item()) if isinstance(x, torch.Tensor) else float(x)
    return v, v.hex()


def _e2e_trainer(owner: type[Trainer]) -> type[Trainer]:
    @dataclasses.dataclass(kw_only=True, slots=True)
    class Config(owner.Config):  # pyrefly: ignore [invalid-inheritance]
        pass

    def init(self: Trainer, config: Any) -> None:
        self._e2e = {"steps": [], "error": None}
        table = _CountingTable(_ko._ACTIVE)
        _ko._ACTIVE = table  # the declared functions read the module global per call
        self._e2e_table = table
        owner.__init__(self, config)
        if os.environ.get("E2E_FILL_UNINITIALIZED") == "0":
            # Deterministic mode fills new tensors with NaN to expose reads of
            # uninitialized memory; under the fake process group every
            # collective's output is such memory.
            torch.utils.deterministic.fill_uninitialized_memory = False
        engine = self.engine
        forward_backward, optim_step = engine.forward_backward, engine.optim_step
        last: dict[str, Any] = {}

        def recording_forward_backward(**kwargs: Any) -> Any:
            result = forward_backward(**kwargs)
            last["loss"] = getattr(result, "loss", None)
            return result

        def recording_optim_step(*args: Any, **kwargs: Any) -> Any:
            grad_norm = optim_step(*args, **kwargs)
            last["grad_norm"] = grad_norm
            return grad_norm

        engine.forward_backward = recording_forward_backward
        engine.optim_step = recording_optim_step
        self._e2e_last = last

    def train_step(self: Trainer, data_iterator: Any) -> None:
        gate = type(self)._e2e_gate
        if gate is not None and len(self._e2e["steps"]) == WARMUP_STEPS:
            # warm-up over: let other runs start up between timing phases
            gate.release() if self.config.debug.deterministic else gate.timed()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        calls_before = collections.Counter(self._e2e_table.calls)
        tokens_before = self.engine.ntokens_seen
        if not hasattr(self, "_e2e_uuid"):
            self._e2e_uuid = _gpu_uuid()
        before = _gpu_neighbors(self._e2e_uuid)
        start = time.perf_counter()
        owner.train_step(self, data_iterator)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1e3
        after = _gpu_neighbors(self._e2e_uuid)
        seen = [x for x in (before, after) if x is not None]
        loss, loss_hex = _exact(self._e2e_last.get("loss"))
        grad_norm, grad_norm_hex = _exact(self._e2e_last.get("grad_norm"))
        calls = self._e2e_table.calls - calls_before
        self._e2e["steps"].append(
            {
                "step": self.engine.num_completed_steps,
                "ms": ms,
                "tokens": int(self.engine.ntokens_seen - tokens_before),
                "loss": loss,
                "loss_hex": loss_hex,
                "grad_norm": grad_norm,
                "grad_norm_hex": grad_norm_hex,
                "max_allocated_gib": torch.cuda.max_memory_allocated() / _GIB,
                "max_reserved_gib": torch.cuda.max_memory_reserved() / _GIB,
                "calls": dict(sorted(calls.items())),
                # other jobs' processes on this GPU at the step's start or end
                "gpu_neighbors": max(x[0] for x in seen) if seen else None,
                "gpu_neighbors_gib": max(x[1] for x in seen) if seen else None,
            }
        )
        _dump(self)

    def train(self: Trainer) -> None:
        try:
            owner.train(self)
        except BaseException as e:
            self._e2e["error"] = f"{type(e).__name__}: {e}"
            self._e2e["traceback"] = traceback.format_exc()
            raise
        finally:
            _dump(self)

    return type(
        f"E2E{owner.__name__}",
        (owner,),
        {
            "Config": Config,
            "__init__": init,
            "train_step": train_step,
            "train": train,
            "__module__": __name__,
        },
    )


def _dump(trainer: Trainer) -> None:
    out = dict(trainer._e2e_meta, **trainer._e2e)
    out["declared_calls"] = dict(sorted(trainer._e2e_table.calls.items()))
    path = os.path.join(trainer.config.dump_folder, "e2e.json")
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)


def configure_e2e(
    config: Trainer.Config,
    out_dir: str,
    *,
    kernels: dict[str, str],
    steps: int,
    graphs: bool,
    deterministic: bool,
    meta: dict[str, Any],
    max_num_documents: int | None = None,
    gate: Any = None,
) -> Trainer.Config:
    """Run ``config`` eagerly for ``steps`` steps with ``kernels`` active.
    ``gate`` (e2e_host.StartupGate, held exclusively since the process started)
    turns shared for the timed steps after the warm-up."""
    owner = type(config)._owner
    assert owner is not None and issubclass(owner, Trainer), owner
    trainer_cls = _e2e_trainer(owner)
    config = trainer_cls.Config(
        **{
            f.name: getattr(config, f.name)
            for f in dataclasses.fields(config)
            if f.init
        }
    )
    config.dump_folder = os.path.abspath(out_dir)
    os.makedirs(config.dump_folder, exist_ok=True)
    recipe_regions = list(config.model.local_compile.regions)
    # Native eager: no local_compile region, so the baseline is torchtitan's
    # eager code and a kernel replaces exactly its declared function.
    config.model.local_compile.regions = []
    config.training.steps = steps
    recipe_graphs = not config.training.disable_accelerator_graphs
    config.training.disable_accelerator_graphs = not graphs
    if max_num_documents is not None:
        # Accelerator graphs need fixed-shape varlen metadata: a bound on the
        # documents in one microbatch.
        config.dataloader.max_num_documents = max_num_documents
    undeclared = sorted(set(kernels) - set(_ko._DECLARED))
    kernels = {n: k for n, k in kernels.items() if n in _ko._DECLARED}
    config.override.kernels = dict(kernels)
    config.checkpointer = None
    config.validator = None
    config.debug.seed = 42
    config.debug.deterministic = deterministic
    trainer_cls._e2e_meta = None  # set per instance below

    def scalars(obj: Any) -> dict[str, Any]:
        return {
            f.name: getattr(obj, f.name)
            for f in dataclasses.fields(obj)
            if isinstance(getattr(obj, f.name), (int, float, str, bool, type(None)))
        }

    meta = dict(
        meta,
        trainer=owner.__name__,
        model_config=type(config.model).__qualname__,
        seq_len=getattr(config.model, "max_context_length", None),
        parallelism=scalars(config.parallelism),
        training=scalars(config.training),
        kernels=dict(kernels),
        undeclared_kernels=undeclared,
        steps_requested=steps,
        graphs=graphs,
        recipe_graphs=recipe_graphs,
        max_num_documents=config.dataloader.max_num_documents,
        deterministic=deterministic,
        recipe_local_compile_regions=recipe_regions,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
    )
    try:
        import triton

        meta["triton"] = triton.__version__
    except ImportError:
        pass
    trainer_cls._e2e_meta = meta
    trainer_cls._e2e_gate = gate
    return config

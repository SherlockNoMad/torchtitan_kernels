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
norm (exact, as float hex), how often each ``@kernel_override`` point ran, and
how many of those calls ran native's code instead of the bound kernel
(``e2e_fallbacks``: forward and backward, with each distinct input signature),
and the GPU's SM clock, power draw and clock-throttle reasons at the step's
start and end (nvidia-smi, outside the timed window). The run records the GPU
it ran on (UUID and ``CUDA_VISIBLE_DEVICES`` index): the same work runs at
different speeds on different GPUs of a power-capped host, so timings compare
only on one GPU. Deterministic runs also record a hash of each parameter's
gradient (this rank's shard) as the optimizer receives it: loss and grad norm
can match while small gradients differ (a few last bits in a [heads, width]
scale barely move the norm, and Adam's normalized update can hide them from
the next losses). With ``E2E_HASH_LAST=1`` a default-mode run hashes them once,
after its last step (``last_grad_hashes``), outside every timed step and the
profile.

``E2E_PROFILE=<n>`` (run.py's timing runs, for attribution) runs ``n`` more
steps after the timed ones with the torch profiler on, each inside
``record_function("e2e_step#<k>")``, and writes ``trace.json.gz`` for
``attribute.py``. They are recorded apart (``profiled_steps``, each flagged
``profiled``), never among the timed ``steps``, with the time they and the
trace export added (``profile_s``). torchtitan's
``kernel_override`` tags every call of a declared function ``ko::<name>``
(SherlockNoMad/torchtitan#42): profiler ranges around the call, its
activation recompute (``:rc``) and its autograd nodes' backward (``:bwd``)
when eager, and CUDA graph annotations on its captured kernels, forward and
backward, which the trace export stamps on each replayed kernel. With graphs
on the profiled step replays the graph captured in the warm-up. Annotations
need a driver with ``cudaGraphNodeGetToolsId`` (CUDA >= 13.1): without it a
run with graphs on profiles nothing and says why (``profile_skipped``).
"""

import collections
import contextlib
import dataclasses
import functools
import hashlib
import json
import os
import subprocess
import time
import traceback
from typing import Any

import e2e_fallbacks
import torch
from e2e_host import WARMUP_STEPS
from torch.cuda import graph_annotations as _graph_annotations
from torchtitan.distributed import kernel_override as _ko
from torchtitan.distributed.accelerator_graph import get_accelerator_graph_annotations
from torchtitan.trainer import Trainer

_GIB = 2**30
#: Steps profiled after the timed steps (``E2E_PROFILE``); 0: none.
PROFILE_STEPS = int(os.environ.get("E2E_PROFILE") or 0)
#: Hash each parameter's gradient after the run's last step (``E2E_HASH_LAST``),
#: for the default-mode bitwise check of a timing run.
HASH_LAST = os.environ.get("E2E_HASH_LAST") == "1"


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


#: nvml.h's clock event (throttle) reason bits, as nvidia-smi names them.
_THROTTLE_BITS = {
    0x1: "gpu_idle",
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
}


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None  # "[N/A]", "[Not Supported]"


def _parse_gpu_state(line: str) -> dict | None:
    """One line of ``--query-gpu=clocks.sm,power.draw,clocks_throttle_reasons.active``
    (csv, no header, no units): the SM clock (MHz), the board's power draw (W,
    averaged over the last second on recent GPUs) and the active throttle
    reasons by name."""
    parts = [x.strip() for x in line.split(",")]
    if len(parts) != 3:
        return None
    sm, power = _number(parts[0]), _number(parts[1])
    try:
        mask = int(parts[2], 16)
        reasons = [name for bit, name in _THROTTLE_BITS.items() if mask & bit]
        if mask & ~sum(_THROTTLE_BITS):
            reasons.append(hex(mask & ~sum(_THROTTLE_BITS)))
    except ValueError:
        reasons = None
    return {
        "sm_mhz": None if sm is None else int(sm),
        "power_w": power,
        "throttle": reasons,
    }


def _gpu_state(uuid: str | None) -> dict | None:
    """This GPU's SM clock, power draw and throttle reasons now, or None when
    nvidia-smi can't tell. A power-capped GPU lowers its clock under load,
    by how much depends on the GPU and the workload."""
    if uuid is None:
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                uuid,
                "--query-gpu=clocks.sm,power.draw,clocks_throttle_reasons.active",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except Exception:
        return None
    lines = out.strip().splitlines()
    return _parse_gpu_state(lines[0]) if lines else None


def _wait_for_free_gpu(uuid: str | None, limit_s: float, poll_s: float = 10.0) -> dict:
    """Before the timed steps, wait up to ``limit_s`` for other sessions'
    processes to leave this GPU, then go on either way. Returns how long it
    waited, how many processes it found first and whether they left (None:
    nvidia-smi couldn't tell)."""
    t0 = time.monotonic()
    first = now = _gpu_neighbors(uuid)
    while now is not None and now[0] and time.monotonic() - t0 < limit_s:
        time.sleep(min(poll_s, max(0.0, limit_s - (time.monotonic() - t0))))
        now = _gpu_neighbors(uuid)
    return {
        "s": round(time.monotonic() - t0, 1),
        "neighbors": None if first is None else first[0],
        "cleared": None if now is None else not now[0],
    }


def _exact(x: Any) -> tuple[float | None, str | None]:
    if x is None:
        return None, None
    if hasattr(x, "full_tensor"):
        x = x.full_tensor()
    v = float(x.detach().double().item()) if isinstance(x, torch.Tensor) else float(x)
    return v, v.hex()


#: Integer views of a tensor's raw bits, by element size (bytes).
_BITS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
#: Position weights of ``_bits_hash``: w = mix(i * _W_MUL + _W_ADD) | 1, in
#: int64 with wraparound (_W_MUL is the 64-bit golden ratio 0x9E3779B97F4A7C15
#: as a signed integer; _W_ADD any large odd constant).
_W_MUL = -7046029254386353131
_W_ADD = 0x632BE59BD9B4E019
#: Elements per chunk: bounds the int64 temporaries (8 bytes each, a few at
#: once) whatever the gradient's size.
_HASH_CHUNK = 1 << 26


def _bits_hash(t: torch.Tensor) -> torch.Tensor:
    """A 64-bit hash of ``t``'s raw bits, computed on its device: the sum over
    elements of x_i * w_i mod 2**64, x_i the i-th element's bits as a signed
    integer and w_i an odd weight mixed from i. Integer sums wrap and commute,
    so no reduction order changes it. Flipping bit k of element i changes it
    by +-2**k * w_i, never 0 mod 2**64 as w_i is odd; swapping two different
    elements changes it by (x_j - x_i)(w_i - w_j), 0 only by a ~2**-64
    accident."""
    x = t.detach().contiguous().reshape(-1).view(_BITS[t.element_size()])
    h = torch.zeros((), dtype=torch.int64, device=t.device)
    for start in range(0, x.numel(), _HASH_CHUNK):
        c = x[start : start + _HASH_CHUNK].to(torch.int64)
        w = torch.arange(start, start + c.numel(), dtype=torch.int64, device=t.device)
        w = w * _W_MUL + _W_ADD
        w = (w ^ (w >> 31)) * _W_MUL
        h += (c * (w | 1)).sum()
    return h


def _grad_hashes(model_parts: list[torch.nn.Module]) -> dict[str, str | None]:
    """Each parameter's gradient (this rank's local shard), hashed bit for bit
    on the device (``_bits_hash``, with its dtype and shape); None for a
    parameter without one. One copy to the host for all of them. Keys are
    parameter names, prefixed by the model part's index when this rank holds
    several."""
    out: dict[str, str | None] = {}
    todo: list[tuple[str, str, torch.Tensor]] = []
    for i, part in enumerate(model_parts):
        prefix = f"{i}." if len(model_parts) > 1 else ""
        for name, p in part.named_parameters():
            g = p.grad
            out[prefix + name] = None
            if g is None:
                continue
            if hasattr(g, "to_local"):
                g = g.to_local()
            todo.append((prefix + name, f"{g.dtype}{tuple(g.shape)}", _bits_hash(g)))
    if todo:
        device = todo[0][2].device
        bits = torch.stack([h.to(device) for _, _, h in todo]).tolist()
        for (key, meta, _), v in zip(todo, bits):
            out[key] = hashlib.blake2b(
                f"{meta}:{v}".encode(), digest_size=8
            ).hexdigest()
    return out


def _hash_forward_outputs(trainer: Trainer) -> None:
    """Experiment (``E2E_FWD_HASH=1``): hash every module's tensor outputs in
    the first step's forward (not activation recompute), in call order, into
    ``fwd_hashes`` ([module, hash]): two runs' first differing entry names
    the module whose forward first computed other bits."""
    trainer._e2e_fwd_hashes = []

    def hook(module, args, output, name):
        todo = trainer._e2e_fwd_hashes
        if todo is None or torch._C._current_graph_task_id() != -1:
            return
        for i, t in enumerate(torch.utils._pytree.tree_leaves(output)):
            if isinstance(t, torch.Tensor) and t.numel():
                t = t.to_local() if hasattr(t, "to_local") else t
                todo.append((f"{name}#{i}", _bits_hash(t)))

    for k, part in enumerate(trainer.engine.model_parts):
        for name, module in part.named_modules():
            module.register_forward_hook(
                functools.partial(hook, name=f"{k}:{name}" if name else f"{k}:<root>")
            )


def _e2e_trainer(owner: type[Trainer]) -> type[Trainer]:
    @dataclasses.dataclass(kw_only=True, slots=True)
    class Config(owner.Config):  # pyrefly: ignore [invalid-inheritance]
        pass

    def init(self: Trainer, config: Any) -> None:
        # The GPU this run lands on: its index as the GPU picker (or run.py's
        # lane) set it, its UUID once CUDA runs (the first step).
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        self._e2e = {
            "steps": [],
            "profiled_steps": [],
            "error": None,
            "gpu_index": visible.split(",")[0].strip() if visible else None,
            "gpu_uuid": None,
        }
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

        # Deterministic runs, and default-mode runs with E2E_HASH_PRECLIP=1
        # (experiments), hash each step's gradients before clipping: hashes
        # after clipping all differ once the grad norm does.
        hash_grads = bool(config.debug.deterministic) or (
            os.environ.get("E2E_HASH_PRECLIP") == "1"
        )

        def recording_optim_step(*args: Any, **kwargs: Any) -> Any:
            if hash_grads:  # before the step clips and consumes them
                last["grad_hashes"] = _grad_hashes(engine.model_parts)
            grad_norm = optim_step(*args, **kwargs)
            last["grad_norm"] = grad_norm
            return grad_norm

        engine.forward_backward = recording_forward_backward
        if os.environ.get("E2E_FWD_HASH") == "1":
            _hash_forward_outputs(self)
        engine.optim_step = recording_optim_step
        self._e2e_last = last

    def train_step(self: Trainer, data_iterator: Any) -> None:
        if not hasattr(self, "_e2e_uuid"):
            self._e2e_uuid = _gpu_uuid()
            self._e2e["gpu_uuid"] = self._e2e_uuid
        n_done = len(self._e2e["steps"])
        timed = type(self)._e2e_meta["steps_requested"]
        profiled = n_done == timed  # the timed steps are done
        gate = type(self)._e2e_gate
        if n_done == WARMUP_STEPS:
            # Warm-up over. Leave the startup side of the gate, so other runs
            # can start up meanwhile; a timing run then waits (bounded) for
            # other sessions' processes to leave its GPU, and enters the timed
            # side: exclusive with graphs off, nothing with graphs on.
            if gate is not None:
                gate.release()
            if not self.config.debug.deterministic:
                wait = _wait_for_free_gpu(self._e2e_uuid, type(self)._e2e_gpu_wait_s)
                self._e2e["gpu_wait_s"] = wait["s"]
                self._e2e["gpu_wait_neighbors"] = wait["neighbors"]
                self._e2e["gpu_wait_cleared"] = wait["cleared"]
                if gate is not None:
                    gate.timed(not self.config.training.disable_accelerator_graphs)
        if profiled and not hasattr(self, "_e2e_prof"):
            # Back to the startup side: the profiled steps and the trace
            # export load the host as a startup does.
            if gate is not None:
                gate.release()
                gate.startup()
            self._e2e_profile_t0 = time.perf_counter()
            self._e2e_prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            self._e2e_prof.start()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        calls_before = collections.Counter(self._e2e_table.calls)
        fallbacks = type(self)._e2e_fallbacks
        fallbacks.step = self.engine.num_completed_steps + 1
        native_before = collections.Counter(fallbacks.native)
        backward_before = collections.Counter(fallbacks.backward)
        tokens_before = self.engine.ntokens_seen
        # nvidia-smi outside the timed window: the GPU state is sampled
        # nearest the step's start and end.
        before = _gpu_neighbors(self._e2e_uuid)
        state_before = _gpu_state(self._e2e_uuid)
        start = time.perf_counter()
        prof_done = len(self._e2e["profiled_steps"])
        with (
            torch.profiler.record_function(f"e2e_step#{prof_done + 1}")
            if profiled
            else contextlib.nullcontext()
        ):
            owner.train_step(self, data_iterator)
        torch.cuda.synchronize()  # outside the range: not the step's host sync
        ms = (time.perf_counter() - start) * 1e3
        state_after = _gpu_state(self._e2e_uuid)
        after = _gpu_neighbors(self._e2e_uuid)
        seen = [x for x in (before, after) if x is not None]
        states = (state_before or {}, state_after or {})
        reasons = [st["throttle"] for st in states if st.get("throttle") is not None]
        loss, loss_hex = _exact(self._e2e_last.get("loss"))
        grad_norm, grad_norm_hex = _exact(self._e2e_last.get("grad_norm"))
        calls = self._e2e_table.calls - calls_before
        native_calls = fallbacks.native - native_before
        backward_calls = fallbacks.backward - backward_before
        self._e2e["profiled_steps" if profiled else "steps"].append(
            {
                "step": self.engine.num_completed_steps,
                "profiled": profiled,
                "ms": ms,
                "tokens": int(self.engine.ntokens_seen - tokens_before),
                "loss": loss,
                "loss_hex": loss_hex,
                "grad_norm": grad_norm,
                "grad_norm_hex": grad_norm_hex,
                "grad_hashes": self._e2e_last.pop("grad_hashes", None),
                "max_allocated_gib": torch.cuda.max_memory_allocated() / _GIB,
                "max_reserved_gib": torch.cuda.max_memory_reserved() / _GIB,
                "calls": dict(sorted(calls.items())),
                # of those calls, the ones whose bound kernel ran native's
                # code: the forward (covers fallback), the backward
                "fallbacks": dict(sorted(native_calls.items())),
                "backward_fallbacks": dict(sorted(backward_calls.items())),
                # other jobs' processes on this GPU at the step's start or end
                "gpu_neighbors": max(x[0] for x in seen) if seen else None,
                "gpu_neighbors_gib": max(x[1] for x in seen) if seen else None,
                # the GPU at the step's start and end (None: no reading)
                "sm_clock_mhz": [st.get("sm_mhz") for st in states],
                "power_w": [st.get("power_w") for st in states],
                "throttle_reasons": (
                    sorted(set().union(*reasons)) if reasons else None
                ),
            }
        )
        if profiled and prof_done + 1 == type(self)._e2e_meta["profile_steps"]:
            self._e2e_prof.stop()
            try:
                self._e2e_prof.export_chrome_trace(
                    os.path.join(self.config.dump_folder, "trace.json.gz"),
                    # the ko::<name> annotation of each replayed kernel
                    cuda_graph_annotations=get_accelerator_graph_annotations() or None,
                )
            except Exception as e:  # the timed steps stand; attribution has no trace
                self._e2e["profile_error"] = f"{type(e).__name__}: {e}"
            self._e2e["profile_s"] = time.perf_counter() - self._e2e_profile_t0
        if getattr(self, "_e2e_fwd_hashes", None) is not None:
            todo, self._e2e_fwd_hashes = self._e2e_fwd_hashes, None  # step 1 only
            values = torch.stack([h for _, h in todo]).tolist() if todo else []
            self._e2e["fwd_hashes"] = [[n, v] for (n, _), v in zip(todo, values)]
        if HASH_LAST and self.engine.num_completed_steps == self.config.training.steps:
            # The gradients the last step left (after clipping), hashed after
            # its timing and its profile: the hash kernels and the copy (a
            # sync) would show in either. The next step's forward_backward
            # zeroes them.
            t0 = time.perf_counter()
            self._e2e["last_grad_hashes"] = _grad_hashes(self.engine.model_parts)
            self._e2e["last_grad_hashes_step"] = self.engine.num_completed_steps
            self._e2e["last_grad_hashes_s"] = time.perf_counter() - t0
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
    out["fallback_signatures"] = trainer._e2e_fallbacks.signatures()
    path = os.path.join(trainer.config.dump_folder, "e2e.json")
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)


def _clean_step(config: Any, steps: int) -> dict[str, Any]:
    """Turn off what the recipe adds to a step: its profiler (traces, memory
    snapshots, kernel spans; a torch profiler object left alive slows every
    step, even between traces) and metrics logging after step 1 (a recipe
    may log every step). Returns what it changed, for the run's metadata."""
    profiler = getattr(config, "profiler", None)
    off = []
    for name in ("trace", "memory_snapshot", "kernel_spans"):
        if getattr(profiler, name, None) is not None:
            off.append(name)
            setattr(profiler, name, None)
    recipe_log_freq = config.metrics.log_freq
    # torchtitan logs at step 1 and at every log_freq-th step: none after 1.
    config.metrics.log_freq = steps + 1
    return {
        "profiler_off": off,  # the recipe's profiler tools these runs turn off
        "recipe_log_freq": recipe_log_freq,
        "log_freq": config.metrics.log_freq,
    }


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
    strict_kernels: bool = False,
    gpu_wait_s: float = 600.0,
) -> Trainer.Config:
    """Run ``config`` eagerly for ``steps`` steps with ``kernels`` active.
    ``gate`` (e2e_host.StartupGate, held on its startup side since the process
    started) turns to its timed side after the warm-up. ``strict_kernels``:
    raise on the first call whose bound kernel runs native's code.
    ``gpu_wait_s``: how long a timing run waits, before its timed steps, for
    other sessions' processes to leave its GPU. The step is torchtitan's
    step and nothing else (``_clean_step``)."""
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
    profile_steps, profile_skipped = PROFILE_STEPS, None
    if profile_steps and graphs and not _graph_annotations.is_available():
        # A replayed kernel would carry no tag.
        profile_steps, profile_skipped = 0, (
            "no CUDA graph annotations (cudaGraphNodeGetToolsId, CUDA >= 13.1): "
            "set E2E_LD_LIBRARY_PATH to a CUDA >= 13.1 compat driver"
        )
    config.training.steps = steps + profile_steps
    recipe_graphs = not config.training.disable_accelerator_graphs
    config.training.disable_accelerator_graphs = not graphs
    if max_num_documents is not None:
        # Accelerator graphs need fixed-shape varlen metadata: a bound on the
        # documents in one microbatch.
        config.dataloader.max_num_documents = max_num_documents
    undeclared = sorted(set(kernels) - set(_ko._DECLARED))
    kernels = {n: k for n, k in kernels.items() if n in _ko._DECLARED}
    config.override.kernels = dict(kernels)
    fallbacks = e2e_fallbacks.install(kernels, strict=strict_kernels)
    config.checkpointer = None
    config.validator = None
    clean_step = _clean_step(config, steps + profile_steps)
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
        strict_kernels=strict_kernels,
        fallback_hooks={
            "native": sorted(fallbacks.hooked),
            "backward": sorted(fallbacks.backward_hooked),
            "unhooked": dict(sorted(fallbacks.unhooked.items())),
        },
        steps_requested=steps,
        graphs=graphs,
        recipe_graphs=recipe_graphs,
        max_num_documents=config.dataloader.max_num_documents,
        deterministic=deterministic,
        profile_steps=profile_steps,
        profile_skipped=profile_skipped,
        recipe_local_compile_regions=recipe_regions,
        **clean_step,
        gpu_wait_limit_s=gpu_wait_s,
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
    trainer_cls._e2e_gpu_wait_s = gpu_wait_s
    trainer_cls._e2e_fallbacks = fallbacks
    return config

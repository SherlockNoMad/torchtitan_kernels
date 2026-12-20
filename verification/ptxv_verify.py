# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Verify an op's backends with ptxv (prototype). See verification/README.md.

    python verification/ptxv_verify.py OP [OP ...] [--backend B]
        [--tokens N ...] [--model NAME | --all-models | --case I]
        [--backward] [--no-compare] [--json FILE]

For each op and each non-native backend (or ``--backend``):

1. builds the op's inputs from its test contract (``tests/test_<op>.py``): a
   model's dims (``MODEL_DIMS``: the first model, ``--model`` or
   ``--all-models``) at each of ``--tokens`` (default 16), or the test's
   ``CASES[--case]``;
2. captures, on the same tensors, the native reference and the backend: the
   forward, and with ``--backward`` the gradients too;
3. checks each of the backend's kernels with ``ptxv check``: the execution
   verdict over the schedules the hardware may pick (data races, deadlocks,
   hangs, barrier/TMA/TMEM misuse), whether it covers every schedule, and
   whether ptxv's simulator reproduces the captured GPU output bitwise;
4. compares the backend with native, one output at a time, with
   ``ptxv compare``: proven bitwise for every input of that shape (L0), proven
   within a bound (L1, L2), or not proven, with ptxv's reasons.

Every verdict holds for the captured shapes and inputs only, and ptxv itself
warns that a clean verdict is not a proof (its README).
"""

import ptxv  # noqa: I001 -- ptxv's capture must load before the first CUDA work

import argparse
import gc
import importlib
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from contract import as_tuple, OpContract  # noqa: E402

import records  # noqa: E402  (verification/, next to this script)

# Names capture_call gives the outputs of the captured function (out, out0, ...).
# Listed as write-only so each starts as zeros: the caching allocator's stale
# bytes would differ between the native and backend captures.
_OUTPUT_NAMES = ("out",) + tuple(f"out{i}" for i in range(64))


@dataclass
class KernelResult:
    """``ptxv check`` of one kernel launch shape."""

    name: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    classes: list[str]
    gb300_classes: list[str] | None
    clean: bool
    certified: bool
    complete: bool
    sim_equals_gpu: bool | None
    states: int | None
    findings: list[str]
    seconds: float
    gb300_findings: list[str] | None = None


@dataclass
class OutputResult:
    """``ptxv compare`` of one output against native."""

    output: str
    level: str
    proven: bool
    headline: str
    blockers: list[str]
    seconds: float


@dataclass
class PassResult:
    """One pass (forward or backward) of one backend."""

    op: str
    backend: str
    pass_: str
    case: str
    native_kernels: list[str]
    kernels: list[KernelResult] = field(default_factory=list)
    outputs: list[OutputResult] = field(default_factory=list)
    error: str | None = None

    @property
    def checked(self) -> list[KernelResult]:
        """The kernels' verdicts; a kernel ptxv couldn't take alone counts as
        covered by the check of every launch together, when that ran."""
        together = any(k.name.startswith("<") for k in self.kernels)
        return [k for k in self.kernels if not (together and k.classes == ["error"])]

    @property
    def execution_clean(self) -> bool:
        return bool(self.checked) and all(k.clean for k in self.checked)

    @property
    def all_schedules(self) -> bool:
        return bool(self.checked) and all(
            k.certified or k.complete for k in self.checked
        )

    @property
    def sim_equals_gpu(self) -> bool:
        # With the launches checked together, that case holds the region's
        # outputs: a kernel alone may leave part of an output to a later
        # kernel, and its case then compares bytes it never writes.
        together = [k for k in self.kernels if k.name.startswith("<")]
        rows = together or self.checked
        return bool(rows) and all(k.sim_equals_gpu is not False for k in rows)

    @property
    def equivalence(self) -> str:
        """The weakest level over the outputs, e.g. "L0" (all bitwise)."""
        if not self.outputs:
            return "-"
        levels = [o.level if o.proven else "unproven" for o in self.outputs]
        order = ["L0", "L0~0", "L1", "L2", "L3", "unproven"]
        return max(levels, key=lambda lv: order.index(lv) if lv in order else 99)


def _contract(op_name: str) -> OpContract:
    module = importlib.import_module(f"test_{op_name}")
    classes = [
        v
        for v in vars(module).values()
        if isinstance(v, type) and issubclass(v, OpContract) and v is not OpContract
    ]
    if len(classes) != 1:
        raise ValueError(f"test_{op_name} defines {len(classes)} OpContract tests")
    return classes[0]()


def _cases(test, op_module, args):
    """(case, label) pairs to verify: CASES[--case], else each model's distinct
    case (--all-models; default: the first model, or --model) at each of
    --tokens."""
    if args.case is not None:
        return [(test.CASES[args.case], f"CASES[{args.case}]")]
    dims = op_module.MODEL_DIMS
    models = list(dims) if args.all_models else [args.model or next(iter(dims))]
    cases: dict[str, tuple[object, str]] = {}
    for tokens in args.tokens:
        for model in models:
            case = test.model_case(model, dims[model], tokens)
            cases.setdefault(repr(case), (case, f"{model} @ {tokens} tokens"))
    return list(cases.values())


def _short(name: str, n: int = 70) -> str:
    return name if len(name) <= n else name[: n - 3] + "..."


def _gb300_classes(v) -> list[str] | None:
    """The verdict with GB300's measured behavior assumed (ptxv's two-level
    verdict): present when the strict PTX-contract verdict isn't clean."""
    rows = v.json.get("rows") or [{}]
    two_level = rows[0].get("two_level") or {}
    classes = two_level.get("sass_classes")
    return list(classes) if classes is not None else None


class _Region:
    """Every launch of a captured region, checked as one case."""

    def __init__(self, group) -> None:
        self.group = group
        self.name = f"<{len(group.launches)} launches together>"
        self.grid = self.block = (0, 0, 0)

    def check(self, **kw):
        return self.group.check(**kw)


def _check_all(kernels, max_states: int) -> list[KernelResult]:
    """``ptxv check`` of every kernel, run concurrently on the session's
    workers (each check is one single-threaded deterministic run, mostly). A
    kernel ptxv can't take (e.g. a launch that leaves every buffer unchanged
    has no output to check) gets an ``error`` row instead."""
    return _collect(_submit(kernels, max_states))


def _submit(kernels, max_states: int, timeout: float | None = None) -> list:
    """Start ``ptxv check`` of each kernel; ``_collect`` waits for them.
    ``timeout``: seconds each check may run (from its start) before it's
    stopped and reported as an error."""
    t0 = time.time()
    extra = {} if timeout is None else {"timeout": timeout}
    jobs = []
    for k in kernels:
        try:
            jobs.append((k, k.check(max_states=max_states, wait=False, **extra), t0))
        except Exception as e:
            jobs.append((k, e, t0))
    return jobs


def _collect(jobs) -> list[KernelResult]:
    results = []
    for k, job, t0 in jobs:
        try:
            if isinstance(job, Exception):
                raise job
            results.append(_result(k, job.result(), t0))
        except Exception as e:
            results.append(_error_result(k, e, t0, getattr(job, "log", None)))
    return results


def _ptxv_error(log) -> str | None:
    """ptxv's own error message (e.g. an instruction it can't lift), from the
    job's stderr: the parsed result only says it produced no rows."""
    lines = [str(line).rstrip() for line in log or []]
    for i, line in enumerate(lines):
        if line.startswith("Error:"):
            return " ".join(s.strip() for s in lines[i:] if s.strip())
    return None


def _error_result(kernel, e: Exception, t0: float, log=None) -> KernelResult:
    detail = _ptxv_error(log) or f"{type(e).__name__}: {e}"
    return KernelResult(
        name=kernel.name,
        grid=tuple(kernel.grid),
        block=tuple(kernel.block),
        classes=["error"],
        gb300_classes=None,
        clean=False,
        certified=False,
        complete=False,
        sim_equals_gpu=None,
        states=None,
        findings=[f"error: {detail}"],
        seconds=time.time() - t0,
    )


def _result(kernel, v, t0: float) -> KernelResult:
    findings = [f"{f.kind}: {f.msg}" for f in (v.findings or []) if f.kind != "note"]
    return KernelResult(
        name=kernel.name,
        grid=tuple(kernel.grid),
        block=tuple(kernel.block),
        classes=list(v.classes),
        gb300_classes=_gb300_classes(v),
        clean=bool(v.clean),
        certified=bool(v.certified),
        complete=bool(v.complete),
        sim_equals_gpu=v.sim_equals_gpu,
        states=v.states,
        findings=findings,
        seconds=time.time() - t0,
        gb300_findings=_gb300_findings(v),
    )


def _gb300_findings(v) -> list[str] | None:
    """The GB300 profile's findings (with ``_gb300_classes``), notes dropped."""
    rows = v.json.get("rows") or [{}]
    found = (rows[0].get("two_level") or {}).get("sass_findings")
    if found is None:
        return None
    return [f"{f['kind']}: {f['msg']}" for f in found if f.get("kind") != "note"]


class _OneOutput:
    """A captured group written as a case whose first output is the one
    ``ptxv compare`` checks (the others stay outputs, not inputs), with the
    candidate's buffers renamed to the reference's (``ptxv compare`` pairs
    buffers by name)."""

    def __init__(
        self, group, outputs: list[str], rename: dict[str, str] | None
    ) -> None:
        self.group, self.outputs, self.rename = group, outputs, rename

    def case_dir(self):
        return self.group.case(outputs=self.outputs, rename=self.rename).path


def _rename(ref, cand) -> dict[str, str]:
    """Candidate buffer -> reference name, for inputs holding the same bytes
    (``ptxv compare`` pairs buffers by name). Outputs keep their names: both
    sides return them in the same order (out0, out1, ...). Every other
    candidate buffer whose name the reference also uses (a workspace W0 on
    both sides, say) moves aside: same-named buffers would be paired."""
    rc, cc = ref.case(), cand.case()
    ref_inputs = {n: a for n, a in rc.inputs().items() if n not in rc.outputs}
    rename: dict[str, str] = {}
    matched, used = set(), set()  # candidate names, reference names
    for n, a in cc.inputs().items():
        if n in cc.outputs:
            continue
        for m, b in ref_inputs.items():
            if m in used:
                continue
            if a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes():
                if m != n:
                    rename[n] = m
                matched.add(n)
                used.add(m)
                break
    taken = set(rename.values()) | {b["name"] for b in rc.buffers}
    for buf in cc.buffers:
        name = buf["name"]
        if name in rename or name in matched or name in _OUTPUT_NAMES:
            continue
        if name in taken:
            rename[name] = name + "_cand"
    return rename


def _blockers(eq) -> list[str]:
    # ptxv's notes (e.g. "bytes nothing writes are undefined" for an output
    # allocated inside the region) aren't reasons a proof failed
    return [
        b
        for b in eq.blockers or []
        if "note finding" not in b
        and not b.startswith(("reference: note", "candidate: note"))
    ]


def _compare(ref, cand, max_states: int, timeout: float) -> list[OutputResult]:
    rename = _rename(ref, cand)
    ref_outputs = ref.case().outputs
    cand_outputs = cand.case().outputs
    results = []
    for name in ref_outputs:
        cand_name = next((k for k, v in rename.items() if v == name), name)
        if cand_name not in cand_outputs or not name.startswith("out"):
            continue  # native workspaces (W0, ...) aren't the op's outputs
        ref_rest = [n for n in ref_outputs if n != name]
        # the case's names, after the renaming
        cand_rest = [rename.get(n, n) for n in cand_outputs if n != cand_name]
        t0 = time.time()
        job = None
        try:
            job = ptxv.compare(
                _OneOutput(ref, [name, *ref_rest], None),
                _OneOutput(cand, [name, *cand_rest], rename or None),
                align=False,
                max_states=max_states,
                wait=False,
            )
            eq = job.result(timeout=timeout)
        except Exception as e:  # a timeout, or a case ptxv refuses
            if job is not None:
                job.cancel()  # stops the ptxv process
            results.append(
                OutputResult(
                    name,
                    "error",
                    False,
                    f"{type(e).__name__}: {e}",
                    [],
                    time.time() - t0,
                )
            )
            continue
        results.append(
            OutputResult(
                output=name,
                level=str(eq.level),
                proven=bool(eq.proven),
                headline=eq.headline,
                blockers=_blockers(eq),
                seconds=time.time() - t0,
            )
        )
    return results


def _named_tensors(primals) -> dict[str, torch.Tensor]:
    """Capture names for the primals' tensors: ``in{i}`` for a tensor primal,
    ``in{i}_{j}`` for the tensors of a list primal. Other primals (ints,
    shapes) pass through unnamed."""
    named = {}
    for i, p in enumerate(primals):
        if isinstance(p, torch.Tensor):
            named[f"in{i}"] = p
        elif isinstance(p, (list, tuple)):
            for j, q in enumerate(p):
                if isinstance(q, torch.Tensor):
                    named[f"in{i}_{j}"] = q
    return named


def _rebuild(primals, kw):
    """The primals, with each named tensor replaced by ``kw``'s."""
    args = []
    for i, p in enumerate(primals):
        if isinstance(p, torch.Tensor):
            args.append(kw[f"in{i}"])
        elif isinstance(p, (list, tuple)):
            args.append(type(p)(kw.get(f"in{i}_{j}", q) for j, q in enumerate(p)))
        else:
            args.append(p)
    return args


def _leaf(p):
    """A fresh autograd leaf for a primal (and the tensors of a list primal)."""
    if isinstance(p, torch.Tensor):
        return p.detach().requires_grad_(p.requires_grad)
    if isinstance(p, (list, tuple)):
        return type(p)(_leaf(q) for q in p)
    return p


def _call(test, backend, args, scalars):
    if backend == "native":
        return test.NATIVE(*args, **scalars)
    return test.OP(*args, backend=backend, **scalars)


class _KeepAlive(TorchDispatchMode):
    """Holds every tensor the ops return until the captured call ends.

    Otherwise the caching allocator hands a freed temporary's memory to a
    later tensor of the same call, and ptxv merges that block with every
    tensor that lived in it into one untyped buffer (which can't be paired
    with the other side's output), or sees a fill of the reused memory
    between two launches as a change no case can express (MISS 173)."""

    def __init__(self) -> None:
        super().__init__()
        self.kept: list = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.kept.append(out)
        return out


class _Raw:
    """A device byte range, for torch.as_tensor."""

    def __init__(self, address: int, size: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (address, False),
            "version": 3,
        }


def _release_cached_memory() -> None:
    """Returns the caching allocator's free segments to CUDA.

    ptxv snapshots whole CUDA allocations and skips those over its 1G
    ``max_alloc``. A small case's tensors carved out of a large segment that
    an earlier case left in the cache are then not snapshotted, and the
    kernels' writes to them go unseen ("no output")."""
    gc.collect()  # the earlier case's tensors that reference cycles still hold
    torch.cuda.empty_cache()


def _zero_free_memory() -> None:
    """Zeroes the caching allocator's free blocks before a capture.

    The captured call's new tensors come out of these blocks, and ptxv
    starts a write-only output as zeros. An output's buffer can be larger
    than what the kernels write (the rest of its allocator block, or rows
    an op leaves unset), and those bytes then hold zeros on the GPU too, so
    the simulation can match it."""
    torch.cuda.synchronize()
    for segment in torch.cuda.memory_snapshot():
        for block in segment["blocks"]:
            if block["state"] == "inactive":
                raw = _Raw(block["address"], block["size"])
                torch.as_tensor(raw, device="cuda").zero_()
    torch.cuda.synchronize()


def _capture_forward(test, primals, scalars, backend, write_only=_OUTPUT_NAMES):
    _release_cached_memory()
    inputs = {n: t.detach() for n, t in _named_tensors(primals).items()}

    def fn(**kw):
        with _KeepAlive():
            return _call(test, backend, _rebuild(primals, kw), scalars)

    with torch.no_grad():
        # Warm up here (compiles, autotunes), restoring inputs an op updates,
        # so the zeroed free memory is what the captured call allocates from.
        saved = {n: t.clone() for n, t in inputs.items()}
        fn(**inputs)
        for n, t in inputs.items():
            t.copy_(saved[n])
        del saved
        _zero_free_memory()
        return ptxv.capture_call(fn, inputs, warmup=False, write_only=write_only)


def _capture_backward(
    test, primals, tangents, scalars, backend, write_only=_OUTPUT_NAMES
):
    _release_cached_memory()
    primals = [_leaf(p) for p in primals]
    named = _named_tensors(primals)
    outs = as_tuple(_call(test, backend, primals, scalars))
    pairs = [(o, t) for o, t in zip(outs, tangents) if t is not None]
    wrt = [t for t in named.values() if t.requires_grad]
    inputs = {n: t.detach() for n, t in named.items()}
    inputs.update({f"grad_out{i}": t for i, (_, t) in enumerate(pairs)})

    def fn(**_):
        with _KeepAlive():
            return torch.autograd.grad(
                [o for o, _ in pairs],
                wrt,
                [t for _, t in pairs],
                retain_graph=True,
                allow_unused=True,
            )

    # Warm up here: capture_call's warm-up restores its inputs with copy_,
    # which would bump the version of tensors autograd saved.
    fn()
    _zero_free_memory()
    return ptxv.capture_call(fn, inputs, warmup=False, write_only=write_only)


def verify_op(op_name, args) -> list[PassResult]:
    op_module = importlib.import_module(f"torchtitan_kernels.interfaces.{op_name}")
    test = _contract(op_name)
    results = []
    for case, label in _cases(test, op_module, args):
        results += _verify_case(op_name, op_module, test, case, label, args)
    return results


def _check_together(cand, kernels) -> bool:
    """Whether to also check the backend's launches together, as one case.

    A kernel checked alone starts its outputs as zeros. That fails when it
    has no output of its own (it rewrites bytes a later kernel finishes), or
    when other launches write the rest of its output buffer (each slice of a
    ``cat``): its simulation then can't match the GPU's final bytes."""
    return len(cand.capture.kernels) > 1 and any(
        k.sim_equals_gpu is False
        or (k.classes == ["error"] and any("no output" in f for f in k.findings))
        for k in kernels
    )


def _verify_case(op_name, op_module, test, case, label, args) -> list[PassResult]:
    scalars = test.scalars(case)
    _release_cached_memory()
    primals, tangents = test.make_inputs(case)
    backends = [b.value for b in op_module.Backend if b.value != "native"]
    if args.backend:
        backends = [b for b in backends if b == args.backend]
    passes = ["forward"] + (["backward"] if args.backward else [])
    results = []
    for pass_ in passes:
        if pass_ == "backward" and not any(t is not None for t in tangents):
            continue
        capture = _capture_forward if pass_ == "forward" else _capture_backward
        extra = () if pass_ == "forward" else (tangents,)
        ref, ref_error = None, None
        if not args.no_compare:  # native is only needed to compare against
            try:
                ref = capture(test, primals, *extra, scalars, "native")
            except Exception as e:  # e.g. a native that only copies memory
                ref_error = f"native: {type(e).__name__}: {e}"
        for backend in backends:
            res = PassResult(
                op=op_name,
                backend=backend,
                pass_=pass_,
                case=label,
                native_kernels=(
                    [_short(k.name) for k in ref.capture.kernels]
                    if ref is not None
                    else []
                ),
            )
            try:
                cand = capture(test, primals, *extra, scalars, backend)
                res.kernels = _check_all(cand.capture.kernels, args.max_states)
                if _check_together(cand, res.kernels):
                    res.kernels += _check_all([_Region(cand)], args.max_states)
                if not args.no_compare and ref is None:
                    res.outputs = [OutputResult("-", "error", False, ref_error, [], 0)]
                elif not args.no_compare:
                    res.outputs = _compare(
                        ref, cand, args.max_states, args.compare_timeout
                    )
            except Exception as e:  # report and go on to the next backend
                res.error = f"{type(e).__name__}: {e}"
            results.append(res)
            _print(res)
    return results


# -- records: --record, --stale --------------------------------------------


def _ladder(op_name: str, backend: str, model: str) -> list[dict]:
    """The backend's launches over a ladder of token counts, from a subprocess
    (the profiler it reads them from and ptxv's capture both use CUPTI)."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "ladder.json"
        script = Path(__file__).with_name("launch_ladder.py")
        subprocess.run(
            [sys.executable, str(script), op_name, backend, model, str(out)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        return json.loads(out.read_text())


def _matches(kernel, wanted) -> bool:
    """Whether a captured kernel is one of the planned ``(name, grid, block)``
    launches. The profiler names PyTorch's kernels demangled and ptxv
    mangled, so those match on their grid and block."""
    for name, grid, block in wanted:
        if list(kernel.grid) != list(grid) or list(kernel.block) != list(block):
            continue
        if kernel.name == name or not (
            records.is_ours(name) or records.is_ours(kernel.name)
        ):
            return True
    return False


def _compact(r: PassResult, tokens: int) -> dict:
    keep = ("name", "grid", "block", "classes", "gb300_classes", "certified")
    keep += ("complete", "sim_equals_gpu", "states")
    kernels = []
    for k in r.kernels:
        d = {f: getattr(k, f) for f in keep}
        d["findings"] = [_short(f, 300) for f in k.findings[:3]]
        if k.gb300_findings is not None:
            d["gb300_findings"] = [_short(f, 300) for f in k.gb300_findings[:3]]
        kernels.append(d)
    return {
        "case": r.case,
        "pass": r.pass_,
        "tokens": tokens,
        "error": r.error,
        "kernels": kernels,
    }


def _toolchain() -> dict:
    import triton

    rev = subprocess.run(
        [ptxv._binary.find(), "--version"], capture_output=True, text=True
    ).stdout.strip()
    return {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "gpu": torch.cuda.get_device_name(),
        "ptxv": rev,
    }


def record_op(op_name: str, backend: str, args) -> dict:
    """Check the shapes ``records.plan`` picks from the backend's launch
    ladder, for each MODEL_DIMS model, and write the op's record entry."""
    op_module = importlib.import_module(f"torchtitan_kernels.interfaces.{op_name}")
    test = _contract(op_name)
    dims = op_module.MODEL_DIMS
    models, seen = [], set()
    for model in dims:  # models whose cases are equal check the same launches
        key = repr(test.model_case(model, dims[model], records.BASE_TOKENS[-1]))
        if key not in seen:
            seen.add(key)
            models.append(model)
    pending, uncovered = [], []
    for model in models:
        ladder = _ladder(op_name, backend, model)
        plans = {}
        for pass_ in ("forward", "backward"):
            checks, missed = records.plan(ladder, pass_)
            plans[pass_] = checks
            uncovered += [dict(u, case=model) for u in missed]
        for tokens in sorted({t for c in plans.values() for t in c}):
            case = test.model_case(model, dims[model], tokens)
            _release_cached_memory()
            primals, tangents = test.make_inputs(case)
            scalars = test.scalars(case)
            for pass_ in ("forward", "backward"):
                if tokens not in plans[pass_]:
                    continue
                wanted = plans[pass_][tokens]
                res = PassResult(
                    op=op_name,
                    backend=backend,
                    pass_=pass_,
                    case=f"{model} @ {tokens} tokens",
                    native_kernels=[],
                )
                try:
                    if pass_ == "forward":
                        cand = _capture_forward(test, primals, scalars, backend)
                    else:
                        cand = _capture_backward(
                            test, primals, tangents, scalars, backend
                        )
                    kernels = [
                        k
                        for k in cand.capture.kernels
                        if wanted is None or _matches(k, wanted)
                    ]
                    pending.append(
                        (
                            res,
                            tokens,
                            cand,
                            _submit(kernels, args.max_states, args.check_timeout),
                        )
                    )
                except Exception as e:
                    res.error = f"{type(e).__name__}: {e}"
                    pending.append((res, tokens, None, []))
            del primals, tangents
    done = []
    for res, tokens, cand, jobs in pending:
        res.kernels = _collect(jobs)
        if cand is not None and _check_together(cand, res.kernels):
            res.kernels += _collect(
                _submit([_Region(cand)], args.max_states, args.check_timeout)
            )
        _print(res)
        done.append(_compact(res, tokens))
    claims, reasons = records.safety(done, uncovered)
    digest, sources = records.fingerprint(op_name, backend)
    entry = {
        "fingerprint": digest,
        "sources": sources,
        "toolchain": _toolchain(),
        "checks": done,
        "uncovered": uncovered,
        "safety": claims,
        "reasons": reasons,
    }
    records.save(op_name, backend, entry)
    print(
        f"\n== {op_name} / {backend}: recorded {records.path(op_name).name}: {claims}"
    )
    return entry


def _kernel_backends(op_name: str) -> list[str]:
    module = importlib.import_module(f"torchtitan_kernels.interfaces.{op_name}")
    return [b.value for b in module.Backend if b.value != "native"]


def _all_ops() -> list[str]:
    root = Path(__file__).resolve().parents[1] / "torchtitan_kernels" / "interfaces"
    skip = {"__init__", "numerics", "safety"}
    return sorted(p.stem for p in root.glob("*.py") if p.stem not in skip)


def _yes(b: bool) -> str:
    return "yes" if b else "NO"


def _print(r: PassResult) -> None:
    print(f"\n== {r.op} / {r.backend} / {r.pass_} ({r.case})")
    if r.error:
        print(f"   error: {r.error}")
        return
    print(
        f"   execution clean: {_yes(r.execution_clean)}   every schedule: "
        f"{_yes(r.all_schedules)}   simulator = GPU: {_yes(r.sim_equals_gpu)}   "
        f"equivalence with native: {r.equivalence}"
    )
    for k in r.kernels:
        print(
            f"   kernel {_short(k.name, 48)} grid={k.grid} block={k.block}: "
            f"{','.join(k.classes)}"
            f"{' certified' if k.certified else ''}"
            f"{' sim!=GPU' if k.sim_equals_gpu is False else ''} ({k.seconds:.0f}s)"
        )
        for f in k.findings[:3]:
            print(f"      finding: {_short(f, 140)}")
    for o in r.outputs:
        print(f"   {o.output}: {_short(o.headline, 150)} ({o.seconds:.0f}s)")
        if not o.proven:
            for b in o.blockers[:3]:
                print(f"      blocker: {_short(b, 140)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("ops", nargs="*", help="interface names, e.g. shared_expert_gate")
    p.add_argument("--backend", help="one backend (default: every non-native one)")
    p.add_argument(
        "--tokens", type=int, nargs="+", default=[16], help="token counts (default 16)"
    )
    p.add_argument("--model", help="a MODEL_DIMS model (default: the first)")
    p.add_argument("--all-models", action="store_true", help="every MODEL_DIMS model")
    p.add_argument("--case", type=int, help="the test's CASES[i] instead of a model")
    p.add_argument("--backward", action="store_true", help="also the gradients")
    p.add_argument("--max-states", type=int, default=200_000)
    p.add_argument("--no-compare", action="store_true", help="only ptxv check")
    p.add_argument(
        "--compare-timeout", type=float, default=900, help="seconds per output"
    )
    p.add_argument("--workers", type=int, default=4, help="ptxv jobs at a time")
    p.add_argument("--json", type=Path, help="write every result here")
    p.add_argument(
        "--record",
        action="store_true",
        help="check the shapes records.plan picks and write verification/records/OP.json",
    )
    p.add_argument(
        "--check-timeout",
        type=float,
        default=1800,
        help="with --record: seconds per ptxv check before it counts as unchecked",
    )
    p.add_argument(
        "--stale",
        action="store_true",
        help="--record every backend whose record is missing or stale",
    )
    args = p.parse_args()

    if args.record or args.stale:
        todo = [
            (op, b)
            for op in (args.ops or _all_ops())
            for b in _kernel_backends(op)
            if (args.backend in (None, b))
            and (not args.stale or records.stale(op, b) is not None)
        ]
        print(f"recording {len(todo)} backends: {todo}")
        with ptxv.Session(mem_cap=None, workers=args.workers):
            for op_name, backend in todo:
                try:
                    record_op(op_name, backend, args)
                except Exception as e:  # report and go on to the next one
                    print(f"\n== {op_name} / {backend}: FAILED {type(e).__name__}: {e}")
        return

    rows = []
    # mem_cap=None: run ptxv directly, without its systemd-run memory scope.
    with ptxv.Session(mem_cap=None, workers=args.workers):
        for op_name in args.ops:
            for r in verify_op(op_name, args):
                d = asdict(r)
                d.update(
                    execution_clean=r.execution_clean,
                    all_schedules=r.all_schedules,
                    sim_equals_gpu=r.sim_equals_gpu,
                    equivalence=r.equivalence,
                )
                rows.append(d)
            if args.json:  # after every op, so a crash keeps what ran
                args.json.write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()

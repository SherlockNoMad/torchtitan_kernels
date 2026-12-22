# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run e2e cases: native eager vs every kernel override, and each override's gain.

    python benchmarks/e2e/run.py OUT [--cases priority|all|a,b] [--gpus 0,1,2,3] [--steps 13]

``--cases`` defaults to the priority cases (``PRIORITY_CASES``); ``all`` runs
every case.

Environment:
    E2E_TORCHTITAN  checkout of SherlockNoMad/torchtitan
                    ``kernel-override-profile-tags`` (#42: ``kernel-override-all``
                    plus kernel_override's profiling tags, which attribution
                    reads); runs from there: recipes read ./tests/assets
    E2E_PYTHON      python with torch, triton, torchao, dist_moe (default: this one)
    E2E_PYTHONPATH  extra path entries (overlays), appended
    E2E_GPU_RUN     command prefix that picks a free GPU, sets
                    CUDA_VISIBLE_DEVICES and holds the GPU while its command
                    runs (else --gpus lanes set it directly)
    E2E_STRICT_KERNELS  1: a run fails on the first call whose bound kernel
                    runs native's code (e2e_fallbacks); else each run counts
                    them
    E2E_LD_LIBRARY_PATH  prepended to LD_LIBRARY_PATH in every run: a CUDA
                    >= 13.1 compat driver, which CUDA graph annotations (the
                    profiled step's tags with graphs on) need on an older host
                    driver; every timed run of a pass then runs on it

A case runs on one GPU, in this order (each a separate process, results in
OUT/<case>/<run>/):
    1. ``native`` and ``all``: ``--steps`` steps, the first three warm-up,
       then (attribution) ``PROFILE_STEPS`` profiled steps, recorded apart
       from the timed ones, then (bitwise) a hash of the gradients the last
       step left. Accelerator (CUDA) graphs on; if native fails with them, it
       reruns with them off and records why, and the case's other runs use
       its mode. Out of memory is not such a failure: the run is run again
       with graphs on (below), since it is usually another job's memory on
       the GPU.
    2. ``only:<name>`` (that override alone) for each override the profiles
       of ``native`` and ``all`` can't attribute (attribute.py's
       ``only_runs``): with graphs off, every one in a case with a host sync,
       else those whose native kernels the host bounded; every one if a
       profile is missing. Then each ``--run``.
    3. ``all.rep2``, then ``native.rep2``: repeats of the two timing runs,
       profiled and hashed like them. native, all, ..., all, native (A/B/A)
       on one GPU: collect.py compares on one GPU only, and the two repeats
       give the case's noise floor. attribute.py then gives each override the
       ``all`` run called the device time its kernels save, from the four
       profiles (``attribution.json``).
    4. Bitwise: when ``native`` and ``native.rep2``, and ``all`` and
       ``all.rep2``, give the same loss and grad norm at every step and the
       same last gradients, bit for bit, native vs all (default mode) is the
       verdict. Else ``native-det`` and ``all-det``: deterministic mode, 4
       steps, decide (collect.py), and ``all-shadow``: 4 steps of all, each
       call of a bound kernel compared bit for bit with its op's native
       backend on the same inputs (e2e_shadow), a verdict per override that
       doesn't need native eager to reproduce. Not timed, so outside the
       A/B/A bracket.

A repeat of a run is ``<run>.rep<k>`` (k = 2, ...: the first run is ``<run>``),
in its own directory. A run set aside to run again (its GPU shared with
another job, or out of memory) is moved to ``<dir>.shared<k>``.

Each case's whole sequence holds one GPU: with ``E2E_GPU_RUN``, one picker
call runs this script for the case (``--case-worker``), which runs every run
on the GPU it got; else a ``--gpus`` lane runs the case on its GPU. The
priority cases (``PRIORITY_CASES``) go first, then the rest, each part longest
first (``--estimate``: a previous collect.py JSON; else a rough static order).
``--per-run`` schedules each run on its own instead (any free GPU per run; the
scheduling before repeats), the priority cases' runs ahead of the others'.

Existing results (``e2e.json`` with no error) are kept, so a rerun resumes.
"""

import argparse
import itertools
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import attribute  # noqa: E402
from collect import _timing, default_mode_differs  # noqa: E402
from e2e_cases import BY_ID, Case, CASES, PRIORITY_CASES  # noqa: E402

#: The documents bound tried when a recipe's varlen attention needs one for graphs.
MAX_DOCS = int(os.environ.get("E2E_MAX_DOCS_BOUND", "256"))
SHARED_RETRIES = int(os.environ.get("E2E_SHARED_RETRIES", "2"))
#: Steps a timing run profiles after its timed steps, for attribution. Every
#: run profiles the same step (same data), and attribute.py averages it over
#: the two runs of each side: with one step the two runs agreed within 1.2 ms
#: per override, 0.02 points of the step (README).
PROFILE_STEPS = 1
#: A repeat's run name: ``<run>.rep<k>``.
_REPEAT = re.compile(r"^(?P<run>.+)\.rep(?P<k>\d+)$")


def run_parts(run: str) -> tuple[str, str, int]:
    """A run name's variant (``native``, ``all``, ``only:<name>``, ...), its
    kind (``"det"``: deterministic, ``-det``; ``"shadow"``: each bound
    kernel's calls compared with native, ``-shadow``; else ``""``, a timing
    run) and its repeat (1 for the first)."""
    m = _REPEAT.match(run)
    base, rep = (m["run"], int(m["k"])) if m else (run, 1)
    for kind in ("det", "shadow"):
        if base.endswith(f"-{kind}"):
            return base.removesuffix(f"-{kind}"), kind, rep
    return base, "", rep


def run_dir(out_root: Path, case_id: str, run: str) -> Path:
    return out_root / case_id / run.replace(":", "_")


def _git(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--short=8", "HEAD"], text=True
        ).strip()
    except Exception:
        return None


def run_one(
    case_id: str,
    run: str,
    out_root: Path,
    steps: int,
    gpu: str | None,
    mode: tuple[bool, int | None] | None = None,
    timeout: int = 5400,
    picker: bool = True,
    gpu_wait_s: float = 600.0,
    profile_steps: int = 0,
    hash_last: bool = False,
) -> dict:
    """One process: case ``case_id``, run name ``run`` (variant, ``-det`` suffix
    for deterministic, ``-shadow`` for a shadow run, ``.rep<k>`` for a repeat;
    4 steps for either suffix), then ``profile_steps``
    profiled steps; ``hash_last``: then hash the gradients the last step left.
    Returns the e2e.json contents. ``picker``: run through ``E2E_GPU_RUN``
    when it is set; else on ``gpu`` (or the inherited ``CUDA_VISIBLE_DEVICES``
    when None)."""
    case = BY_ID[case_id]
    variant, kind, rep = run_parts(run)
    n_steps = 4 if kind else steps
    out = run_dir(out_root, case_id, run)
    done = out / "e2e.json"
    if done.exists():
        prev = json.loads(done.read_text())
        profiled = len(prev.get("profiled_steps") or [])
        if (
            prev.get("error") is None
            and len(prev.get("steps", [])) >= prev.get("steps_requested", 1)
            and (profiled >= profile_steps or prev.get("profile_skipped"))
        ):
            return prev
    out.mkdir(parents=True, exist_ok=True)
    tt = Path(os.environ["E2E_TORCHTITAN"]).resolve()
    py = os.environ.get("E2E_PYTHON", sys.executable)
    path = [str(HERE), str(REPO), str(tt)] + [
        p for p in os.environ.get("E2E_PYTHONPATH", "").split(":") if p
    ]
    meta = {
        "case": case_id,
        "model": case.model,
        "layout": case.layout,
        "world": case.world,
        "fake_pp_rank": case.fake_pp_rank,
        "note": case.note,
        "tier": case.tier,
        "run": run,
        "variant": variant,
        "repeat": rep,
        "torchtitan_commit": _git(tt),
        "torchtitan_kernels_commit": _git(REPO),
        "host": os.uname().nodename.split(".")[0],
    }
    # auto: graphs on; with a documents bound if graphs need one; then off.
    attempts = [(True, None)] if mode is None else [mode]
    notes: list[str] = []
    i = 0
    while i < len(attempts):
        g, max_docs = attempts[i]
        i += 1
        env = dict(
            os.environ,
            PYTHONPATH=":".join(path),
            NGPU=str(case.world),
            LOCAL_RANK="0",
            E2E_CASE=case_id,
            E2E_VARIANT=variant,
            E2E_OUT=str(out),
            E2E_STEPS=str(n_steps),
            E2E_GRAPHS="1" if g else "0",
            E2E_DETERMINISTIC="1" if kind == "det" else "0",
            E2E_SHADOW="1" if kind == "shadow" else "0",
            E2E_PROFILE=str(profile_steps) if profile_steps else "",
            E2E_HASH_LAST="1" if hash_last else "",
            E2E_META=json.dumps(meta),
            E2E_MAX_DOCS="" if max_docs is None else str(max_docs),
            E2E_GPU_WAIT_S=str(gpu_wait_s),
            PYTORCH_SKIP_CUDNN_COMPATIBILITY_CHECK="1",
        )
        if case.fake_pp_rank is not None:
            env["FAKE_PP_RANK"] = str(case.fake_pp_rank)
        if os.environ.get("E2E_LD_LIBRARY_PATH"):
            env["LD_LIBRARY_PATH"] = ":".join(
                p
                for p in (
                    os.environ["E2E_LD_LIBRARY_PATH"],
                    os.environ.get("LD_LIBRARY_PATH"),
                )
                if p
            )
        cmd = [
            py,
            "-m",
            "torchtitan.train",
            "--module",
            "e2e_entry",
            "--config",
            "e2e",
            "--comm-backend",
            "fake",
        ]
        prefix = os.environ.get("E2E_GPU_RUN", "").split() if picker else []
        if not prefix and gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        log = (
            out
            / f"run_graphs{int(g)}{'' if max_docs is None else f'_docs{max_docs}'}.log"
        )
        t0 = time.time()
        with open(log, "w") as f:
            try:
                rc = subprocess.run(
                    prefix + cmd,
                    cwd=tt,
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                ).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        res = (
            json.loads(done.read_text())
            if done.exists()
            else dict(meta, steps=[], error=None)
        )
        if rc != 0 and res.get("error") is None:
            # A crash before e2e.json exists (e.g. out of memory while building
            # the model): name an out-of-memory error, so the retry below sees it.
            tail = log.read_text(errors="replace")[-20000:]
            oom = "OutOfMemoryError" in tail or _is_oom(tail)
            res["error"] = (
                f"exit {rc}{': out of memory' if oom else ''} (see {log.name})"
            )
        res["wall_s"] = round(time.time() - t0, 1)
        res["graphs"] = g
        res["max_docs"] = max_docs
        if res.get("error") is None or _is_oom(res["error"]):
            # Out of memory falls through to run_with_retries, which runs the
            # run again in the same mode. Turning graphs off here would record
            # a shared GPU's out of memory as a case that can't use graphs,
            # and the case's other runs would follow its mode.
            break
        if mode is None and g:
            text = log.read_text(errors="replace")
            res["graphs_error"] = res["error"]
            for line in text.splitlines():
                if (
                    "Accelerator graphs require" in line
                    or "accelerator graph" in line.lower()
                    and "Error" in line
                ):
                    res["graphs_error"] = line.strip()[:400]
                    break
            notes.append(f"graphs={g} docs={max_docs}: {res['graphs_error']}")
            (out / f"graphs_error_{len(attempts)}.json").write_text(
                json.dumps(res, indent=1)
            )
            if max_docs is None and "max_num_documents is unset" in text:
                attempts.append((True, MAX_DOCS))
            else:
                attempts.append((False, None))
            done.unlink(missing_ok=True)
    if notes:
        res["graphs_fallback"] = notes
    done.write_text(json.dumps(res, indent=1))
    return res


def _is_oom(error: str | None) -> bool:
    """Whether a run's error (or log tail) is an out-of-memory error."""
    return "out of memory" in (error or "").lower()


def run_with_retries(
    case_id: str,
    run: str,
    out_root: Path,
    steps: int,
    gpu: str | None,
    mode: tuple[bool, int | None] | None,
    log,
    lane: str,
    picker: bool = True,
    gpu_wait_s: float = 600.0,
    profile_steps: int = 0,
    hash_last: bool = False,
) -> dict:
    """``run_one``, run again when the GPU was shared or the run ran out of
    memory. A timing run that shared its GPU with another job in most timed
    steps, or any run that ran out of memory (another job's memory on the
    GPU, as a case that fits otherwise), is set aside (``<dir>.shared<k>``)
    and run again, up to ``E2E_SHARED_RETRIES`` times."""
    kw = dict(
        mode=mode,
        picker=picker,
        gpu_wait_s=gpu_wait_s,
        profile_steps=profile_steps,
        hash_last=hash_last,
    )
    res = run_one(case_id, run, out_root, steps, gpu, **kw)
    for _ in range(SHARED_RETRIES):
        t = _timing(res)
        oom = _is_oom(res.get("error"))
        shared = not run_parts(run)[1] and not res.get("error") and t.get("shared_gpu")
        if not (oom or shared):
            break
        out = run_dir(out_root, case_id, run)
        k = 1
        while out.with_name(f"{out.name}.shared{k}").exists():
            k += 1
        if out.exists():
            out.rename(out.with_name(f"{out.name}.shared{k}"))
        log(
            f"{lane} retry {case_id} {run}: "
            + (
                "out of memory"
                if oom
                else f"GPU shared in {t['shared_steps']} timed steps"
            )
        )
        res = run_one(case_id, run, out_root, steps, gpu, **kw)
    log(
        f"{lane} done  {case_id} {run} graphs={res.get('graphs')} docs={res.get('max_docs')} "
        f"gpu={res.get('gpu_index')} waited={res.get('gpu_wait_s')} "
        f"err={(res.get('error') or '')[:200] or None}"
    )
    return res


def called_kernels(res: dict) -> list[str]:
    """The kernels a run called (the overrides to attribute)."""
    return sorted(
        {
            n
            for st in res.get("steps", [])
            for n, c in st.get("calls", {}).items()
            if c and n in res.get("kernels", {})
        }
    )


def only_runs(
    out_root: Path, case_id: str, called: list[str], graphs: bool, log, lane: str
) -> list[str]:
    """The case's attribution from the profiles its timing runs have so far
    (``attribution.json``): the called overrides that need a one-override run
    (attribute.py's ``only_runs``), or every one when there is no profile to
    read."""
    try:
        cmp = attribute.attribute_case(out_root / case_id, called=called, graphs=graphs)
    except Exception as e:  # no profile, or an unreadable trace
        log(f"{lane} attribution failed {case_id}: {type(e).__name__}: {e}")
        return called
    return sorted(cmp["only_runs"])


def require_profiling_tags() -> None:
    """Attribution reads the ``ko::<name>`` tags torchtitan's kernel_override
    writes (SherlockNoMad/torchtitan#42). Without them every profile
    attributes nothing, so stop before any run."""
    tt = Path(os.environ["E2E_TORCHTITAN"]).resolve()
    src = tt / "torchtitan" / "distributed" / "accelerator_graph.py"
    if "def annotate_kernels(" not in src.read_text():
        raise SystemExit(
            f"E2E_TORCHTITAN={tt} predates kernel_override's profiling tags "
            "(SherlockNoMad/torchtitan#42), which attribution needs: use a "
            "checkout with them, or pass --no-attribution"
        )


def case_sequence(
    case_id: str,
    out_root: Path,
    *,
    steps: int,
    gpu: str | None,
    log,
    lane: str,
    timing_only: bool = False,
    attribution: bool = True,
    extra_runs: tuple[str, ...] = (),
    gpu_wait_s: float = 600.0,
) -> list[str]:
    """Every run of one case, in order, on one GPU (``gpu``, or the inherited
    ``CUDA_VISIBLE_DEVICES``): native, all, only:<name> for each override the
    profiles of native and all can't attribute, the ``extra_runs``, all.rep2,
    native.rep2, then native-det, all-det and all-shadow only when the timing
    runs don't reproduce bit for bit (collect.py's ``default_mode_differs``). With
    ``attribution`` the four timing runs each profile ``PROFILE_STEPS`` steps
    after their timed ones, and attribute.py reads all four; without it, no
    profiled step and no one-override run. ``timing_only``: no bitwise check,
    so no deterministic runs. Nothing after native runs if native fails, and
    no repeat if all fails. Returns the run names in the order they ran."""
    order: list[str] = []
    profile = PROFILE_STEPS if attribution else 0
    bitwise = not timing_only

    def go(run: str, mode, timing: bool = False) -> dict:
        """``timing``: one of the four timing runs, which profile and hash."""
        order.append(run)
        log(f"{lane} start {case_id} {run}")
        return run_with_retries(
            case_id,
            run,
            out_root,
            steps,
            gpu,
            mode,
            log,
            lane,
            picker=False,
            gpu_wait_s=gpu_wait_s,
            profile_steps=profile if timing else 0,
            hash_last=bitwise and timing,
        )

    native = go("native", None, timing=True)
    if native.get("error") is not None:
        return order
    mode = (native["graphs"], native.get("max_docs"))
    kern = go("all", mode, timing=True)
    called = called_kernels(kern) if attribution and kern.get("error") is None else []
    if called:
        for name in only_runs(out_root, case_id, called, mode[0], log, lane):
            go(f"only:{name}", mode)
    for run in extra_runs:
        go(run, mode)
    if kern.get("error") is None:  # else there's nothing to compare
        go("all.rep2", mode, timing=True)
        go("native.rep2", mode, timing=True)
    if called:  # the four profiles
        only_runs(out_root, case_id, called, mode[0], log, lane)
    if bitwise:
        # The timing runs reproduce bit for bit: native vs all decides. Else
        # deterministic mode, as before.
        why = default_mode_differs([out_root / case_id], BY_ID[case_id].last_stage)
        log(
            f"{lane} bitwise {case_id}: "
            + (f"deterministic ({why})" if why else "default mode reproduces")
        )
        if why:
            go("native-det", mode)
            go("all-det", mode)
            go("all-shadow", mode)
    return order


#: Seconds a run takes besides its steps (process start, model build), for
#: the longest-first estimate from an older collect.py JSON.
_RUN_OVERHEAD_S = 60.0


def _static_size(case: Case) -> float:
    """A rough static cost of a case: its model's size (from the name, in
    billions of parameters; 30 when the name has none) per pipeline stage."""
    m = re.search(r"(\d+(?:\.\d+)?)([BT])\b", case.model)
    size = float(m[1]) * (1000 if m[2] == "T" else 1) if m else 30.0
    return size / case.pp


def estimate_s(c: dict) -> float | None:
    """A case's wall time from a collect.py JSON entry: its ``wall_s`` (the
    sum of its runs'), else from its step times (warm-up included) and run
    count; None when it has neither."""
    if c.get("wall_s"):
        return float(c["wall_s"])
    n, k = c.get("native") or {}, c.get("kernels") or {}
    sn = sum(n.get("step_ms_all") or []) / 1e3
    sk = sum(k.get("step_ms_all") or []) / 1e3 or sn
    if not sn:
        return None
    na = sum(r.get("source") != "profile" for r in c.get("attribution") or [])
    return 2 * sn + (2 + na) * sk + _RUN_OVERHEAD_S * (6 + na)


def order_cases(cases: list[str], estimate: Path | None = None) -> list[str]:
    """The priority cases first, then the rest; each part longest first, so
    the last cases to finish are short ones: by the estimate from a previous
    collect.py JSON when given (cases it doesn't know first, in static
    order), else by ``_static_size``."""
    est: dict[str, float] = {}
    if estimate is not None:
        for c in json.loads(estimate.read_text()).get("cases", []):
            e = estimate_s(c)
            if e is not None:
                est[c["case"]] = e
    rank = {c: i for i, c in enumerate(cases)}
    return sorted(
        cases,
        key=lambda c: (
            c not in PRIORITY_CASES,
            c in est,
            -est.get(c, 0.0),
            -_static_size(BY_ID[c]),
            rank[c],
        ),
    )


def _worker_args(args: argparse.Namespace, case_id: str) -> list[str]:
    """This script's arguments for one case's ``--case-worker`` process."""
    out = [str(args.out.resolve()), "--case-worker", case_id]
    out += ["--steps", str(args.steps)]
    out += ["--gpu-wait", str(args.gpu_wait)]
    if args.no_attribution:
        out.append("--no-attribution")
    if args.timing_only:
        out.append("--timing-only")
    for r in args.run:
        out += ["--run", r]
    return out


def run_case(args: argparse.Namespace, case_id: str, lane: str, log) -> None:
    """One case's sequence on one GPU: through one ``E2E_GPU_RUN`` call when
    set (the picker holds the GPU while this script runs the case), else on
    lane ``lane``'s GPU."""
    prefix = os.environ.get("E2E_GPU_RUN", "").split()
    if prefix:
        d = args.out / case_id
        d.mkdir(parents=True, exist_ok=True)
        log(f"{lane} case {case_id}")
        with open(d / "case_worker.log", "a") as f:
            rc = subprocess.run(
                prefix
                + [sys.executable, str(Path(__file__).resolve())]
                + _worker_args(args, case_id),
                stdout=f,
                stderr=subprocess.STDOUT,
            ).returncode
        log(f"{lane} case {case_id} exit {rc}")
        return
    case_sequence(
        case_id,
        args.out,
        steps=args.steps,
        gpu=lane,
        log=log,
        lane=lane,
        timing_only=args.timing_only,
        attribution=not args.no_attribution,
        extra_runs=tuple(args.run),
        gpu_wait_s=args.gpu_wait,
    )


def run_cases(args: argparse.Namespace, cases: list[str], lanes: list[str], log):
    """Every case in ``order_cases`` order, one case per lane at a time."""
    q: queue.Queue = queue.Queue()
    for c in order_cases(cases, args.estimate):
        q.put(c)

    def worker(lane: str) -> None:
        while True:
            try:
                case_id = q.get_nowait()
            except queue.Empty:
                return
            try:
                run_case(args, case_id, lane, log)
            except Exception as e:  # keep the lane going
                log(f"{lane} case {case_id} failed: {type(e).__name__}: {e}")

    threads = [threading.Thread(target=worker, args=(lane,)) for lane in lanes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def run_per_run(args: argparse.Namespace, cases: list[str], lanes: list[str], log):
    """``--per-run``: each run its own job (any free GPU through
    ``E2E_GPU_RUN``, else the next free lane); no repeats. The priority
    cases' runs go ahead of the others', each in the order submitted."""
    q: queue.PriorityQueue = queue.PriorityQueue()
    seq = itertools.count()
    mode_of: dict[str, tuple[bool, int | None]] = {}
    profile = 0 if args.no_attribution else PROFILE_STEPS

    def submit(case_id: str, run: str) -> None:
        q.put((case_id not in PRIORITY_CASES, next(seq), case_id, run))

    def worker(lane: str) -> None:
        while True:
            try:
                _, _, case_id, run = q.get(timeout=1)
            except queue.Empty:
                if q.unfinished_tasks == 0:
                    return
                continue
            log(f"{lane} start {case_id} {run}")
            mode = None if run == "native" else mode_of.get(case_id)
            res = run_with_retries(
                case_id,
                run,
                args.out,
                args.steps,
                lane,
                mode,
                log,
                lane,
                gpu_wait_s=args.gpu_wait,
                profile_steps=profile if run in ("native", "all") else 0,
            )
            if run == "native":
                if res.get("error") is None:
                    mode_of[case_id] = (res["graphs"], res.get("max_docs"))
                    for r in (
                        ("all",)
                        if args.timing_only
                        else ("all", "native-det", "all-det")
                    ):
                        submit(case_id, r)
                    for r in args.run:
                        submit(case_id, r)
            # The one-override runs the profiles of native and all leave
            # (case_sequence).
            if run == "all" and profile and res.get("error") is None:
                called = called_kernels(res)
                graphs = mode_of[case_id][0]
                for name in only_runs(args.out, case_id, called, graphs, log, lane):
                    submit(case_id, f"only:{name}")
            q.task_done()

    for c in order_cases(cases, args.estimate):
        submit(c, "native")
    threads = [threading.Thread(target=worker, args=(lane,)) for lane in lanes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--cases",
        default="priority",
        help="priority (PRIORITY_CASES, the default), all (every case), or case ids, "
        "comma-separated",
    )
    ap.add_argument(
        "--gpus",
        default="0,1,2,3",
        help="lanes: GPUs when E2E_GPU_RUN is unset, else how many cases run at once",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=13,
        help="steps per timing run: 3 warm-up, the rest timed (a margin for "
        "cases with periodic slow steps)",
    )
    ap.add_argument(
        "--no-attribution",
        action="store_true",
        help="no attribution: no profiled steps and no one-override runs",
    )
    ap.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="RUN",
        help="another run per case once native succeeds, e.g. except:moe_router_topk "
        "(every kernel but that one; repeatable)",
    )
    ap.add_argument(
        "--timing-only",
        action="store_true",
        help="a repeat pass: the timing runs only, no bitwise check",
    )
    ap.add_argument(
        "--gpu-wait",
        type=float,
        default=600.0,
        metavar="S",
        help="before its timed steps, a timing run waits up to S seconds for other "
        "sessions' processes to leave its GPU, then goes on (and records the wait)",
    )
    ap.add_argument(
        "--estimate",
        type=Path,
        default=None,
        metavar="JSON",
        help="a previous collect.py JSON: cases run longest first by its times",
    )
    ap.add_argument(
        "--per-run",
        action="store_true",
        help="schedule each run on its own (any free GPU per run), not a case per GPU",
    )
    ap.add_argument("--case-worker", metavar="CASE", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    named = {"priority": PRIORITY_CASES, "all": [c.id for c in CASES]}
    cases = (
        named[args.cases]
        if args.cases in named
        else [c for c in args.cases.split(",") if c]
    )
    worker = [args.case_worker] if args.case_worker else []
    unknown = [c for c in cases + worker if c not in BY_ID]
    assert not unknown, f"unknown cases {unknown}"
    lanes = args.gpus.split(",")
    lock = threading.Lock()

    def log(msg: str) -> None:
        with lock, open(args.out / "progress.txt", "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")

    if not args.no_attribution:
        require_profiling_tags()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.case_worker:
        # Under the GPU picker: every run on the GPU it set.
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        case_sequence(
            args.case_worker,
            args.out,
            steps=args.steps,
            gpu=None,
            log=log,
            lane=f"gpu{visible}" if visible else "gpu?",
            timing_only=args.timing_only,
            attribution=not args.no_attribution,
            extra_runs=tuple(args.run),
            gpu_wait_s=args.gpu_wait,
        )
        return
    if args.per_run:
        run_per_run(args, cases, lanes, log)
    else:
        run_cases(args, cases, lanes, log)
    log("ALL DONE")


if __name__ == "__main__":
    main()

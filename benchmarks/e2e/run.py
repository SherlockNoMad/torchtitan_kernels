# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run e2e cases: native eager vs every kernel override, plus one override at a time.

    python benchmarks/e2e/run.py OUT [--cases a,b] [--gpus 0,1,2,3] [--steps 8]

Environment:
    E2E_TORCHTITAN  checkout of SherlockNoMad/torchtitan ``kernel-override-all``
                    (runs from there: recipes read ./tests/assets)
    E2E_PYTHON      python with torch, triton, torchao, dist_moe (default: this one)
    E2E_PYTHONPATH  extra path entries (overlays), appended
    E2E_GPU_RUN     command prefix that picks a free GPU and sets
                    CUDA_VISIBLE_DEVICES (else --gpus lanes set it directly)
    E2E_STRICT_KERNELS  1: a run fails on the first call whose bound kernel
                    runs native's code (e2e_fallbacks); else each run counts
                    them

Per case, in this order (each a separate process, results in OUT/<case>/<run>/):
    1. ``native`` and ``all``: ``--steps`` timed steps. Accelerator (CUDA)
       graphs on; if the run fails with them, it reruns with them off and
       records why.
    2. ``native-det`` and ``all-det``: deterministic mode, 4 steps, for the
       bitwise check of loss and grad norm.
    3. ``only:<name>`` for each kernel the ``all`` run called: the gain one
       override brings alone.
Existing results (``e2e.json`` with no error) are kept, so a rerun resumes.
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
from collect import _timing  # noqa: E402
from e2e_cases import BY_ID, CASES  # noqa: E402

#: The documents bound tried when a recipe's varlen attention needs one for graphs.
MAX_DOCS = int(os.environ.get("E2E_MAX_DOCS_BOUND", "256"))
SHARED_RETRIES = int(os.environ.get("E2E_SHARED_RETRIES", "2"))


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
) -> dict:
    """One process: case ``case_id``, run name ``run`` (variant, ``-det`` suffix
    for deterministic). Returns the e2e.json contents."""
    case = BY_ID[case_id]
    det = run.endswith("-det")
    variant = run.removesuffix("-det")
    out = out_root / case_id / run.replace(":", "_")
    done = out / "e2e.json"
    if done.exists():
        prev = json.loads(done.read_text())
        if prev.get("error") is None and len(prev.get("steps", [])) >= prev.get(
            "steps_requested", 1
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
            E2E_STEPS=str(4 if det else steps),
            E2E_GRAPHS="1" if g else "0",
            E2E_DETERMINISTIC="1" if det else "0",
            E2E_META=json.dumps(meta),
            E2E_MAX_DOCS="" if max_docs is None else str(max_docs),
            PYTORCH_SKIP_CUDNN_COMPATIBILITY_CHECK="1",
        )
        if case.fake_pp_rank is not None:
            env["FAKE_PP_RANK"] = str(case.fake_pp_rank)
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
        prefix = os.environ.get("E2E_GPU_RUN", "").split()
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
            oom = "OutOfMemoryError" in tail or "out of memory" in tail.lower()
            res["error"] = (
                f"exit {rc}{': out of memory' if oom else ''} (see {log.name})"
            )
        res["wall_s"] = round(time.time() - t0, 1)
        res["graphs"] = g
        res["max_docs"] = max_docs
        if res.get("error") is None:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--cases", default=",".join(c.id for c in CASES))
    ap.add_argument("--gpus", default="0,1,2,3", help="lanes when E2E_GPU_RUN is unset")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--no-attribution", action="store_true")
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
        help="a repeat pass: the timing runs only, no deterministic runs "
        "(collect.py takes each timing run's fastest repeat across OUT dirs)",
    )
    args = ap.parse_args()
    cases = [c for c in args.cases.split(",") if c]
    unknown = [c for c in cases if c not in BY_ID]
    assert not unknown, f"unknown cases {unknown}"
    lanes = args.gpus.split(",")
    q: queue.Queue = queue.Queue()
    lock = threading.Lock()

    def log(msg: str) -> None:
        with lock, open(args.out / "progress.txt", "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")

    mode_of: dict[str, tuple[bool, int | None]] = {}

    def submit(case_id: str, run: str) -> None:
        q.put((case_id, run))

    def worker(lane: str) -> None:
        while True:
            try:
                case_id, run = q.get(timeout=10)
            except queue.Empty:
                if q.unfinished_tasks == 0:
                    return
                continue
            log(f"{lane} start {case_id} {run}")
            mode = None if run == "native" else mode_of.get(case_id)
            res = run_one(case_id, run, args.out, args.steps, lane, mode=mode)
            # A timing run that shared its GPU with another job in most timed
            # steps, or any run that ran out of memory (another job's memory on
            # the GPU, as a case that fits otherwise), is set aside
            # ("<run>.shared<k>") and run again.
            for _ in range(SHARED_RETRIES):
                t = _timing(res)
                oom = "out of memory" in (res.get("error") or "").lower()
                shared = (
                    not run.endswith("-det")
                    and not res.get("error")
                    and t.get("shared_gpu")
                )
                if not (oom or shared):
                    break
                out = args.out / case_id / run.replace(":", "_")
                k = 1
                while out.with_name(f"{out.name}.shared{k}").exists():
                    k += 1
                out.rename(out.with_name(f"{out.name}.shared{k}"))
                log(
                    f"{lane} retry {case_id} {run}: "
                    + (
                        "out of memory"
                        if oom
                        else f"GPU shared in {t['shared_steps']} timed steps"
                    )
                )
                res = run_one(case_id, run, args.out, args.steps, lane, mode=mode)
            log(
                f"{lane} done  {case_id} {run} graphs={res.get('graphs')} docs={res.get('max_docs')} "
                f"err={(res.get('error') or '')[:200] or None}"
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
            if run == "all" and not args.no_attribution and res.get("error") is None:
                called = sorted(
                    {
                        n
                        for st in res["steps"]
                        for n, c in st["calls"].items()
                        if c and n in res.get("kernels", {})
                    }
                )
                for name in called:
                    submit(case_id, f"only:{name}")
            q.task_done()

    args.out.mkdir(parents=True, exist_ok=True)
    for c in cases:
        submit(c, "native")
    threads = [threading.Thread(target=worker, args=(lane,)) for lane in lanes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    log("ALL DONE")


if __name__ == "__main__":
    main()

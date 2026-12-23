# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Benchmark an op's backends at its models' dims. See benchmarks/README.md.

Usage, on the GPU to measure, with torchtitan importable for the op's tests::

    python benchmarks/bench.py attn_output_gate [--tokens 4096 16384] [--csv out.csv]
    python benchmarks/bench.py --all --json run.json  # then benchmarks/dashboard/render.py run.json
    python benchmarks/bench.py --all --gpus 4 --json run.json  # the same run, split across 4 GPUs
    python benchmarks/bench.py --all --regime both --json run.json  # plus the RL generator's shapes
"""

import argparse
import csv
import dataclasses
import datetime
import gc
import importlib
import importlib.util
import json
import multiprocessing
import os
import queue
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from contract import as_tuple, OpContract  # noqa: E402

# Bigger than any current GPU's L2, zeroed before each timed replay so every
# replay reads its inputs from DRAM (_flush_l2).
_L2_FLUSH_BYTES = 512 * 2**20
# Fraction of the fastest and of the slowest replays left out of the mean.
_TRIM = 0.1
# The token counts models run at, from a short sequence to a long one.
_TOKENS = [4096, 16384, 65536, 262144]  # 4k, 16k, 64k, 256k
# The token counts an RL generator runs the same ops at, forward only
# (benchmarks/README.md, "RL generator shapes"): decode, where the token count is
# the number of sequences one generator DP rank decodes at once (16 for a
# 64k-context recipe, hundreds for a large asynchronous one), and the prefill
# chunk caps the recipes use (max_num_batched_tokens: 2048 by default, 8192).
_RL_TOKENS = [16, 64, 256, 1024, 2048, 8192]
_REGIMES = ("train", "rl", "both")


# The stream every measured function is warmed up and captured on. A
# backward's kernels run on the stream of their forward, so a backward is
# captured on the stream its forward ran on.
_STREAM: torch.cuda.Stream | None = None


def _stream() -> torch.cuda.Stream:
    global _STREAM
    if _STREAM is None:
        _STREAM = torch.cuda.Stream()
    return _STREAM


_FLUSH_BLOCK = 4096  # bytes per program of the flush kernels


@triton.jit
def _load_evict_last_kernel(buf, out, BLOCK: tl.constexpr):
    # Reads the buffer with L2's evict_last priority: lines an earlier kernel
    # loaded with evict_last (Inductor's looped reductions do, for their
    # first pass) survive plain traffic such as a zero_, but give way to
    # other evict_last lines. One value per program keeps the loads live.
    offs = tl.program_id(0) * (BLOCK // 4) + tl.arange(0, BLOCK // 4)  # int32s
    x = tl.load(buf.to(tl.pointer_type(tl.int32)) + offs, eviction_policy="evict_last")
    tl.store(out + tl.program_id(0), tl.sum(x, axis=0))


@triton.jit
def _discard_kernel(buf, out, BLOCK: tl.constexpr):
    # Drops the buffer's lines from L2 without writing them back
    # (discard.global.L2, one 128-byte line per address), so no evict_last
    # line is left over.
    lines = buf + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK // 128) * 128
    done = tl.inline_asm_elementwise(
        "discard.global.L2 [$1], 128;\n\tmov.u32 $0, 0;",
        "=r,l",
        [lines],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.store(out + tl.program_id(0), tl.sum(done, axis=0))


def _flush_l2(buf: torch.Tensor, scratch: torch.Tensor) -> None:
    """Leave nothing of earlier kernels in L2: evict_last loads over a
    buffer bigger than L2 push out every earlier evict_last line, a discard
    drops those, and zeroing the buffer pushes out the rest."""
    grid = (buf.numel() // _FLUSH_BLOCK,)
    _load_evict_last_kernel[grid](buf, scratch, BLOCK=_FLUSH_BLOCK)
    _discard_kernel[grid](buf, scratch, BLOCK=_FLUSH_BLOCK)
    buf.zero_()


def _graph(fn: Callable[[], object]) -> torch.cuda.CUDAGraph:
    """``fn`` warmed up and captured in a CUDA graph on the benchmark stream."""
    stream = _stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):  # Triton compiles, autotuners settle
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    return graph


def _flush_buffers() -> tuple[torch.Tensor, torch.Tensor]:
    """The buffer ``_flush_l2`` flushes L2 with, and its scratch output."""
    flush = torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    scratch = torch.empty(
        _L2_FLUSH_BYTES // _FLUSH_BLOCK, dtype=torch.int32, device="cuda"
    )
    return flush, scratch


def _trimmed_mean(times: list[float]) -> float:
    times = sorted(times)
    trim = int(_TRIM * len(times))
    return statistics.fmean(times[trim : len(times) - trim])


def gpu_us(fn: Callable[[], object], *, reps: int) -> float:
    """Mean GPU time of ``fn`` in microseconds over CUDA-graph replays with
    L2 flushed before each, the fastest and slowest ``_TRIM`` left out.

    A CUDA graph removes host launch overhead, so this is the kernels' time
    alone (host time is measured separately). Not the median: a launch after a
    flush takes one of a few times about 2 us apart, and the median jumps
    between them from run to run, by 20% of a 10 us kernel.
    """
    graph = _graph(fn)
    flush, scratch = _flush_buffers()
    times = []
    for _ in range(reps):
        _flush_l2(flush, scratch)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    return _trimmed_mean(times)


# What CUPTI records a call's device work as: kernels, memsets and memcopies.
_DEVICE_ACTIVITIES = ("kernel", "gpu_memset", "gpu_memcpy")


def kernel_us(fn: Callable[[], object], *, reps: int) -> float:
    """Device time of ``fn``'s kernels per call in microseconds: the durations
    CUPTI records (through ``torch.profiler``) for every kernel, memset and
    memcopy of one replay of ``fn``'s CUDA graph, summed, with L2 flushed
    before each replay as in ``gpu_us``; the mean over ``reps`` replays, the
    fastest and slowest ``_TRIM`` left out.

    It leaves out the graph launch and the gaps between kernels, which put a
    few-microsecond ``gpu_us`` on one of a few steps about 2 us apart. CUPTI
    gives every node of a graph launch the launch's correlation id, so a
    call's kernels are those correlated with a ``cudaGraphLaunch``; the
    flush's kernels and memset are launched one by one, outside any graph.
    """
    # Kineto prints two lines at each session's start and stop at its USDT
    # level (5), above its errors (4), and this opens a session per row: 6
    # silences them. Without TEARDOWN_CUPTI=1 it keeps CUPTI attached after a
    # session, which slows every later launch (host_fwd_us by 17-35% on GB300).
    os.environ.setdefault("KINETO_LOG_LEVEL", "6")
    os.environ.setdefault("TEARDOWN_CUPTI", "1")
    graph = _graph(fn)
    flush, scratch = _flush_buffers()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for _ in range(reps):
            _flush_l2(flush, scratch)
            graph.replay()
        torch.cuda.synchronize()
    events = prof.events()
    calls = {e.id: [] for e in events if e.name == "cudaGraphLaunch"}
    for e in events:
        if e.activity_type in _DEVICE_ACTIVITIES and e.id in calls:
            calls[e.id].append(e.time_range.elapsed_us())
    counts = sorted({len(durations) for durations in calls.values()})
    if len(calls) != reps or len(counts) != 1 or counts[0] == 0:
        raise RuntimeError(
            f"the profiler recorded {len(calls)} of {reps} graph launches, "
            f"with {counts} kernels each; every replay runs the same kernels "
            "(KINETO_LOG_LEVEL=0 shows the profiler's own messages)"
        )
    return _trimmed_mean([sum(durations) for durations in calls.values()])


def host_us(fn: Callable[[], object], *, calls: int, repeats: int = 5) -> float:
    """Host time per call of ``fn`` in microseconds, launches queued without
    syncs: the minimum over ``repeats`` of the mean over ``calls`` calls, with
    the garbage collector off, as ``timeit`` measures. A process's first calls
    run slow for tens of milliseconds, so it warms up for a fixed time."""
    warmup_end = time.perf_counter() + 0.2
    while time.perf_counter() < warmup_end:
        fn()
    means = []
    gc.disable()
    try:
        for _ in range(repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(calls):
                fn()
            means.append((time.perf_counter() - start) / calls * 1e6)
    finally:
        gc.enable()
    torch.cuda.synchronize()
    return min(means)


def peak_bandwidth() -> float:
    """The device's theoretical DRAM bandwidth in GB/s, the memory roofline:
    memory clock x 2 (double data rate) x bus width."""
    props = torch.cuda.get_device_properties()
    return props.memory_clock_rate * 1e3 * 2 * props.memory_bus_width / 8 / 1e9


def elementwise_bandwidth() -> float:
    """GB/s of an elementwise kernel reading and writing 1 GiB: what a
    memory-bound op can reach. (A same-dtype ``copy_`` is a device-to-device
    memcpy, about half as fast on GB300.)"""
    src = torch.empty(2**28, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    return 2 * 2**30 / gpu_us(lambda: torch.neg(src, out=dst), reps=20) / 1e3


def _backward_only(
    fn: Callable[..., object],
    primals: list[object],
    tangents: list[object],
    kwargs: dict[str, object],
) -> tuple[Callable[[], object], list[torch.Tensor]] | None:
    """A function running only the backward of ``fn(*primals)``, and the
    gradients it returns; None if nothing takes a gradient.

    Runs the forward once, on the benchmark stream; each call then runs
    ``autograd.grad`` with ``retain_graph``: the same backward every time.
    """
    leaves = [
        p.detach().requires_grad_(p.requires_grad) if isinstance(p, torch.Tensor) else p
        for p in primals
    ]
    # The inputs and tangents may still be being written on the current stream.
    _stream().wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(_stream()):
        outputs = as_tuple(fn(*leaves, **kwargs))
    inputs = [p for p in leaves if isinstance(p, torch.Tensor) and p.requires_grad]
    pairs = [(o, t) for o, t in zip(outputs, tangents) if o.requires_grad]
    if not inputs or not pairs:
        return None
    outs, grad_outs = zip(*pairs)

    def backward() -> tuple[torch.Tensor, ...]:
        return torch.autograd.grad(outs, inputs, grad_outs, retain_graph=True)

    with torch.cuda.stream(_stream()):
        grads = list(backward())
    torch.cuda.current_stream().wait_stream(_stream())
    return backward, grads


def _nbytes(tensors: list[object]) -> int:
    return sum(
        t.numel() * t.element_size() for t in tensors if isinstance(t, torch.Tensor)
    )


def _test_case(op_name: str) -> OpContract:
    module = importlib.import_module(f"test_{op_name}")
    classes = [
        v
        for v in vars(module).values()
        if isinstance(v, type) and issubclass(v, OpContract) and v is not OpContract
    ]
    if len(classes) != 1:
        raise ValueError(f"test_{op_name} defines {len(classes)} OpContract tests")
    return classes[0]()


def _model_cases(
    test: OpContract, op_module: object, num_tokens: int
) -> list[tuple[object, list[str]]]:
    """Each distinct case the op's models run at ``num_tokens``, with those models.
    Debug models (torchtitan's debugmodel flavors, flux-debug, the debug vision
    towers) are left out: they aren't perf targets."""
    cases: dict[str, tuple[object, list[str]]] = {}
    for model, dims in op_module.MODEL_DIMS.items():
        if "debug" in model.lower():
            continue
        case = test.model_case(model, dims, num_tokens)
        cases.setdefault(repr(case), (case, []))[1].append(model)
    return list(cases.values())


def _region(op_name: str) -> object | None:
    """The op's ``inductor_triton`` ``FrozenRegion``, or None without one."""
    package = f"torchtitan_kernels.kernels.inductor_triton.{op_name}"
    if importlib.util.find_spec(package) is None:
        return None
    return importlib.import_module(package).REGION


def _kernel(
    op_name: str, test: OpContract, primals: list[object], scalars: dict
) -> str | None:
    """The ``inductor_triton`` specialization the op dispatches these inputs to
    (from one forward without grad, before timing), or None if none runs them."""
    region = _region(op_name)
    if region is None:
        return None
    picked = []
    specialization = region.specialization

    def spy(args: object, **kwargs: object) -> str:
        picked.append(specialization(args, **kwargs))
        return picked[-1]

    detached = [p.detach() if isinstance(p, torch.Tensor) else p for p in primals]
    try:
        with mock.patch.object(region, "specialization", side_effect=spy):
            with torch.no_grad():
                type(test).OP(*detached, **scalars, backend="inductor_triton")
    except (ValueError, torch.OutOfMemoryError):
        return None
    return picked[0] if picked else None


def kernel_numerics(ops: list[str]) -> dict[str, dict[str, dict[str, bool]]]:
    """Each op's ``inductor_triton`` specializations, in manifest order, and
    what each declares (``FrozenRegion.numerics``)."""
    result = {}
    for op_name in ops:
        region = _region(op_name)
        if region is None:
            continue
        result[op_name] = {
            spec: {
                f.name: getattr(region.numerics(spec), f.name)
                for f in dataclasses.fields(region.numerics(spec))
            }
            for spec in region.specializations
        }
    return result


def _bench_backend(
    fn: Callable[..., object],
    kwargs: dict[str, object],
    primals: list[object],
    tangents: list[object],
    *,
    reps: int,
    peak_gbps: float,
    forward_only: bool = False,
) -> dict[str, float]:
    """``fn``'s times on ``primals``. Its outputs, autograd graph and gradients
    are freed on return, before the next backend runs. ``forward_only``: the
    forward alone, under inference mode, as an RL generator runs it, also
    timed by its kernels' device time (``kernel_us``)."""
    row = {}
    detached = [p.detach() if isinstance(p, torch.Tensor) else p for p in primals]

    def forward() -> object:
        if forward_only:
            with torch.inference_mode():
                return fn(*detached, **kwargs)
        return fn(*detached, **kwargs)

    outputs = as_tuple(forward())
    backward = None if forward_only else _backward_only(fn, primals, tangents, kwargs)
    fwd_bytes = _nbytes(primals) + _nbytes(outputs)
    row["fwd_us"] = gpu_us(forward, reps=reps)
    row["fwd_%roofline"] = 100 * fwd_bytes / row["fwd_us"] / 1e3 / peak_gbps
    if forward_only:
        row["fwd_kernel_us"] = kernel_us(forward, reps=reps)
        row["fwd_kernel_%roofline"] = (
            100 * fwd_bytes / row["fwd_kernel_us"] / 1e3 / peak_gbps
        )
    if backward is not None:
        backward_fn, grads = backward
        # The backward reads the tangents and every input, and writes the
        # gradients: a lower bound on its traffic.
        bwd_bytes = _nbytes(tangents) + _nbytes(primals) + _nbytes(grads)
        row["bwd_us"] = gpu_us(backward_fn, reps=reps)
        row["bwd_%roofline"] = 100 * bwd_bytes / row["bwd_us"] / 1e3 / peak_gbps
    row["host_fwd_us"] = host_us(forward, calls=200)
    return row


def _compile(native: Callable, compile_options: dict) -> Callable:
    # The backward is timed by replaying autograd.grad with retain_graph=True,
    # which a compiled backward that donates its saved buffers refuses; the
    # flag applies when the call compiles. With the Inductor options the op's
    # kernel needs for its numerics (tests/contract.py, COMPILE_OPTIONS), if
    # any.
    return torch._functorch.config.patch(donated_buffer=False)(
        torch.compile(native, dynamic=False, options=compile_options or None)
    )


def _bench_compile_tries(
    native: Callable,
    compile_options: dict,
    scalars: dict[str, object],
    primals: list[object],
    tangents: list[object],
    *,
    tries: int,
    reps: int,
    peak_gbps: float,
    forward_only: bool = False,
) -> dict[str, float]:
    """torch.compile's times, the fastest of ``tries`` independent compiles.

    Inductor autotunes some kernels (reductions) by timing a few configs once,
    and on a busy GPU it can pick a slower one: the same op compiled twice can
    differ by ~10%. Each try compiles from empty Inductor caches (so it
    autotunes again), and each pass keeps its fastest try (the forward and the
    backward are separate graphs, autotuned separately; the forward's kernel
    time keeps its own fastest try too).
    """
    from torch._inductor.utils import fresh_inductor_cache

    best: dict[str, float] = {}
    for _ in range(tries):
        torch._dynamo.reset()
        with fresh_inductor_cache():
            row = _bench_backend(
                _compile(native, compile_options),
                scalars,
                primals,
                tangents,
                reps=reps,
                peak_gbps=peak_gbps,
                forward_only=forward_only,
            )
        for p in ("fwd", "bwd", "fwd_kernel"):
            if f"{p}_us" in row and row[f"{p}_us"] < best.get(f"{p}_us", float("inf")):
                best[f"{p}_us"] = row[f"{p}_us"]
                best[f"{p}_%roofline"] = row[f"{p}_%roofline"]
        best["host_fwd_us"] = min(
            best.get("host_fwd_us", float("inf")), row["host_fwd_us"]
        )
    return best


def bench_op(
    op_name: str,
    *,
    tokens: list[int],
    backends: list[str] | None,
    reps: int,
    peak_gbps: float,
    compile_tries: int = 1,
    rl_tokens: list[int] = (),
) -> list[dict[str, object]]:
    """Rows for each case of the op at each of ``tokens`` (forward and
    backward) and of ``rl_tokens`` (forward only, ``regime`` "rl": an RL
    generator's shapes); a count in both runs once, with its backward."""
    op_module = importlib.import_module(f"torchtitan_kernels.interfaces.{op_name}")
    test = _test_case(op_name)
    native = type(test).NATIVE
    compile_options = dict(type(test).COMPILE_OPTIONS)
    # native, then torch.compile, then the op's other backends.
    names = ["native", "torch.compile"]
    names += [b.value for b in type(test).BACKEND if b.value != "native"]
    names = [n for n in names if backends is None or n in backends]
    rows = []
    for num_tokens, forward_only in _runs(tokens, rl_tokens):
        for case, models in _model_cases(test, op_module, num_tokens):
            case_rows = [
                {
                    "op": op_name,
                    "models": models[0]
                    + (f" (+{len(models) - 1})" if len(models) > 1 else ""),
                    "dims": " ".join(
                        f"{k}={v}" for k, v in op_module.MODEL_DIMS[models[0]].items()
                    ),
                    "model_list": list(models),
                    "tokens": num_tokens,
                    "backend": name,
                }
                | ({"regime": "rl"} if forward_only else {})
                | (
                    {"compile_options": compile_options}
                    | ({"compile_tries": compile_tries} if compile_tries > 1 else {})
                    if name == "torch.compile"
                    else {}
                )
                for name in names
            ]
            rows += case_rows
            try:
                primals, tangents = test.make_inputs(case)
            except torch.OutOfMemoryError:
                for row in case_rows:
                    row["error"] = "out of memory"
                continue
            scalars = test.scalars(case)
            if "inductor_triton" in names:
                kernel = _kernel(op_name, test, primals, scalars)
                for row in case_rows:
                    if row["backend"] == "inductor_triton" and kernel is not None:
                        row["kernel"] = kernel
            torch._dynamo.reset()
            compiled = _compile(native, compile_options)
            for row in case_rows:
                if row["backend"] == "torch.compile":
                    fn, kwargs = compiled, scalars
                else:
                    fn, kwargs = type(test).OP, dict(scalars, backend=row["backend"])
                try:
                    if row["backend"] == "torch.compile" and compile_tries > 1:
                        row.update(
                            _bench_compile_tries(
                                native,
                                compile_options,
                                scalars,
                                primals,
                                tangents,
                                tries=compile_tries,
                                reps=reps,
                                peak_gbps=peak_gbps,
                                forward_only=forward_only,
                            )
                        )
                        continue
                    row.update(
                        _bench_backend(
                            fn,
                            kwargs,
                            primals,
                            tangents,
                            reps=reps,
                            peak_gbps=peak_gbps,
                            forward_only=forward_only,
                        )
                    )
                except ValueError as e:  # inputs this backend doesn't support
                    row["error"] = str(e).split(";")[0][:80]
                except torch.OutOfMemoryError:
                    row["error"] = "out of memory"
            del primals, tangents  # before the next case's inputs
    return rows


def _runs(tokens: list[int], rl_tokens: list[int]) -> list[tuple[int, bool]]:
    """Each (token count, forward only) of a run: ``tokens`` with their
    backward, then the ``rl_tokens`` not among them, forward only."""
    return [(n, False) for n in tokens] + [
        (n, True) for n in rl_tokens if n not in tokens
    ]


def _jobs(
    ops: list[str], tokens: list[int], rl_tokens: list[int] = ()
) -> list[tuple[str, int, bool]]:
    """Each (op, token count, forward only) of a run, the longest first. A
    case costs about the same to compile and warm up at any token count, plus
    time that grows with the token count: 3 s per case at 4k and 24 s at 256k
    on GB300, about a third of that without the backward."""
    cost = {}
    for op_name in ops:
        op_module = importlib.import_module(f"torchtitan_kernels.interfaces.{op_name}")
        test = _test_case(op_name)
        for num_tokens, forward_only in _runs(tokens, rl_tokens):
            cases = len(_model_cases(test, op_module, num_tokens))
            per_token = 1 / 3 if forward_only else 1
            cost[op_name, num_tokens, forward_only] = cases * (
                1 + per_token * num_tokens / 32768
            )
    return sorted(cost, key=cost.__getitem__, reverse=True)


def _visible_gpus() -> list[str]:
    """The GPUs this process sees, as ``CUDA_VISIBLE_DEVICES`` entries."""
    count = torch.cuda.device_count()
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = env.split(",") if env is not None else range(count)
    return [str(i).strip() for i in ids][:count]


def _init_worker(device: str) -> None:
    """Gives a worker process its GPU, before it initializes CUDA."""
    os.environ["CUDA_VISIBLE_DEVICES"] = device


def _bench_job(
    op_name: str,
    num_tokens: int,
    forward_only: bool,
    backends: list[str] | None,
    reps: int,
    peak: float,
    compile_tries: int = 1,
) -> list[dict[str, object]]:
    return bench_op(
        op_name,
        tokens=[] if forward_only else [num_tokens],
        rl_tokens=[num_tokens] if forward_only else [],
        backends=backends,
        reps=reps,
        peak_gbps=peak,
        compile_tries=compile_tries,
    )


def bench_parallel(
    ops: list[str],
    *,
    tokens: list[int],
    backends: list[str] | None,
    reps: int,
    peak_gbps: float,
    gpus: int,
    compile_tries: int = 1,
    rl_tokens: list[int] = (),
) -> list[dict[str, object]]:
    """``bench_op`` for every op, each (op, token count, forward only) a job on one of
    ``gpus`` GPUs, the longest jobs first. Each job runs in a new process, so
    it has the GPU's memory to itself, as when run alone. Prints each job's
    rows as it finishes, and returns every row in the order one process gives
    them."""
    ctx = multiprocessing.get_context("spawn")
    jobs = queue.SimpleQueue()
    for job in _jobs(ops, tokens, rl_tokens):
        jobs.put(job)
    results = {}
    failed = threading.Event()
    lock = threading.Lock()

    def lane(device: str) -> None:
        while not failed.is_set():
            try:
                op_name, n, forward_only = jobs.get_nowait()
            except queue.Empty:
                return
            # A new process on this GPU for each job.
            with ProcessPoolExecutor(
                1, mp_context=ctx, initializer=_init_worker, initargs=(device,)
            ) as pool:
                job = pool.submit(
                    _bench_job,
                    op_name,
                    n,
                    forward_only,
                    backends,
                    reps,
                    peak_gbps,
                    compile_tries,
                )
                try:
                    rows = job.result()
                except BaseException:
                    failed.set()  # the other GPUs start no more jobs
                    raise
            with lock:
                results[op_name, n, forward_only] = rows
                print(
                    f"\n{op_name}, {n} tokens"
                    + (", RL (forward)" if forward_only else "")
                )
                _print(rows)

    with ThreadPoolExecutor(gpus) as lanes:
        for future in [lanes.submit(lane, d) for d in _visible_gpus()[:gpus]]:
            future.result()
    return [
        row
        for op_name in ops
        for n, forward_only in _runs(tokens, rl_tokens)
        for row in results[op_name, n, forward_only]
    ]


def _print(rows: list[dict[str, object]]) -> None:
    columns = [
        "models",
        "dims",
        "tokens",
        "backend",
        "fwd_us",
        "fwd_%roofline",
        "fwd_kernel_us",
        "fwd_kernel_%roofline",
        "bwd_us",
        "bwd_%roofline",
        "host_fwd_us",
    ]
    columns = [c for c in columns if any(c in row for row in rows)]
    table = [columns] + [
        [
            f"{row[c]:.1f}" if isinstance(row.get(c), float) else str(row.get(c, ""))
            for c in columns
        ]
        + ([row["error"]] if "error" in row else [])
        for row in rows
    ]
    widths = [max(len(r[i]) for r in table if i < len(r)) for i in range(len(columns))]
    for r in table:
        print(
            "  ".join(
                cell.rjust(w) if i >= 2 else cell.ljust(w)
                for i, (cell, w) in enumerate(
                    zip(r, widths + [0] * (len(r) - len(widths)))
                )
            )
        )


def kernel_ops() -> list[str]:
    """Every interface with a backend besides native."""
    names = sorted(
        p.stem
        for p in (
            Path(__file__).resolve().parents[1] / "torchtitan_kernels" / "interfaces"
        ).glob("*.py")
        if not p.stem.startswith("_") and p.stem != "numerics"
    )
    return [
        n
        for n in names
        if len(importlib.import_module(f"torchtitan_kernels.interfaces.{n}").Backend)
        > 1
    ]


# bench row columns -> (pass, metric) in the dashboard's data format.
_DASHBOARD_METRICS = {
    "fwd_us": ("fwd", "gpu_us"),
    "bwd_us": ("bwd", "gpu_us"),
    "fwd_%roofline": ("fwd", "pct_roofline"),
    "bwd_%roofline": ("bwd", "pct_roofline"),
    "host_fwd_us": ("fwd", "host_us"),
    "fwd_kernel_us": ("fwd", "kernel_us"),
    "fwd_kernel_%roofline": ("fwd", "kernel_pct_roofline"),
}


def environment(args: argparse.Namespace, peak: float, elementwise: float) -> dict:
    """What a run's numbers depend on: the GPU, torch, Triton, the commit."""
    import triton

    def git(*cmd: str) -> str:
        root = Path(__file__).resolve().parents[1]
        return subprocess.run(
            ["git", "-C", str(root), *cmd], capture_output=True, text=True
        ).stdout.strip()

    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    return {
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "commit": git("rev-parse", "--short", "HEAD") + ("+dirty" if dirty else ""),
        "dram_roofline_gbps": round(peak, 1),
        "elementwise_gbps": round(elementwise, 1),
        "reps": args.reps,
        "command": "python benchmarks/bench.py " + " ".join(sys.argv[1:]),
    }


def dashboard_data(rows: list[dict[str, object]], env: dict, started: str) -> dict:
    """The run in the dashboard's data format (benchmarks/dashboard/README.md):
    one source, the run, and one record per number. A case keeps its models,
    so the dashboard's model filter needs no guessing."""
    src = f"bench:{started}"
    records = []
    for row in rows:
        base = (
            {
                "op": row["op"],
                "case": (
                    f"{row['models']} · {row['dims']}" if row["dims"] else row["models"]
                ),
                "models": row["model_list"],
                "tokens": row["tokens"],
                "series": row["backend"],
                "src": src,
            }
            | ({"kernel": row["kernel"]} if "kernel" in row else {})
            | ({"regime": row["regime"]} if "regime" in row else {})
        )
        if "error" in row:
            records.append(
                {**base, "pass": "fwd", "metric": "gpu_us", "value": None}
                | {"error": row["error"], "raw": row["error"]}
            )
            continue
        for column, (pss, metric) in _DASHBOARD_METRICS.items():
            if column in row:
                value = row[column]
                records.append(
                    {**base, "pass": pss, "metric": metric, "value": round(value, 3)}
                    | {"error": None, "raw": f"{value:.1f}"}
                )
    return {
        "schema": 1,
        "description": f"bench.py run {started[:10]} on {env['gpu']}, torch {env['torch']}, "
        f"Triton {env['triton']}, commit {env['commit']}",
        "sources": {
            src: {
                "kind": "bench",
                "label": "bench.py run",
                "date": started[:10],
                "started": started,
                "environment": env,
                "ops": sorted({row["op"] for row in rows}),
                "kernels": kernel_numerics(sorted({row["op"] for row in rows})),
            }
        },
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ops", nargs="*", help="interface names, e.g. attn_output_gate")
    parser.add_argument(
        "--all", action="store_true", help="every op with a backend besides native"
    )
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=_TOKENS,
        help="token counts to run each model's case at, forward and backward "
        "(default: 4k, 16k, 64k, 256k)",
    )
    parser.add_argument(
        "--regime",
        choices=_REGIMES,
        default="train",
        help="train: --tokens, forward and backward (default); rl: --rl-tokens, "
        "forward only under inference mode, the RL generator's shapes; both",
    )
    parser.add_argument(
        "--rl-tokens",
        type=int,
        nargs="+",
        default=_RL_TOKENS,
        help="token counts of the rl regime (default: 16, 64, 256, 1k, 2k, 8k)",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        help="backends to run (default: all, plus torch.compile)",
    )
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument(
        "--compile-tries",
        type=int,
        default=1,
        help="time torch.compile as the fastest of this many independent compiles, "
        "each autotuning from empty caches (default: 1, one compile)",
    )
    parser.add_argument(
        "--gpus",
        type=int,
        default=1,
        help="split the run across this many identical GPUs, a process on each "
        "(default: 1); the output is the same as one GPU's",
    )
    parser.add_argument("--csv", type=Path, help="also write every row here")
    parser.add_argument(
        "--json",
        type=Path,
        help="also write the run in the dashboard's data format (benchmarks/dashboard)",
    )
    args = parser.parse_args()
    ops = (
        args.ops + [op for op in kernel_ops() if op not in args.ops]
        if args.all
        else args.ops
    )
    if not ops:
        parser.error("name the ops to run, or pass --all")
    gpus = _visible_gpus()
    if not 1 <= args.gpus <= len(gpus):
        parser.error(f"--gpus {args.gpus}: {len(gpus)} GPUs are visible")
    names = {torch.cuda.get_device_name(i) for i in range(args.gpus)}
    if len(names) > 1:
        parser.error(f"--gpus needs identical GPUs, not {', '.join(sorted(names))}")
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    tokens = args.tokens if args.regime != "rl" else []
    rl_tokens = args.rl_tokens if args.regime != "train" else []

    peak = peak_bandwidth()
    elementwise = elementwise_bandwidth()
    print(
        f"{torch.cuda.get_device_name()}, torch {torch.__version__}; DRAM roofline "
        f"{peak:.0f} GB/s; an elementwise kernel reaches {elementwise:.0f} GB/s "
        f"({100 * elementwise / peak:.0f}%)"
    )
    if args.gpus > 1:
        torch.cuda.empty_cache()  # the first worker shares this process's GPU
        rows = bench_parallel(
            ops,
            tokens=tokens,
            rl_tokens=rl_tokens,
            backends=args.backends,
            reps=args.reps,
            peak_gbps=peak,
            gpus=args.gpus,
            compile_tries=args.compile_tries,
        )
    else:
        rows = []
        for op_name in ops:
            print(f"\n{op_name}")
            op_rows = bench_op(
                op_name,
                tokens=tokens,
                rl_tokens=rl_tokens,
                backends=args.backends,
                reps=args.reps,
                peak_gbps=peak,
                compile_tries=args.compile_tries,
            )
            _print(op_rows)
            rows += op_rows
    if args.csv:
        fields = [
            k
            for k in dict.fromkeys(k for row in rows for k in row)
            if k != "model_list"
        ]
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    if args.json:
        data = dashboard_data(rows, environment(args, peak, elementwise), started)
        args.json.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/dashboard: model families of MODEL_DIMS keys, and rendering
bench.py's JSON. CPU only; nothing is benchmarked."""

import ast
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "benchmarks" / "dashboard"))

import meta  # noqa: E402
import render  # noqa: E402


def _rows():
    """bench.py rows for two swiglu cases, as bench_op returns them."""
    rows = [
        {
            "op": "swiglu",
            "models": "Qwen3 8B (+1)",
            "dims": "F=12288",
            "model_list": ["Qwen3 8B", "Qwen3.5 9B"],
            "tokens": 16384,
            "backend": backend,
            **({"kernel": "bf16"} if backend == "inductor_triton" else {}),
            "fwd_us": fwd,
            "fwd_%roofline": 70.0,
            "bwd_us": 2 * fwd,
            "bwd_%roofline": 60.0,
            "host_fwd_us": 25.0,
        }
        for backend, fwd in (
            ("native", 931.0),
            ("torch.compile", 182.0),
            ("inductor_triton", 194.0),
        )
    ]
    rows.append(
        {
            "op": "swiglu",
            "models": "Llama 3 405B",
            "dims": "F=53248",
            "model_list": ["Llama 3 405B"],
            "tokens": 262144,
            "backend": "native",
            "error": "out of memory",
        }
    )
    return rows


_ENV = {"gpu": "NVIDIA GB300", "torch": "2.17", "triton": "3.9.0", "commit": "abc1234"}


class TestModels(unittest.TestCase):
    def test_family_and_model_of_a_key(self):
        cases = {
            "Qwen3.6 27B (TP4) k_norm": ("Qwen3.6", "Qwen3.6 27B"),
            "DeepSeek-V3 16B router": ("DeepSeek V3", "DeepSeek V3 16B"),
            "Qwen3.8-Flash-Next 125B-A6B-text experts": (
                "Qwen3.8 Flash Next",
                "Qwen3.8 Flash Next 125B-A6B",
            ),
            "Qwen4-MoE 35B-A3B": ("Qwen4", "Qwen4 35B-A3B"),
            "Inkling2 2-small": ("Inkling 2", "Inkling 2 2-small"),
        }
        for key, want in cases.items():
            self.assertEqual(meta.model_of_key(key), want, key)

    def test_every_model_dims_key_has_a_family(self):
        # A new model family needs its spellings in meta._FAMILY_SPELLINGS
        # for the dashboard's model filter.
        for op, info in meta.interface_ops().items():
            for key in info["model_dims"]:
                self.assertIsNotNone(meta.model_of_key(key), f"{op}: {key}")

    def test_declared_numerics(self):
        ops = meta.interface_ops()
        # swiglu's kernel claims all three; mse_loss's sums in its own order.
        self.assertEqual(
            ops["swiglu"]["numerics"]["inductor_triton"],
            dict(is_deterministic=True, is_bitwise=True, is_batch_invariant=True),
        )
        self.assertFalse(ops["mse_loss"]["numerics"]["inductor_triton"]["is_bitwise"])
        # Every backend of every interface declares all three.
        for op, info in ops.items():
            self.assertIn("native", info["numerics"], op)
            for backend, claims in info["numerics"].items():
                self.assertEqual(set(claims), set(meta.NUMERICS), f"{op} {backend}")

    def test_in_upstream_torchtitan(self):
        # The interface's IN_UPSTREAM_TORCHTITAN, a bool literal; None for an
        # interface that doesn't set it (the dashboard shows no tag then).
        for src, want in (
            ("IN_UPSTREAM_TORCHTITAN = True", True),
            ("IN_UPSTREAM_TORCHTITAN: bool = False", False),
            ("IN_UPSTREAM_TORCHTITAN = 1", None),
            ("OTHER = True", None),
        ):
            got = meta._module_bool(ast.parse(src), "IN_UPSTREAM_TORCHTITAN")
            self.assertIs(got, want, src)
        for op, info in meta.interface_ops().items():
            self.assertIn(info["in_upstream"], (True, False, None), op)

    def test_gemm(self):
        # An interface whose module multiplies matrices: the roofline view
        # tags it as possibly compute-bound.
        for src, want in (
            ("s = torch.einsum('qhk,gk->qhg', q, k)", True),
            ("s = q @ k.T", True),
            ("y = F.linear(x, w)", True),
            ("y = x.mm(w)", True),
            ("y = torch.sigmoid(x) * x  # not a matmul", False),
        ):
            self.assertIs(meta._calls_gemm(ast.parse(src)), want, src)
        ops = meta.interface_ops()
        self.assertTrue(ops["qsa_selected_block_scores"]["gemm"])
        self.assertFalse(ops["swiglu"]["gemm"])


class TestRenderBenchJson(unittest.TestCase):
    def setUp(self):
        import bench  # torch; no GPU needed to convert rows

        self.run = bench.dashboard_data(_rows(), _ENV, "2026-12-20T00:00:00+00:00")

    def test_rows_become_records(self):
        records = self.run["records"]
        # 3 backends x (fwd, bwd, fwd %roofline, bwd %roofline, host), + 1 error
        self.assertEqual(len(records), 3 * 5 + 1)
        kernel_bwd = next(
            r
            for r in records
            if r["series"] == "inductor_triton"
            and r["pass"] == "bwd"
            and r["metric"] == "gpu_us"
        )
        self.assertEqual(
            (kernel_bwd["case"], kernel_bwd["tokens"], kernel_bwd["value"]),
            ("Qwen3 8B (+1) · F=12288", 16384, 388.0),
        )
        (oom,) = [r for r in records if r["error"]]
        self.assertEqual((oom["value"], oom["error"]), (None, "out of memory"))
        (src,) = self.run["sources"].values()
        self.assertEqual((src["kind"], src["environment"]), ("bench", _ENV))

    def test_rl_rows_keep_their_regime(self):
        import bench  # torch; no GPU needed to convert rows

        rows = [
            dict(row, tokens=256, regime="rl")
            for row in _rows()
            if row["tokens"] == 16384
        ]
        for row in rows:
            for key in ("bwd_us", "bwd_%roofline"):
                row.pop(key)
            row["fwd_kernel_us"] = row["fwd_us"] - 2.0
            row["fwd_kernel_%roofline"] = 75.0
        run = bench.dashboard_data(rows, _ENV, "2026-12-20T00:00:00+00:00")
        self.assertTrue(run["records"])
        self.assertTrue(all(r["regime"] == "rl" for r in run["records"]))
        self.assertEqual({r["pass"] for r in run["records"]}, {"fwd"})
        # The kernels' device time is a metric of its own, beside gpu_us.
        kernel = {
            (r["series"], r["metric"]): r["value"]
            for r in run["records"]
            if r["metric"] in ("gpu_us", "kernel_us", "kernel_pct_roofline")
        }
        self.assertEqual(kernel["torch.compile", "gpu_us"], 182.0)
        self.assertEqual(kernel["torch.compile", "kernel_us"], 180.0)
        self.assertEqual(kernel["torch.compile", "kernel_pct_roofline"], 75.0)
        # Training rows carry no regime: their records are as before.
        train = bench.dashboard_data(_rows(), _ENV, "2026-12-20T00:00:00+00:00")
        self.assertFalse(any("regime" in r for r in train["records"]))

    def test_kernels(self):
        # A kernel's records name the specialization the case ran on, and the
        # run lists every specialization of the op with what it declares.
        records = self.run["records"]
        self.assertEqual(
            {r.get("kernel") for r in records if r["series"] == "inductor_triton"},
            {"bf16"},
        )
        self.assertNotIn("kernel", next(r for r in records if r["series"] == "native"))
        (src,) = self.run["sources"].values()
        import bench

        # Every specialization swiglu's recipe generates, in manifest order;
        # each claims all three properties.
        every = dict(is_deterministic=True, is_bitwise=True, is_batch_invariant=True)
        specs = list(bench._region("swiglu").specializations)
        self.assertIn("bf16", specs)
        self.assertEqual(list(src["kernels"]["swiglu"]), specs)
        self.assertEqual(src["kernels"]["swiglu"], {spec: every for spec in specs})

    def test_page_data(self):
        data, warnings = render.build([self.run])
        self.assertEqual(warnings, [])
        # The shapes a case covers come from the run's model list.
        self.assertEqual(
            data["case_models"]["swiglu"]["Qwen3 8B (+1) · F=12288"],
            ["Qwen3 8B", "Qwen3.5 9B"],
        )
        self.assertIn("Qwen3.5 9B", data["families"]["Qwen3.5"])
        self.assertEqual(
            data["ops"]["swiglu"]["key_models"]["Qwen3.5 9B"], ["Qwen3.5", "Qwen3.5 9B"]
        )

    def test_debug_models_left_out(self):
        # A debug model's case (older runs measured them) and its MODEL_DIMS
        # keys stay off the page: not a perf target.
        rec = dict(
            self.run["records"][0], case="debug case", models=["Qwen3.6 debugmodel"]
        )
        data, _ = render.build([dict(self.run, records=self.run["records"] + [rec])])
        self.assertEqual(data["records"], self.run["records"])
        self.assertFalse(
            [
                k
                for i in data["ops"].values()
                for k in i["model_dims"] or {}
                if render.is_debug_model(k)
            ]
        )
        self.assertFalse(
            [
                m
                for ms in data["families"].values()
                for m in ms
                if render.is_debug_model(m)
            ]
        )
        self.assertIn("Qwen3.5 9B", data["ops"]["swiglu"]["model_dims"])

    def test_html_inlines_the_data(self):
        data, _ = render.build([self.run])
        data["description"] = "</script><script>alert(1)</script> <!-- x"
        html = render.render(data)
        payload = html.split('id="data">', 1)[1].split("</script>", 1)[0]
        self.assertNotIn("<", payload)
        parsed = json.loads(payload)  # as the page's JSON.parse reads it
        self.assertEqual(parsed["records"], self.run["records"])
        self.assertEqual(parsed["description"], data["description"])

    def test_unknown_schema_raises(self):
        with self.assertRaises(ValueError):
            render.build([dict(self.run, schema=2)])


def _run(steps_ms, **kw):
    """One run of an e2e case, as collect.py summarizes it (3 warm-up steps)."""
    timed = steps_ms[3:] or steps_ms
    return {
        "error": None,
        "graphs": True,
        "steps": len(steps_ms),
        "step_ms": sorted(timed)[len(timed) // 2],
        "step_ms_min": min(timed),
        "step_ms_max": max(timed),
        "timed_steps": len(timed),
        "step_ms_all": steps_ms,
        "max_allocated_gib": 60.5,
        "max_reserved_gib": 70.25,
        "tokens_per_step": 16384,
        "max_docs": None,
        "recipe_graphs": True,
        **kw,
    }


def _e2e():
    """collect.py's JSON for three cases: one with every section (a loss that
    differs, an attribution row from the profiles, one from a one-override run
    the profiles couldn't replace, one that failed and one not run, a declared
    point with no kernel, graphs on after a retry, kernels that fell back to
    native);
    one whose kernel run failed (calls unknown) and whose deterministic kernel
    run diverged; one that calls no override (its gain is noise) and whose
    bitwise verdict is the default-mode runs', the deterministic ones unable to
    decide. The first and third are priority configs, ranked 2 and 1."""
    return {
        "schema": "e2e/1",
        "generated": "2026-12-20T10:00:00-0800",
        "description": "rank 0 of each config's full world on one GPU, fake process group",
        "torchtitan_commit": "0123abcd",
        "torchtitan_kernels_commit": "4567ef01",
        "gpu": "NVIDIA GB300",
        "torch": "2.17.0",
        "triton": "3.9.0",
        "warmup_steps": 3,
        "kernels": {
            "moe_router_topk": "moe_router_topk",
            "qwen3_5_attn_output_gate": "attn_output_gate",
            "moe_weighted_gather_sum": "moe_weighted_gather_sum",
            "offset_rmsnorm": "offset_rmsnorm",
        },
        "no_kernel": ["gpt_oss_attention_sink_rescale"],
        "cases": [
            {
                "case": "qwen3_6_35b_a3b",
                "cudnn": 92900,
                "model": "Qwen3.6 35B-A3B",
                "layout": "PP 2 x FSDP 4 x EP 8 (last stage)",
                "world": 8,
                "fake_pp_rank": 1,
                "priority": 2,
                "host": "machine-17",  # older collect.py; render.py drops it
                "trainer": "Trainer",
                "model_config": "Qwen35Model.Config",
                "parallelism": {
                    "pipeline_parallel_degree": 2,
                    "expert_parallel_degree": 8,
                },
                "training": {
                    "num_tokens_per_microbatch_per_dp_rank": 16384,
                    "steps": 8,
                },
                "seq_len": 4096,
                "recipe_local_compile_regions": ["loss", "rope"],
                # A/B/A on one GPU (collect.py): its index shows, its UUID
                # stays off the page; a noise floor above 1% is drift.
                "pairing": "same_gpu",
                "gpu_uuid": "GPU-1234abcd",
                "gpu_index": "2",
                "native_spread_pct": 0.4,
                "kernels_spread_pct": 6.0,
                "noise_floor_pct": 6.0,
                "drift": True,
                "gain_within_noise": False,
                "wall_s": 1234.5,
                "profile": {
                    "steps": 1,
                    "runs": {
                        "native": ["native", "native.rep2"],
                        "all": ["all", "all.rep2"],
                    },
                    "pairing": "same_gpu",
                    "graphs": True,
                    "native_device_busy_ms": 990.0,
                    "host_sync_pct": 0.0,
                },
                "native": _run(
                    [5000.0, 1200.0, 1100.0, 1000.0, 1010.0, 990.0],
                    gpu_uuid="GPU-1234abcd",
                    gpu_index="2",
                    step_ms_runs=[1000.0, 1004.0],
                ),
                "kernels": _run(
                    [6000.0, 1100.0, 900.0, 800.0, 805.0, 795.0],
                    max_docs=256,
                    graphs_fallback=[
                        "graphs=True docs=None: max_num_documents is unset"
                    ],
                ),
                "speedup": 1000.0 / 800.0,
                "gain_pct": 20.0,
                "no_override_called": False,
                "overrides_called": {
                    "moe_router_topk": 40,
                    "qwen3_5_attn_output_gate": 20,
                    "moe_weighted_gather_sum": 80,
                    "offset_rmsnorm": 16,
                },
                "declared_without_kernel_called": ["gpt_oss_attention_sink_rescale"],
                "fallbacks": {
                    "moe_router_topk": {
                        "calls": 120,
                        "native": 30,
                        "backward": 0,
                        "signatures": [
                            {
                                "kind": "native",
                                "calls": 30,
                                "first_step": 1,
                                "args": {
                                    "scores_TE": "fp32[4096, 64] stride (1, 4096)",
                                    "top_k": "8",
                                },
                            }
                        ],
                    },
                    "qwen3_5_attn_output_gate": {
                        "calls": None,
                        "native": 0,
                        "backward": 2,
                        "signatures": [
                            {
                                "kind": "backward",
                                "calls": 2,
                                "first_step": None,
                                "args": {
                                    "tangent_0": "bf16[4096, 2048] stride (1, 4096)"
                                },
                            }
                        ],
                    },
                },
                "bitwise": {
                    "checked": True,
                    "steps": 4,
                    "loss": False,
                    "grad_norm": True,
                    "loss_first_mismatch": {
                        "step": 3,
                        "native": 7.25,
                        "kernels": 7.2500001,
                    },
                    "loss_available": True,
                    "grad_norm_available": True,
                    "mode": "deterministic",
                    "mode_reason": "default mode doesn't reproduce: native vs "
                    "native.rep2: grad norm differs at step 1",
                    "default_mode": {
                        "checked": True,
                        "steps": 6,
                        "loss": False,
                        "grad_norm": False,
                        "loss_first_mismatch": {
                            "step": 2,
                            "native": 7.5,
                            "kernels": 7.4,
                        },
                        "grad_norm_first_mismatch": {
                            "step": 1,
                            "native": 1.5,
                            "kernels": 1.25,
                        },
                        "loss_available": True,
                        "grad_norm_available": True,
                    },
                },
                "attribution": [
                    {
                        "name": "moe_router_topk",
                        "op": "moe_router_topk",
                        "step_ms": 900.0,
                        "error": None,
                        "gain_ms": 100.0,
                        "gain_pct": 10.0,
                        # 10% within twice the 6% floor
                        "within_noise": True,
                        "pairing": "same_gpu",
                        "gpu_index": "2",
                        "native_step_ms": 1000.0,
                        "source": "only-run",
                        "attributed_ms": 120.0,
                        "attributed_pct": 12.1,
                        "queued_pct": 30.0,
                        "untrusted": "host-bound: 30% of its native device time queued",
                    },
                    {
                        "name": "offset_rmsnorm",
                        "op": "offset_rmsnorm",
                        "source": "profile",
                        "gain_ms": 50.0,
                        "gain_pct": 5.0,
                        "attributed_ms": 50.0,
                        "attributed_pct": 5.0,
                        "attribution_noise_ms": 1.0,
                        "attribution_noise_pct": 0.1,
                        "within_noise": False,
                        "queued_pct": 99.4,
                    },
                    {
                        "name": "qwen3_5_attn_output_gate",
                        "op": "attn_output_gate",
                        "step_ms": None,
                        "error": "RuntimeError: boom",
                    },
                    {
                        "name": "moe_weighted_gather_sum",
                        "op": "moe_weighted_gather_sum",
                        "step_ms": None,
                        "error": "not run",
                    },
                ],
            },
            {
                "case": "llama3_8b",
                "cudnn": 92900,
                "model": "Llama 3 8B",
                "layout": "FSDP 8",
                "world": 8,
                "fake_pp_rank": None,
                "trainer": "Trainer",
                "native": _run([3000.0, 1900.0, 1836.0]),
                "kernels": {
                    "error": "exit 1 (see run_graphs1.log)",
                    "graphs": True,
                    "steps": 0,
                    "step_ms": None,
                    "timed_steps": 0,
                    "step_ms_all": [],
                },
                "no_override_called": False,
                "overrides_called": None,  # unknown: the kernel run ran no step
                "declared_without_kernel_called": None,
                "bitwise": {
                    "checked": True,
                    "steps": 2,
                    "loss": False,
                    "grad_norm": False,
                    "loss_available": True,
                    "grad_norm_available": True,
                    "diverged": {
                        "step": 2,
                        "run": "kernels",
                        "error": "RuntimeError: non-finite loss",
                    },
                    "mode": "deterministic",
                    "default_mode": {
                        "checked": False,
                        "reason": "exit 1 (see run_graphs1.log)",
                    },
                },
                "attribution": [],
            },
            {
                "case": "qwen3_14b",
                "model": "Qwen3 14B",
                "layout": "FSDP 8",
                "world": 8,
                "fake_pp_rank": None,
                "priority": 1,
                "trainer": "Trainer",
                "native": _run([4000.0, 2000.0, 1100.0, 1000.0, 1001.0, 999.0]),
                "kernels": _run([4100.0, 2100.0, 1050.0, 984.0, 990.0, 980.0]),
                # older runs: no GPU recorded, no repeats
                "pairing": "unpaired",
                "gpu_index": None,
                "noise_floor_pct": None,
                "drift": None,
                "speedup": 1000.0 / 984.0,
                "gain_pct": 1.6,
                "no_override_called": True,
                "overrides_called": {},
                "declared_without_kernel_called": [],
                "bitwise": {
                    "checked": True,
                    "steps": 6,
                    "loss": None,
                    "grad_norm": True,
                    "loss_available": False,
                    "grad_norm_available": True,
                    "mode": "default",
                    "deterministic_reason": "RuntimeError: no deterministic kernel",
                    "default_mode": {
                        "checked": True,
                        "steps": 6,
                        "loss": None,
                        "grad_norm": True,
                        "loss_available": False,
                        "grad_norm_available": True,
                    },
                },
                "attribution": [],
            },
        ],
    }


#: The profiled case's rows: name, saved ms (of a 10 s native step: ms / 100
#: points), noise (points), how the profiles stand (None: they attribute it,
#: else why not), its one-override run's gain (points) or None.
_PROFILED_ROWS = [
    ("offset_rmsnorm", 300.0, 0.01, None, None),
    ("residual_sum_and_offset_rmsnorm", 200.0, 0.01, None, None),
    ("moe_router_topk", 100.0, 0.6, None, None),  # within its noise
    ("swiglu", 80.0, 0.01, None, 0.6),  # a one-override run too
    ("partial_rope", 50.0, 0.01, None, None),
    ("qwen3_5_attn_output_gate", 40.0, 0.01, "host-bound: 30% queued", 0.25),
    ("gdn_gate", 30.0, 0.01, None, None),
    ("mask_padded_routes", 20.0, 0.01, None, None),
    ("fp32_to_bf16_split", 10.0, 0.01, "host-bound: 20% queued", None),  # not run
]


#: Native's elementwise multiply and mean, as the profiler names them.
_MUL = (
    "void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor"
    "<float, float, float, at::native::binary_internal::MulFunctor<float> >, "
    "std::array<char*, 3ul> >(int, at::native::BinaryFunctor<float, float, float, "
    "at::native::binary_internal::MulFunctor<float> >, std::array<char*, 3ul>)"
)
_MEAN = (
    "void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, "
    "at::native::MeanOps<float, float, float, float>, unsigned int, float, 4, 4> >"
    "(at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, "
    "unsigned int, float, 4, 4>)"
)
#: offset_rmsnorm's kernels (attribute.py's list): (side, phase, name, ms,
#: calls); native's backward with its tail merged, the kernel's recompute
#: with none.
_OFFSET_RMSNORM_KERNELS = [
    ("native", "fwd", _MUL, 60.0, 160),
    ("native", "fwd", _MEAN, 44.0, 80),
    ("native", "bwd", _MUL, 100.0, 80),
    ("native", "bwd", "other kernels (3)", 5.0, 240),
    ("native", "rc", _MUL, 100.93, 80),
    ("native", "rc", "Memcpy DtoD (Device -> Device)", 0.07, 80),
    ("kernel", "fwd", "_forward_kernel", 4.0, 80),
    ("kernel", "bwd", "_backward_kernel", 5.0, 80),
]


def _e2e_profiled(phases: bool = True, kernels: bool = False) -> dict:
    """collect.py's JSON for one case with the timing runs' profiles
    (graphs on, priority 1): every override of ``_PROFILED_ROWS``, a measured
    gain of 7% (noise floor 0.2%) against 7.8% attributed, the other kernels
    120 ms slower, no bitwise verdict. ``phases`` False: older data, the
    kernel's total alone. ``kernels``: offset_rmsnorm lists its kernels
    (``_OFFSET_RMSNORM_KERNELS``), the other rows none."""
    rows = []
    for name, ms, noise, untrusted, only in _PROFILED_ROWS:
        r = {
            "name": name,
            "op": name,
            "source": "profile" if untrusted is None and only is None else "only-run",
            "attributed_ms": ms,
            "attributed_pct": ms / 100,
            "attribution_noise_ms": noise * 100,
            "attribution_noise_pct": noise,
            "queued_pct": None,
            **{
                f"native_{p}_ms": ms / 3 + k
                for p, k in (("fwd", 4), ("bwd", 5), ("rc", 1))
            },
            "kernel_ms": 10.0,
        }
        if phases:
            r.update(kernel_fwd_ms=4.0, kernel_bwd_ms=5.0, kernel_rc_ms=1.0)
        if kernels:
            r["kernels"] = None
        if kernels and name == "offset_rmsnorm":
            r["kernels"] = [
                dict(side=side, phase=p, name=k, ms=ms, calls=calls)
                | ({"other": 3} if k.startswith("other") else {})
                for side, p, k, ms, calls in _OFFSET_RMSNORM_KERNELS
            ]
        if r["source"] == "profile":
            r.update(gain_ms=ms, gain_pct=ms / 100, within_noise=ms / 100 < 2 * noise)
        elif only is not None:
            r.update(
                step_ms=10000.0 - 100 * only,
                gain_ms=100 * only,
                gain_pct=only,
                within_noise=only < 2 * 0.2,
                pairing="same_gpu",
                native_step_ms=10000.0,
                error=None,
            )
        else:
            r.update(step_ms=None, error="not run")
        if untrusted:
            r["untrusted"] = untrusted
        rows.append(r)
    case = {
        "case": "qwen3_5_397b_a17b_dist_moe_tp2_ep64",
        "model": "Qwen3.5 397B-A17B",
        "layout": "FSDP 64 x TP 2 x EP 64",
        "world": 128,
        "fake_pp_rank": None,
        "priority": 1,
        "trainer": "Trainer",
        "pairing": "same_gpu",
        "gpu_index": "1",
        "native_spread_pct": 0.2,
        "kernels_spread_pct": 0.1,
        "noise_floor_pct": 0.2,
        "drift": False,
        "native": _run([20000.0, 11000.0, 10500.0, 10000.0, 10000.0, 10000.0]),
        "kernels": _run([21000.0, 10000.0, 9500.0, 9300.0, 9300.0, 9300.0]),
        "speedup": 10000.0 / 9300.0,
        "gain_pct": 7.0,
        "gain_within_noise": False,
        "no_override_called": False,
        "overrides_called": {r["name"]: 10 for r in rows},
        "declared_without_kernel_called": [],
        "fallbacks": {},
        "bitwise": {
            "checked": False,
            "reason": "RuntimeError: no deterministic backward (raised as: "
            "RuntimeError: \n        Failed to run stage backward)",
            "mode": "deterministic",
            "mode_reason": "default mode doesn't reproduce: native vs native.rep2: "
            "loss differs at step 1",
        },
        "profile": {
            "steps": 1,
            "runs": {"native": ["native", "native.rep2"], "all": ["all", "all.rep2"]},
            "pairing": "same_gpu",
            "graphs": True,
            "native_device_busy_ms": 9900.0,
            "host_sync_pct": 0.001,
            "unattributed_change_ms": 120.0,
            "unattributed_delta_ms": {"gemm_x": 90.0, "flex_attn": 40.0, "add": -10.0},
        },
        "attribution": sorted(rows, key=lambda r: -(r.get("gain_ms") or 0)),
    }
    return dict(_e2e(), cases=[case])


#: Kernel names as the profiler gives them, and as the page shows them.
_KERNEL_NAMES = {
    _MUL: "at::native::vectorized_elementwise_kernel<\u2026, BinaryFunctor, \u2026>",
    _MEAN: "at::native::reduce_kernel<\u2026, ReduceOp>",
    "void cutlass::device_kernel<flash::FlashAttnFwdSm90<cutlass::bfloat16_t, 128> >"
    "(flash::FlashAttnFwdSm90<cutlass::bfloat16_t, 128>::Params)": "cutlass::device_kernel<FlashAttnFwdSm90>",
    "void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<"
    "at::native::tanh_kernel_cuda(at::TensorIteratorBase&)::{lambda(float)#1}>("
    "at::TensorIteratorBase&, at::native::tanh_kernel_cuda(at::TensorIteratorBase&)"
    "::{lambda(float)#1} const&)::{lambda(int)#1}>(int, at::native::gpu_kernel_impl_"
    "nocast<int>::{lambda(int)#1})": "at::native::elementwise_kernel<\u2026, gpu_kernel_impl_nocast>",
    "void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::"
    "(anonymous namespace)::OpaqueType<2u>, unsigned int, 2, 128, 1>(int*, int)": "at::native::CatArrayBatchedCopy<OpaqueType, \u2026>",
    "void at::native::detail::chunk_cat_cuda_kernel<char, char>(char**, char*)": "at::native::detail::chunk_cat_cuda_kernel",
    "_forward_kernel": "_forward_kernel",
    "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0": "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0",
    "Memcpy DtoD (Device -> Device)": "Memcpy DtoD (Device -> Device)",
}


def _without_profiles(e2e: dict) -> dict:
    """``e2e`` as collect.py wrote it before the profiles: no ``profile``,
    every attribution row a one-override run (a profiled row left out)."""
    keep = (
        "name",
        "op",
        "step_ms",
        "error",
        "gain_ms",
        "gain_pct",
        "within_noise",
        "pairing",
        "gpu_index",
        "native_step_ms",
    )
    for c in e2e["cases"]:
        c.pop("profile", None)
        c["attribution"] = [
            {k: v for k, v in r.items() if k in keep}
            for r in c["attribution"]
            if r.get("source") != "profile"
        ]
    return e2e


def _public(x):
    """``x`` less the fields render.py keeps off the page, at any depth."""
    if isinstance(x, dict):
        return {
            k: _public(v)
            for k, v in x.items()
            if k not in ("host", "gpu_uuid", "gpu_index")
        }
    if isinstance(x, list):
        return [_public(v) for v in x]
    return x


_PEAK_GBPS, _COPY_GBPS = 8000.0, 7000.0  # the plain-copy ceiling: 87.5%


def _roof_run(peak: bool = True) -> dict:
    """A run with two swiglu cases at 16K tokens: (pass, % roofline, µs) per
    backend. The bytes are the same for both backends (a case moves what it
    moves); torch.compile takes twice the time. fwd + bwd, by bytes:
    case A 50% (not the passes' plain mean, 60%), B 65%; torch.compile 25%
    and 32.5%. And one qsa_selected_block_scores case (its reference has an
    einsum)."""
    src = "bench:2026-12-20T00:00:00+00:00"
    times = {
        ("A", "inductor_triton"): {"fwd": (80.0, 10.0), "bwd": (40.0, 30.0)},
        ("B", "inductor_triton"): {"fwd": (20.0, 5.0), "bwd": (80.0, 15.0)},
        ("A", "torch.compile"): {"fwd": (40.0, 20.0), "bwd": (20.0, 60.0)},
        ("B", "torch.compile"): {"fwd": (10.0, 10.0), "bwd": (40.0, 30.0)},
    }
    models = {"A": ["Llama 3 8B"], "B": ["Llama 3 70B"]}
    records = []
    for (case, series), passes in times.items():
        for pss, (pct, us) in passes.items():
            for metric, value in (("gpu_us", us), ("pct_roofline", pct)):
                records.append(
                    dict(
                        op="swiglu",
                        case=case,
                        models=models[case],
                        tokens=16384,
                        series=series,
                        src=src,
                        error=None,
                        raw=str(value),
                        **{"pass": pss, "metric": metric, "value": value},
                    )
                )
    for series, pct, us in (("triton", 2.0, 100.0), ("torch.compile", 1.0, 200.0)):
        for metric, value in (("gpu_us", us), ("pct_roofline", pct)):
            records.append(
                dict(
                    op="qsa_selected_block_scores",
                    case="Q",
                    models=["Qwen4 35B-A3B"],
                    tokens=16384,
                    series=series,
                    src=src,
                    error=None,
                    raw=str(value),
                    **{"pass": "fwd", "metric": metric, "value": value},
                )
            )
    env = dict(_ENV, elementwise_gbps=_COPY_GBPS)
    if peak:
        env["dram_roofline_gbps"] = _PEAK_GBPS
    return {
        "schema": 1,
        "sources": {
            src: {
                "kind": "bench",
                "label": "bench.py run",
                "date": "2026-12-20",
                "started": "2026-12-20T00:00:00+00:00",
                "environment": env,
            }
        },
        "records": records,
    }


def _payload(html: str) -> dict:
    return json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])


class TestRenderE2E(unittest.TestCase):
    """render.py --e2e: benchmarks/e2e/collect.py's JSON on its own page."""

    def test_page_data(self):
        e2e = _e2e()
        data, warnings = render.build([], e2e=e2e)
        self.assertEqual(warnings, [])
        cases = data["e2e"]["cases"]
        self.assertEqual(
            [c["case"] for c in cases], ["qwen3_6_35b_a3b", "llama3_8b", "qwen3_14b"]
        )
        # Everything collect.py wrote but the machine and the GPU a case ran
        # on (its UUID and its index).
        for got, want in zip(cases, e2e["cases"]):
            self.assertNotIn("host", got)
            self.assertEqual(got, _public(want))
        self.assertNotIn("GPU-1234abcd", json.dumps(data))
        self.assertNotIn("gpu_index", json.dumps(data))
        self.assertEqual(data["e2e"]["kernels"], e2e["kernels"])
        self.assertEqual(e2e["cases"][0]["host"], "machine-17")  # input untouched
        self.assertEqual(e2e["cases"][0]["native"]["gpu_uuid"], "GPU-1234abcd")

    def test_html_inlines_the_e2e_data(self):
        html = render.render(render.build([], e2e=_e2e())[0])
        parsed = _payload(html)
        self.assertEqual(parsed["e2e"], render.e2e_data(_e2e()))
        self.assertEqual(
            parsed["e2e"]["cases"][0]["bitwise"]["loss_first_mismatch"]["step"], 3
        )
        self.assertNotIn("machine-17", html)
        self.assertIn("End-to-end: native eager vs kernel overrides", html)

    def test_without_e2e_the_data_is_unchanged(self):
        with_e2e, _ = render.build([], e2e=_e2e())
        without, warnings = render.build([])
        self.assertEqual(warnings, [])
        self.assertNotIn("e2e", without)
        self.assertNotIn("e2e", _payload(render.render(without)))
        del with_e2e["e2e"]
        for d in (with_e2e, without):
            d.pop("generated")
        self.assertEqual(with_e2e, without)

    def test_unknown_op_warns(self):
        e2e = _e2e()
        e2e["kernels"]["some_point"] = "no_such_op"
        _, warnings = render.build([], e2e=e2e)
        self.assertEqual(warnings, ["e2e: no interface for kernel ops no_such_op"])

    def test_unknown_schema_raises(self):
        with self.assertRaises(ValueError):
            render.build([], e2e=dict(_e2e(), schema="e2e/2"))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run = tmp / "run.json"
            run.write_text(json.dumps({"schema": 1, "sources": {}, "records": []}))
            (tmp / "e2e.json").write_text(json.dumps(_e2e()))
            script = ROOT / "benchmarks" / "dashboard" / "render.py"
            for args, want in (([], False), (["--e2e", str(tmp / "e2e.json")], True)):
                out = tmp / "page.html"
                subprocess.run(
                    [sys.executable, str(script), str(run), "-o", str(out), *args],
                    check=True,
                    capture_output=True,
                )
                self.assertEqual("e2e" in _payload(out.read_text()), want, args)


@unittest.skipUnless(shutil.which("node"), "needs node")
class TestTemplateScript(unittest.TestCase):
    """The page's inline script, in node: it parses, and the e2e page's data
    logic reads collect.py's JSON."""

    def setUp(self):
        html = (ROOT / "benchmarks" / "dashboard" / "template.html").read_text()
        script = html.split("<script>\n", 1)[1].split("</script>", 1)[0]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.script = Path(tmp.name) / "page.js"
        self.script.write_text(script)

    def _node(self, code: str) -> dict:
        out = subprocess.run(
            ["node", "-e", code, str(self.script)],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(out.stdout)

    def test_parses(self):
        subprocess.run(["node", "--check", str(self.script)], check=True)

    def test_e2e_logic(self):
        e2e = render.e2e_data(_e2e())
        got = self._node(
            "const P = require(process.argv[1]);"
            f"const E = {json.dumps(e2e)};"
            "const ov = P.e2eOverrides(E);"
            "const old = (calls, steps) => ({ overrides_called: calls, kernels: { steps } });"
            "console.log(JSON.stringify({"
            " bitwise: E.cases.map(c => P.e2eBitwise(c.bitwise)),"
            " bitwiseOld: P.e2eBitwise({ checked: false, reason: 'not run' }),"
            " attribution: P.e2eAttribution(E, E.cases[0]).map(r => [r.name, r.op, r.calls, !!r.missing, r.error || null]),"
            " overrides: [...ov.values()].map(o => [o.name, o.op, o.noKernel, o.uses.map(u => [u.case.case, !!u.row])]),"
            " known: E.cases.map(P.e2eCallsKnown),"
            " noOverride: E.cases.map(P.e2eNoOverride),"
            " models: [...P.e2eModels([...E.cases, Object.assign({}, E.cases[0], { case: 'qwen3_6_35b_a3b_t2' })])]"
            ".map(([m, cs]) => [m, cs.map(c => c.case)]),"
            " noOverrideOld: [P.e2eNoOverride(old({}, 8)), P.e2eNoOverride(old({}, 0)), P.e2eNoOverride(old({ a: 1 }, 8))],"
            " size: P.e2eSizeFields(E.cases[0].training),"
            " spread: E.cases.map(c => P.e2eSpread(c.native, E.warmup_steps)),"
            " spreadOld: P.e2eSpread({ step_ms_all: [9, 8, 7, 3, 1, 2] }),"
            " fmt: [P.fmtMs(1631.6), P.fmtMs(-6.83), P.fmtGain(-2.04), P.fmtDelta(0.001, 2), P.fmtDelta(-1.31, 2)],"
            " fellBack: P.e2eAttribution(E, E.cases[0]).map(r => r.fallback && P.e2eFallbackText(r.fallback)),"
            " fellBackNames: E.cases.map(P.e2eFallbackNames),"
            " fellBackUses: [...ov.values()].map(o => o.uses.map(u => !!u.fallback)),"
            " signatures: Object.values(E.cases[0].fallbacks).map(f => P.e2eSignatureText(f.signatures[0])),"
            " noFallback: [P.e2eFallback(E.cases[1], 'moe_router_topk'),"
            "  P.e2eFallback({ fallbacks: { a: { calls: 4, native: 0, backward: 0 } } }, 'a')],"
            " noise: E.cases.map(P.e2eNoise),"
            " within: [...E.cases[0].attribution.map(P.e2eWithinNoise), P.e2eWithinNoise(E.cases[0]),"
            "  P.e2eWithinNoise({ gain_within_noise: true }), P.e2eWithinNoise(null)],"
            " noiseTip: P.e2eNoiseTip(E.cases[0]),"
            " source: [...E.cases[0].attribution.map(P.e2eGainSource), P.e2eGainSource(null)],"
            " fmtNoise: [P.fmtNoise(0.354), P.fmtNoise(1.25)],"
            "}));"
        )
        differs = lambda bad, steps, missing=(): dict(
            kind="differs", bad=bad, missing=list(missing), steps=steps
        )
        self.assertEqual(
            got["bitwise"],
            [
                # The deterministic pair decides, as default mode didn't
                # reproduce; default mode differs too (which proves nothing).
                dict(
                    differs(["loss"], 4),
                    mode="deterministic",
                    modeReason="default mode doesn't reproduce: native vs "
                    "native.rep2: grad norm differs at step 1",
                    **{"def": differs(["loss", "grad_norm"], 6)},
                ),
                # The kernel run stopped at step 2.
                {
                    "kind": "diverged",
                    "diverged": {
                        "step": 2,
                        "run": "kernels",
                        "error": "RuntimeError: non-finite loss",
                    },
                    "steps": 2,
                    "mode": "deterministic",
                    "def": {
                        "kind": "unchecked",
                        "reason": "exit 1 (see run_graphs1.log)",
                    },
                },
                # This rank records no loss: a bitwise claim needs both the
                # loss and the grad norm, so neither pair can decide.
                {
                    "kind": "unchecked",
                    "reason": "this rank records no loss; a bitwise check needs both",
                    "mode": "default",
                    "detReason": "RuntimeError: no deterministic kernel",
                    "def": {
                        "kind": "unchecked",
                        "reason": "this rank records no loss; a bitwise check needs both",
                    },
                },
            ],
        )
        # JSON from before "mode": the deterministic pair's.
        self.assertEqual(
            got["bitwiseOld"],
            {"kind": "unchecked", "reason": "not run", "mode": "deterministic"},
        )
        # collect.py's rows ("not run": not measured, not a failure).
        self.assertEqual(
            got["attribution"],
            [
                ["moe_router_topk", "moe_router_topk", 40, False, None],
                ["offset_rmsnorm", "offset_rmsnorm", 16, False, None],
                [
                    "qwen3_5_attn_output_gate",
                    "attn_output_gate",
                    20,
                    False,
                    "RuntimeError: boom",
                ],
                [
                    "moe_weighted_gather_sum",
                    "moe_weighted_gather_sum",
                    80,
                    True,
                    "not run",
                ],
            ],
        )
        q = "qwen3_6_35b_a3b"
        self.assertEqual(
            got["overrides"],
            [
                ["moe_router_topk", "moe_router_topk", False, [[q, True]]],
                ["offset_rmsnorm", "offset_rmsnorm", False, [[q, True]]],
                ["qwen3_5_attn_output_gate", "attn_output_gate", False, [[q, True]]],
                [
                    "moe_weighted_gather_sum",
                    "moe_weighted_gather_sum",
                    False,
                    [[q, False]],
                ],
                ["gpt_oss_attention_sink_rescale", None, True, [[q, False]]],
            ],
        )
        # Calls are unknown when the kernel run ran no step; a case calling no
        # override shows no gain. JSON from before no_override_called: the
        # same from the calls, only when they were counted.
        self.assertEqual(got["known"], [True, False, True])
        self.assertEqual(got["noOverride"], [False, False, True])
        # Grouped by model in collection order (the page's case table).
        self.assertEqual(
            got["models"],
            [
                ["Qwen3.6 35B-A3B", ["qwen3_6_35b_a3b", "qwen3_6_35b_a3b_t2"]],
                ["Llama 3 8B", ["llama3_8b"]],
                ["Qwen3 14B", ["qwen3_14b"]],
            ],
        )
        self.assertEqual(got["noOverrideOld"], [True, False, False])
        self.assertEqual(
            got["size"], [["num_tokens_per_microbatch_per_dp_rank", 16384]]
        )
        self.assertEqual(
            got["spread"],
            [
                {"n": 3, "min": 990.0, "max": 1010.0},
                {"n": 3, "min": 1836.0, "max": 3000.0},
                {"n": 3, "min": 999.0, "max": 1001.0},
            ],
        )
        self.assertEqual(got["spreadOld"], {"n": 3, "min": 1, "max": 3})
        self.assertEqual(
            got["fmt"], ["1,632", "\u22126.8", "\u22122.0%", "0.00", "\u22121.31"]
        )
        # Overrides whose bound kernel ran native's code: in red on their
        # rows, with the input signatures.
        self.assertEqual(
            got["fellBack"],
            [
                "fell back to native in 30 of 120 calls",
                None,
                "backward ran native's ops in 2 calls",
                None,
            ],
        )
        self.assertEqual(
            got["fellBackNames"],
            [["moe_router_topk", "qwen3_5_attn_output_gate"], [], []],
        )
        self.assertEqual(
            got["fellBackUses"], [[True], [False], [True], [False], [False]]
        )
        self.assertEqual(
            got["signatures"],
            [
                "forward, 30 calls, from step 1: scores_TE=fp32[4096, 64] stride (1, 4096), top_k=8",
                "backward, 2 calls: tangent_0=bf16[4096, 2048] stride (1, 4096)",
            ],
        )
        self.assertEqual(got["noFallback"], [None, None])
        # The noise floor, drift and GPU; older JSON (no fields) has none.
        self.assertEqual(
            got["noise"],
            [
                {
                    "floor": 6.0,
                    "drift": True,
                    "pairing": "same_gpu",
                    "text": "\u00b16.0%",
                },
                {
                    "floor": None,
                    "drift": False,
                    "pairing": None,
                    "text": None,
                },
                {
                    "floor": None,
                    "drift": False,
                    "pairing": "unpaired",
                    "text": None,
                },
            ],
        )
        self.assertEqual(got["within"], [True, False, False, False, False, True, False])
        # Where a gain comes from, on hover: the profiles (an upper bound), or
        # a one-override run and why the profiles couldn't give it; nothing
        # for rows from before the profiles.
        source = got["source"]
        self.assertTrue(source[0].startswith("Measured: "))
        self.assertIn("can't attribute it: host-bound: 30%", source[0])
        self.assertTrue(source[1].startswith("From the profiled step"))
        self.assertIn("99% of its native device time queued", source[1])
        self.assertIn("An upper bound", source[1])
        self.assertEqual(source[2:], [None, None, None])
        self.assertTrue(
            got["noiseTip"].startswith("within this case's noise (\u00b16.0%)")
        )
        self.assertEqual(got["fmtNoise"], ["\u00b10.35%", "\u00b11.3%"])

    def test_attribution_summary(self):
        e2e = render.e2e_data(_e2e_profiled())
        old = render.e2e_data(_without_profiles(_e2e()))
        kern = render.e2e_data(_e2e_profiled(kernels=True))
        got = self._node(
            "const P = require(process.argv[1]);"
            f"const E = {json.dumps(e2e)}, O = {json.dumps(old)}, K = {json.dumps(kern)};"
            "const S = P.e2eAttributionSummary(E, E.cases[0]);"
            "console.log(JSON.stringify({"
            " rows: S.rows.map(r => r.name), counted: S.counted, untrusted: S.untrusted,"
            " sum: [S.sumMs, S.sumPct], measured: [S.measuredMs, S.measuredPct], gap: S.gapPct,"
            " change: S.change, phases: S.phases,"
            " segments: S.segments.map(s => [s.names, s.muted, s.other]),"
            " within: E.cases[0].attribution.map(P.e2eAttributedWithinNoise),"
            " old: O.cases.map(c => P.e2eAttributionSummary(O, c)),"
            " fmt: [P.fmtPct2(3.4249), P.fmtPct2(-0.004), P.fmtMs1(1234.56), P.fmtMs1(-0.04), P.fmtMs1(null)],"
            f" short: {json.dumps(list(_KERNEL_NAMES))}.map(P.shortKernelName),"
            " kernels: [P.e2eAttributionSummary(E, E.cases[0]).kernels,"
            "  P.e2eAttributionSummary(K, K.cases[0]).kernels],"
            "}));"
        )
        names = [name for name, *_ in _PROFILED_ROWS]
        # every override by saved time; the host-bound two don't count
        self.assertEqual(got["rows"], names)
        self.assertEqual((got["counted"], got["untrusted"]), (7, 2))
        self.assertAlmostEqual(got["sum"][0], 780.0)
        self.assertAlmostEqual(got["sum"][1], 7.8)
        self.assertEqual(got["measured"], [700.0, 7.0])
        self.assertAlmostEqual(got["gap"], -0.8)
        self.assertEqual((got["change"], got["phases"]), (120.0, True))
        self.assertEqual(
            got["segments"],
            [[[n], n == "moe_router_topk", False] for n in names[:5]]
            + [[["gdn_gate", "mask_padded_routes"], False, True]],
        )
        self.assertEqual(
            got["within"],
            [
                r == "moe_router_topk"
                for r in [r["name"] for r in e2e["cases"][0]["attribution"]]
            ],
        )
        self.assertEqual(got["old"], [None, None, None])  # no profiles: as before
        self.assertEqual(got["fmt"], ["3.42%", "0.00%", "1,234.6", "0.0", "\u2013"])
        # kernel names for display: no "void ", template arguments or
        # parameters; a template keeps its first argument that names something
        self.assertEqual(got["short"], list(_KERNEL_NAMES.values()))
        self.assertEqual(got["kernels"], [False, True])

    def test_roofline_logic(self):
        # The share of the DRAM roofline per case and over cases; fwd + bwd
        # weighs the passes by bytes.
        code = (
            "const P = require(process.argv[1]);"
            "const run = D => {"
            " const M = P.makeModel(D), src = Object.keys(D.sources)[0];"
            " const pick = s => { const r = M.pickRoof('swiglu', 16384, 'fwd+bwd', null, s);"
            "  return [r.n, r.geo, r.min, r.minCase, r.max, r.maxCase]; };"
            " return {"
            "  roof: ['fwd', 'bwd', 'fwd+bwd'].map(p => M.roof('swiglu', src, 'A', 16384, 'inductor_triton', p)),"
            "  bytes: ['fwd', 'bwd', 'fwd+bwd'].map(p => M.bytes('swiglu', src, 'A', 16384, 'inductor_triton', p)),"
            "  kernel: pick('inductor_triton'), compile: pick('torch.compile'),"
            "  fwd: M.pickRoof('swiglu', 16384, 'fwd', null, 'inductor_triton').geo,"
            "  speedup: M.pick('swiglu', 16384, 'fwd+bwd', 'torch.compile', null, 'inductor_triton').geo,"
            "  ceiling: M.ceiling(src),"
            "  none: M.pickRoof('swiglu', 4096, 'fwd+bwd', null, 'inductor_triton'),"
            " }; };"
            "const D = JSON.parse(process.argv[2]), Dnopeak = JSON.parse(process.argv[3]);"
            "console.log(JSON.stringify({ peak: run(D), nopeak: run(Dnopeak),"
            " fmt: [P.fmtRoof(2.46), P.fmtRoof(73.4), P.fmtRoof(9.96), P.fmtBytes(64e6), P.fmtBytes(1.5e9)],"
            " median: [P.median([3, 1, 2]), P.median([4, 1, 2, 3]), P.median([])],"
            " modes: P.MODES }));"
        )
        data = []
        for peak in (True, False):
            run = _roof_run(peak)
            data.append(
                json.dumps(
                    {
                        "ops": {"swiglu": {}},
                        "sources": run["sources"],
                        "records": run["records"],
                    }
                )
            )
        out = subprocess.run(
            ["node", "-e", code, str(self.script), *data],
            check=True,
            capture_output=True,
            text=True,
        )
        got = json.loads(out.stdout)
        peak = got["peak"]
        # Case A: fwd 80% in 10 µs and bwd 40% in 30 µs move 64 MB and 96 MB:
        # 160 MB in 40 µs is 50% of 8000 GB/s, not the passes' mean, 60%.
        for want, have in zip([80.0, 40.0, 50.0], peak["roof"]):
            self.assertAlmostEqual(have, want)
        for want, have in zip([64e6, 96e6, 160e6], peak["bytes"]):
            self.assertAlmostEqual(have / 1e6, want / 1e6)
        # Over cases: the geomean (B is 65%), the lowest and highest case.
        n, geo, lo, lo_case, hi, hi_case = peak["kernel"]
        self.assertEqual((n, lo_case, hi_case), (2, "A", "B"))
        self.assertAlmostEqual(geo, (50 * 65) ** 0.5)
        self.assertAlmostEqual(lo, 50.0)
        self.assertAlmostEqual(hi, 65.0)
        self.assertAlmostEqual(peak["compile"][1], (25 * 32.5) ** 0.5)
        # Same bytes per case: the two geomean shares are the geomean speedup
        # apart.
        self.assertAlmostEqual(peak["speedup"], 2.0)
        self.assertAlmostEqual(peak["kernel"][1] / peak["compile"][1], peak["speedup"])
        self.assertAlmostEqual(peak["fwd"], (80 * 20) ** 0.5)
        self.assertAlmostEqual(peak["ceiling"], 87.5)
        self.assertIsNone(peak["none"])
        # A run without its peak: the same shares (the peak cancels), bytes in
        # units of the peak, no ceiling.
        for want, have in zip(peak["roof"], got["nopeak"]["roof"]):
            self.assertAlmostEqual(have, want)
        self.assertAlmostEqual(got["nopeak"]["kernel"][1], peak["kernel"][1])
        self.assertIsNone(got["nopeak"]["ceiling"])
        self.assertEqual(got["fmt"], ["2.5%", "73%", "10%", "64.0 MB", "1.5 GB"])
        self.assertEqual(got["median"], [2, 2.5, None])
        self.assertEqual(got["modes"], ["compile", "native", "roofline"])

    def test_rl_kernel_timing(self):
        # A case's comparison on the kernels' device time where each backend
        # has it (RL records only), else on GPU time for all of its backends.
        run = _rl_kernel_run(drop=(("B", "native"),))
        # A training record's kernel time (bench.py writes none): ignored.
        train = run["records"][0]
        self.assertEqual((train["tokens"], train["metric"]), (16384, "gpu_us"))
        run["records"].append(dict(train, metric="kernel_us", value=1.0))
        code = (
            "const P = require(process.argv[1]), D = JSON.parse(process.argv[2]);"
            "const M = P.makeModel(D), src = Object.keys(D.sources)[0];"
            "const at = [['A', 256], ['B', 256], ['A', 16384]];"
            "const each = f => at.map(([cs, t]) => f(cs, t));"
            "console.log(JSON.stringify({"
            " timing: each((cs, t) => M.timing('swiglu', src, cs, t, 'fwd')),"
            " untimed: each((cs, t) => M.untimed('swiglu', src, cs, t, 'fwd')),"
            " fellBack: each((cs, t) => M.fellBack('swiglu', src, cs, t, 'fwd')),"
            " value: each((cs, t) => M.value('swiglu', src, cs, t, 'inductor_triton', 'fwd')),"
            " roof: each((cs, t) => M.roof('swiglu', src, cs, t, 'inductor_triton', 'fwd')),"
            " pick: ['torch.compile', 'native'].map(b => M.pick('swiglu', 256, 'fwd', b, null, 'inductor_triton'))"
            "  .map(r => [r.geo, r.nKernel, r.nFellBack]),"
            # the page's training view: kernel times off
            " off: (M2 => [M2.timing('swiglu', src, 'A', 256, 'fwd'), M2.fellBack('swiglu', src, 'B', 256, 'fwd'),"
            "  M2.value('swiglu', src, 'A', 256, 'inductor_triton', 'fwd')])(P.makeModel(D, { kernelTime: () => false })),"
            "}));"
        )
        data = {"ops": {"swiglu": {}}, **run}
        got = self._node_args(code, json.dumps(data))
        self.assertEqual(got["timing"], ["kernel", "gpu", "gpu"])
        self.assertEqual(
            got["untimed"],
            [[], ["native"], ["native", "torch.compile", "inductor_triton"]],
        )
        self.assertEqual(got["fellBack"], [False, True, False])
        self.assertEqual(got["value"], [2.0, 10.0, 60.0])
        self.assertEqual(got["roof"], [60.0, 40.0, 2.0])
        (geo_c, nk_c, fb_c), (geo_n, nk_n, fb_n) = got["pick"]
        self.assertAlmostEqual(geo_c, (1.5 * 2.5) ** 0.5)  # A 3/2, B 25/10
        self.assertAlmostEqual(geo_n, (2.0 * 4.0) ** 0.5)  # A 4/2, B 40/10
        self.assertEqual((nk_c, fb_c, nk_n, fb_n), (1, 1, 1, 1))
        self.assertEqual(got["off"], ["gpu", False, 6.0])

    def _node_args(self, code: str, *args: str) -> dict:
        out = subprocess.run(
            ["node", "-e", code, str(self.script), *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(out.stdout)


# A minimal DOM for the page's UI script in node: elements with attributes,
# children and text; enough to render the e2e pages and read them back.
_DOM_SHIM = r"""
const fs = require("fs");
const [script, dataPath, hash] = process.argv.slice(2);
class Txt { constructor(t) { this.textContent = String(t); this.children = []; } }
class Elem {
  constructor(tag) {
    this.tagName = tag; this.attrs = {}; this.children = []; this.style = {}; this.dataset = {};
    this.className = ""; this.hidden = false; this._text = null;
    this.classList = { contains: c => this.className.split(/\s+/).includes(c) };
  }
  setAttribute(k, v) { if (k === "class") this.className = String(v); else this.attrs[k] = String(v); }
  getAttribute(k) { return k === "class" ? this.className : k in this.attrs ? this.attrs[k] : null; }
  get title() { return this.attrs.title || ""; }
  appendChild(c) { this.children.push(c); c.parentNode = this; return c; }
  replaceChildren(...cs) { this._text = null; this.children = []; for (const c of cs) this.appendChild(typeof c === "string" ? new Txt(c) : c); }
  remove() { if (this.parentNode) this.parentNode.children = this.parentNode.children.filter(x => x !== this); }
  addEventListener() {}
  get textContent() { return this._text != null ? this._text : this.children.map(c => c.textContent).join(""); }
  set textContent(v) { this._text = String(v); this.children = []; }
  querySelector() { return null; }
  getBoundingClientRect() { return { width: 0, height: 0, left: 0, top: 0, right: 0, bottom: 0 }; }
  focus() {}
  setSelectionRange() {}
}
const ids = {};
for (const id of ["root", "theme", "subtitle", "tabs", "filters", "view", "tooltip", "data"]) ids[id] = new Elem("div");
ids.data.textContent = fs.readFileSync(dataPath, "utf8");
global.document = { getElementById: id => ids[id] || null, createElement: t => new Elem(t),
  createElementNS: (ns, t) => new Elem(t), createTextNode: t => new Txt(t), documentElement: new Elem("html"), activeElement: null };
global.window = { addEventListener() {}, scrollTo() {}, innerWidth: 1400, innerHeight: 900 };
global.location = { hash };
global.history = { pushState(a, b, h) { location.hash = h; }, replaceState(a, b, h) { location.hash = h; } };
global.matchMedia = () => ({ matches: false, addEventListener() {} });
global.getComputedStyle = () => ({ getPropertyValue: () => "#888888" });
require(script);
const els = [];
(function walk(n) {
  if (!(n instanceof Elem)) return;
  if (n.title || n.className) els.push([n.tagName, n.className, n.title, n.textContent]);
  n.children.forEach(walk);
})(ids.view);
console.log(JSON.stringify({ text: ids.view.textContent, tabs: ids.tabs.textContent, els }));
"""


@unittest.skipUnless(shutil.which("node"), "needs node")
class TestE2EPageRender(unittest.TestCase):
    """The e2e pages, rendered in node against a minimal DOM: the noise floor,
    drift flag, no GPU index, and gains within noise grayed out."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        html = (ROOT / "benchmarks" / "dashboard" / "template.html").read_text()
        (tmp / "page.js").write_text(
            html.split("<script>\n", 1)[1].split("</script>", 1)[0]
        )
        (tmp / "shim.js").write_text(_DOM_SHIM)
        data, _ = render.build([], e2e=_e2e())
        (tmp / "data.json").write_text(json.dumps(data))
        # older data: no priority ranks
        e2e = _e2e()
        for c in e2e["cases"]:
            c.pop("priority", None)
        (tmp / "data_no_priority.json").write_text(
            json.dumps(render.build([], e2e=e2e)[0])
        )
        # older data: no profiles, one-override runs alone
        (tmp / "data_old.json").write_text(
            json.dumps(render.build([], e2e=_without_profiles(_e2e()))[0])
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _render(self, hash_: str, data: str = "data.json") -> dict:
        tmp = Path(self.tmp.name)
        out = subprocess.run(
            [
                "node",
                str(tmp / "shim.js"),
                str(tmp / "page.js"),
                str(tmp / data),
                hash_,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(out.stdout)

    def _find(self, page, cls=None, text=None, title=None):
        return [
            e
            for e in page["els"]
            if (cls is None or cls in e[1].split())
            and (text is None or e[3] == text)
            and (title is None or e[2].startswith(title))
        ]

    def test_cases_table(self):
        page = self._render("#/e2e")
        self.assertIn("Noise", page["text"])
        # the cases' cuDNN versions (the third case's run didn't record it)
        self.assertIn("cuDNN 9.29.0 (2 cases), not recorded (1 case)", page["text"])
        # the floor in red, the drift flag, and no GPU index
        self.assertTrue(self._find(page, "bad", "\u00b16.0%", "Noise floor"))
        self.assertTrue(
            self._find(page, "bad", "\u26a0 drift", "The repeats on this GPU")
        )
        self.assertFalse(self._find(page, "muted", "GPU 2"))
        # older runs: unpaired, no floor
        self.assertTrue(self._find(page, "muted", "unpaired", "Older runs"))
        # a gain within noise: gray, the noise on hover ("By override")
        noisy = "within this case's noise (\u00b16.0%)"
        self.assertTrue(self._find(page, "muted", "100 ms \u00b7 10.0%", noisy))
        self.assertNotIn("GPU-1234abcd", json.dumps(page))
        # the priority configs have their own tab; this one is as without them
        self.assertEqual(page["tabs"], "KernelsEnd-to-endEnd-to-end (Pri)")
        old = self._render("#/e2e", "data_no_priority.json")
        self.assertEqual(old["tabs"], "KernelsEnd-to-end")
        self.assertEqual(page["text"], old["text"])

    def test_priority_tab(self):
        page = self._render("#/e2e/priority")
        t = page["text"]
        # the priority cases alone, by rank, and the geomean over them
        self.assertNotIn("Llama 3 8B", t)
        self.assertLess(t.index("Qwen3 14B"), t.index("Qwen3.6 35B-A3B"))
        self.assertIn("Geomean end-to-end speedup, priority configs1.25\u00d7", t)
        self.assertIn("1 priority config, one per config", t)
        # older data: no such tab, its link shows every case
        old = self._render("#/e2e/priority", "data_no_priority.json")
        self.assertIn("Llama 3 8B", old["text"])

    def test_case_page(self):
        page = self._render("#/e2e/case/qwen3_6_35b_a3b")
        self.assertIn("cuDNN9.29.0", page["text"])  # the config card's row
        self.assertNotIn(
            "native and the kernel overrides on the same GPU", page["text"]
        )
        # older data: one override at a time, a gain within noise in gray
        page = self._render("#/e2e/case/qwen3_6_35b_a3b", "data_old.json")
        noisy = "within this case's noise (\u00b16.0%)"
        self.assertEqual(
            [e[3] for e in self._find(page, "muted", title=noisy)], ["100", "10.0%"]
        )
        self.assertFalse(self._find(page, "slower", "100"))
        self.assertIn("Attribution: one override at a time", page["text"])
        self.assertNotIn("Step with only it", page["text"])
        self.assertIn(
            "gains within twice the case's noise floor (\u00b16.0%) in gray",
            page["text"],
        )
        # the step card: floor, drift (no GPU index), each run's median
        page = self._render("#/e2e/case/qwen3_6_35b_a3b")
        self.assertIn("noise floor \u00b16.0% \u00b7 \u26a0 drift", page["text"])
        self.assertNotIn("GPU 2", page["text"])
        self.assertTrue(self._find(page, "muted", "1,000, 1,004"))
        self.assertNotIn("index 2", page["text"])
        self.assertNotIn("Step with only it", page["text"])

    def test_override_page(self):
        noisy = "within this case's noise (\u00b16.0%)"
        old = self._render("#/e2e/override/moe_router_topk", "data_old.json")
        self.assertEqual(
            [e[3] for e in self._find(old, "muted", title=noisy)], ["100", "10.0%"]
        )
        # with the profiles: its one-override run (the profiles can't
        # attribute it) in gray, its source after the noise; the profile's
        # figure not used
        page = self._render("#/e2e/override/moe_router_topk")
        self.assertEqual(
            [e[3] for e in self._find(page, "muted", title=noisy)], ["+10.00%"]
        )
        self.assertIn("Measured: ", self._find(page, "muted", title=noisy)[0][2])
        self.assertTrue(self._find(page, "muted", "not used: host-bound"))
        page = self._render("#/e2e/override/offset_rmsnorm")
        self.assertNotIn("Step with only it", page["text"])
        tip = self._find(page, text="5.00%", title="offset_rmsnorm: saves 50.0 ms")
        self.assertTrue(tip)
        self.assertIn("From the profiled step", tip[0][2])

    def test_profiled_attribution(self):
        page = self._render("#/e2e/case/qwen3_6_35b_a3b")
        self.assertIn(
            "from the profiled step of the timing runs (CUDA graphs on)",
            page["text"],
        )
        # the profiled row: its saved time and share, the source on hover
        self.assertTrue(
            self._find(page, text="5.00%", title="offset_rmsnorm: saves 50.0 ms")
        )
        # no one-override column: the run's gain under the row it gives (the
        # profiles can't attribute it), and no noise next to a profiled share
        self.assertNotIn("One-override run", page["text"])
        self.assertIn("not used: host-boundone-override run: +10.00%", page["text"])
        self.assertNotIn("5.00% \u00b1", page["text"])
        # "By override" on both e2e tabs: the chip says where its gain comes from
        for tab in ("#/e2e", "#/e2e/priority"):
            chip = self._find(self._render(tab), "chip", title="Qwen3.6 35B-A3B")
            self.assertTrue(any("From the profiled step" in e[2] for e in chip), tab)

    def test_bitwise_verdict_source_on_hover(self):
        # Both e2e tabs: the bitwise tag says which runs gave the verdict, and
        # why the deterministic runs were needed.
        why = (
            "Verdict from the deterministic runs: default mode doesn't reproduce: "
            "native vs native.rep2: grad norm differs at step 1"
        )
        for tab in ("#/e2e", "#/e2e/priority"):
            tags = self._find(self._render(tab), "prop", title="Loss not bitwise")
            self.assertTrue(tags, tab)
            self.assertTrue(all(why in e[2] for e in tags), tab)
        page = self._render("#/e2e/case/qwen3_6_35b_a3b")
        self.assertIn("Decides because default mode doesn't reproduce", page["text"])


def _dom_page(page: Path, hash_: str, steps: str) -> dict:
    """Loads ``page`` at ``hash_`` on tests/dashboard_dom.js and runs ``steps``
    (JS with ``page``, ``text``, ``all`` in scope), which sets ``out``."""
    code = (
        "const fs = require('fs');"
        f"const {{ loadPage }} = require({json.dumps(str(ROOT / 'tests' / 'dashboard_dom.js'))});"
        f"const page = loadPage(fs.readFileSync(process.argv[1], 'utf8'), {json.dumps(hash_)});"
        "const text = n => (n ? page.text(n) : null);"
        "const all = (sel, root) => (root || page.view).querySelectorAll(sel).map(text);"
        "const out = {};"
        f"{steps};"
        "console.log(JSON.stringify(out));"
    )
    res = subprocess.run(
        ["node", "-e", code, str(page)], check=True, capture_output=True, text=True
    )
    return json.loads(res.stdout)


@unittest.skipUnless(shutil.which("node"), "needs node")
class TestE2EAttributionView(unittest.TestCase):
    """A case's attribution from the timing runs' profiles, rendered on
    tests/dashboard_dom.js: the summary line, the bar of gains by override
    (muted within noise, the gap to the measured gain), the table by saved
    time with its totals and one-override fallbacks, on the case page, in
    the cases list of both e2e tabs and on an override's page; data without
    profiles as before."""

    CASE = "#/e2e/case/qwen3_5_397b_a17b_dist_moe_tp2_ep64"
    # the table's rows: [name, native, kernel, saved, attributed]
    ROWS = (
        "out.rows = page.view.querySelector('table.atable').querySelector('tbody')"
        ".children.map(tr => tr.children.map(text));"
    )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _page(self, e2e: dict, hash_: str, steps: str) -> dict:
        page = self.tmp / "page.html"
        page.write_text(render.render(render.build([], e2e=e2e)[0]))
        return _dom_page(page, hash_, steps)

    def test_summary_line_and_bar(self):
        got = self._page(
            _e2e_profiled(),
            self.CASE,
            "const bar = page.view.querySelector('div.abar');"
            "out.line = all('div.aline')[0];"
            "out.gapTip = page.find(n => text(n).startsWith('unattributed')).getAttribute('title');"
            "out.parts = bar.querySelectorAll('span.part').map(n => [n.className, n.attrs.style, n.attrs.title]);"
            "out.gap = bar.querySelector('span.gap').attrs.style;"
            "out.mark = [bar.querySelector('span.mark').attrs.style, bar.querySelector('span.mark').attrs.title];"
            "out.legend = all('div.legend')[0];",
        )
        self.assertEqual(
            got["line"],
            "measured 7.00% \u00b10.20% \u00b7 attributed 7.80% (7 overrides; 2 more the "
            "profiles can't attribute) \u00b7 unattributed \u22120.80 points: the other "
            "kernels slowed (clock under the power cap) \u00b7 host sync 0.00% \u00b7 "
            "not checked RuntimeError: no deterministic backward; default mode doesn't "
            "reproduce: native vs native.rep2: loss differs at step 1",
        )
        # the kernels that changed, largest first
        self.assertTrue(
            got["gapTip"].startswith("The step gained 0.80 points less than")
        )
        self.assertIn("changed by +120.0 ms per step", got["gapTip"])
        self.assertIn(
            "+90.0  gemm_x\n  +40.0  flex_attn\n  \u221210.0  add", got["gapTip"]
        )
        # the five largest attributed gains, then the rest as one; the third
        # within its noise (1.00 < 2 x 0.60): gray. Widths of the 7.8% sum.
        parts = got["parts"]
        self.assertEqual(
            [p[0] for p in parts],
            ["part", "part", "part noise", "part", "part", "part other"],
        )
        self.assertEqual(
            [p[1] for p in parts],
            [
                "left:0.00%;width:38.46%",
                "left:38.46%;width:25.64%",
                "left:64.10%;width:12.82%",
                "left:76.92%;width:10.26%",
                "left:87.18%;width:6.41%",
                "left:93.59%;width:6.41%",
            ],
        )
        self.assertTrue(
            parts[0][2].startswith(
                "offset_rmsnorm: saves 300.0 ms per step, 3.00% of the native step \u00b10.01."
            )
        )
        self.assertIn("From the profiled step", parts[0][2])
        self.assertIn("within its noise", parts[2][2])
        self.assertTrue(parts[3][2].startswith("swiglu: saves 80.0 ms"))
        self.assertIn("one-override run: +0.60%", parts[3][2])
        self.assertEqual(
            parts[5][2],
            "2 other overrides: 50.0 ms, 0.50% of the native step\n"
            "gdn_gate 0.30%\nmask_padded_routes 0.20%",
        )
        # the measured gain's mark, the gap from it to the attributed sum
        self.assertEqual(got["mark"][0], "left:89.74%")
        self.assertIn("saves 7.00% of the native step", got["mark"][1])
        self.assertEqual(got["gap"], "left:89.74%;width:10.26%")
        self.assertIn("within its noise", got["legend"])
        self.assertIn("unattributed gap", got["legend"])

    def test_table_sort_totals_and_fallbacks(self):
        steps = (
            self.ROWS
            + "out.heads = all('th', page.view.querySelector('table.atable'));"
            "const t = page.view.querySelector('table.atable');"
            "out.muted = t.querySelectorAll('span.muted').map(text);"
            "out.bad = t.querySelectorAll('div.bad').map(n => [text(n), n.getAttribute('title')]);"
        )
        got = self._page(_e2e_profiled(), self.CASE, steps)
        self.assertEqual(
            got["heads"],
            [
                "Override",
                "Native fwd / bwd / recompute (ms)",
                "Kernel fwd / bwd / recompute (ms)",
                "Saved (ms)",
                "Attributed (% of step)",
            ],
        )
        rows = got["rows"]
        # every override, by saved time; then the sum of those that count and
        # the measured gain
        self.assertEqual(
            [r[0] for r in rows[:-2]], [name for name, *_ in _PROFILED_ROWS]
        )
        self.assertEqual(
            rows[0],
            [
                "offset_rmsnorm",
                "104.0 / 105.0 / 101.0",
                "4.0 / 5.0 / 1.0",
                "300.0",
                "3.00%",
            ],
        )
        # swiglu's one-override run isn't shown where the profile gives the gain
        self.assertEqual(rows[3][4], "0.80%")
        # the profiles can't attribute these: not used, the one-override run
        # under it instead (gray within the case's noise), or not run yet (red)
        self.assertEqual(
            rows[5][4], "0.40%not used: host-boundone-override run: +0.25%"
        )
        self.assertIn("+0.25%", got["muted"])
        self.assertTrue(rows[8][4].endswith("one-override run: not run"))
        self.assertEqual(
            got["bad"],
            [
                [
                    "one-override run: not run",
                    "Needed: the profiles can't attribute it (host-bound: 20% queued); not run yet",
                ]
            ],
        )
        # within its noise: gray
        self.assertIn("1.00%", got["muted"])
        sum_native = sum(
            ms / 3 + 4 for name, ms, _, why, _ in _PROFILED_ROWS if not why
        )
        self.assertEqual(
            rows[-2],
            [
                "Sum of 7 attributed overrides2 not used: the profiles can't attribute them",
                f"{sum_native:.1f} / {sum_native + 7:.1f} / {sum_native - 21:.1f}",
                "28.0 / 35.0 / 7.0",
                "780.0",
                "7.80%",
            ],
        )
        self.assertEqual(
            rows[-1],
            [
                "Measured: every override togetherthe step times, A/B/A on one GPU",
                "\u2013",
                "\u2013",
                "700.0",
                "7.00% \u00b10.20%",
            ],
        )
        # older data, no phases: the kernel's total
        got = self._page(_e2e_profiled(phases=False), self.CASE, steps)
        self.assertEqual(got["heads"][2], "Kernel (ms)")
        self.assertEqual(got["rows"][0][2], "10.0")
        self.assertEqual(got["rows"][-2][2], "70.0")

    def test_cases_list_expands_on_both_tabs(self):
        for tab in ("#/e2e", "#/e2e/priority"):
            got = self._page(
                _e2e_profiled(),
                tab,
                "const toggle = () => page.button('\u25b8 by override') || page.button('\u25be by override');"
                "out.before = page.view.querySelectorAll('tr.expand').length;"
                "page.click(toggle());"
                "out.expanded = toggle().getAttribute('aria-expanded');"
                "out.detail = page.view.querySelectorAll('tr.expand').map(tr =>"
                " [tr.querySelectorAll('div.abar').length,"
                " tr.querySelector('table.atable').querySelector('tbody').children.length]);"
                "page.click(toggle());"
                "out.after = page.view.querySelectorAll('tr.expand').length;"
                # By override: the profiled gain with its noise, gray within it
                "out.chip = page.findAll(n => n.className === 'chip' && text(n).startsWith('Qwen3.5 397B-A17B 100 ms'))"
                ".map(n => [text(n), n.querySelector('strong').className]);",
            )
            self.assertEqual(got["before"], 0, tab)
            self.assertEqual(got["expanded"], "true", tab)
            self.assertEqual(got["detail"], [[1, 11]], tab)  # 9 overrides + 2 totals
            self.assertEqual(got["after"], 0, tab)
            self.assertEqual(
                got["chip"],
                [["Qwen3.5 397B-A17B 100 ms \u00b7 1.00%", "muted"]],
                tab,
            )

    # The kernels toggles, a toggle, the kernels table's head, rows and the
    # full names on hover, its muted cells, the row above it, the note.
    KERNELS = (
        "const toggles = () => page.findAll(n => n.tagName === 'button' && / kernels$/.test(text(n)));"
        "const kt = () => page.view.querySelector('table.ktable');"
        "const kernels = () => kt() && {"
        " heads: all('th', kt()),"
        " rows: kt().querySelector('tbody').children.map(tr => tr.children.map(text)),"
        " titles: kt().querySelectorAll('span.mono').map(n => n.getAttribute('title')),"
        " muted: kt().querySelectorAll('td.muted').map(n => [text(n), n.getAttribute('title')]),"
        " above: (tr => text(tr.parentNode.children[tr.parentNode.children.indexOf(tr) - 1]"
        ".children[0]))(page.view.querySelector('tr.kexpand')) };"
    )

    def test_kernels_by_phase(self):
        # A row with its kernels expands into native's and the kernel's by
        # phase, below it; rows without kernels have no toggle.
        got = self._page(
            _e2e_profiled(kernels=True),
            self.CASE,
            self.KERNELS
            + "out.toggles = toggles().map(n => [text(n), n.getAttribute('aria-expanded')]);"
            "out.before = kernels();"
            "page.click(toggles()[0]);"
            "out.open = toggles().map(n => [text(n), n.getAttribute('aria-expanded')]);"
            "out.kernels = kernels();"
            "out.src = all('div.src').join(' ');"
            "page.click(toggles()[0]);"
            "out.after = [kernels(), toggles().map(text)];",
        )
        self.assertEqual(got["toggles"], [["\u25b8 kernels", "false"]])
        self.assertIsNone(got["before"])
        self.assertEqual(got["open"], [["\u25be kernels", "true"]])
        k = got["kernels"]
        self.assertEqual(
            k["heads"], ["Phase", "Side", "Kernel", "ms / step", "calls / step"]
        )
        mul, mean = _KERNEL_NAMES[_MUL], _KERNEL_NAMES[_MEAN]
        self.assertEqual(
            k["rows"],
            [
                ["fwd", "native", mul, "60.0", "160"],
                ["", "", mean, "44.0", "80"],
                ["", "kernel", "_forward_kernel", "4.0", "80"],
                ["bwd", "native", mul, "100.0", "80"],
                ["", "", "other kernels (3)", "5.0", "240"],
                ["", "kernel", "_backward_kernel", "5.0", "80"],
                ["recompute", "native", mul, "100.9", "80"],
                ["", "", "Memcpy DtoD (Device -> Device)", "0.07", "80"],
                ["", "kernel", "no kernels"],
            ],
        )
        # the full names on hover
        self.assertEqual(
            k["titles"],
            [_MUL, _MEAN, "_forward_kernel", _MUL, "_backward_kernel", _MUL]
            + ["Memcpy DtoD (Device -> Device)"],
        )
        self.assertIn(
            ["other kernels (3)", "The 3 other kernels of this phase, summed"],
            k["muted"],
        )
        self.assertIn(["no kernels", None], k["muted"])
        self.assertTrue(k["above"].startswith("offset_rmsnorm"), k["above"])
        self.assertIn(
            "\u25b8 kernels: the kernels behind an override's figures", got["src"]
        )
        self.assertEqual(got["after"], [None, ["\u25b8 kernels"]])

    def test_kernels_in_the_cases_list(self):
        # The same in a case's expanded row, on both tabs; still open after
        # the list redraws.
        for tab in ("#/e2e", "#/e2e/priority"):
            got = self._page(
                _e2e_profiled(kernels=True),
                tab,
                self.KERNELS
                + "const by = () => page.button('\u25b8 by override') || page.button('\u25be by override');"
                "page.click(by());"
                "page.click(toggles()[0]);"
                "out.rows = kernels().rows.map(r => r.slice(0, 3));"
                "out.inside = page.view.querySelector('tr.expand').querySelectorAll('table.ktable').length;"
                "page.click(by()); page.click(by());"
                "out.redrawn = [kernels() && kernels().rows.length, toggles().map(text)];",
            )
            self.assertEqual(got["inside"], 1, tab)
            self.assertEqual(
                [r for r in got["rows"] if r[0]],
                [
                    r[:3]
                    for r in [
                        ["fwd", "native", _KERNEL_NAMES[_MUL]],
                        ["bwd", "native", _KERNEL_NAMES[_MUL]],
                        ["recompute", "native", _KERNEL_NAMES[_MUL]],
                    ]
                ],
                tab,
            )
            self.assertIn(["", "kernel", "_backward_kernel"], got["rows"], tab)
            self.assertEqual(got["redrawn"], [9, ["\u25be kernels"]], tab)

    def test_without_kernels_as_before(self):
        # Rows without the kernels (older attribution.json: null) render as
        # rows without the key: no toggle, no note.
        steps = (
            "out.pages = {};"
            "for (const route of ['#/e2e/case/qwen3_5_397b_a17b_dist_moe_tp2_ep64', '#/e2e']) {"
            " page.go(route);"
            " const by = page.button('\u25b8 by override'); if (by) page.click(by);"
            " out.pages[route] = page.serialize(page.view); }"
        )
        null = _e2e_profiled(kernels=True)
        for r in null["cases"][0]["attribution"]:
            r["kernels"] = None
        got = self._page(null, self.CASE, steps)
        want = self._page(_e2e_profiled(), self.CASE, steps)
        self.assertEqual(got, want)
        for html in got["pages"].values():
            for absent in ("\u25b8 kernels", "ktable", "kexpand"):
                self.assertNotIn(absent, html)

    def test_override_page(self):
        got = self._page(
            _e2e_profiled(),
            "#/e2e/override/moe_router_topk",
            self.ROWS + "out.heads = all('th');",
        )
        self.assertEqual(
            got["heads"][:3], ["Model \u00b7 layout", "Calls / step", "Native step, ms"]
        )
        self.assertEqual(got["heads"][-2:], ["Saved (ms)", "Attributed (% of step)"])
        self.assertEqual(
            got["rows"][0][3:],
            [
                "37.3 / 38.3 / 34.3",
                "4.0 / 5.0 / 1.0",
                "100.0",
                "1.00%",
            ],
        )

    def test_data_without_profiles_as_before(self):
        # Every e2e route of the older data: none of the profiles' views, the
        # one-override card and table as they were.
        e2e = _without_profiles(_e2e())
        names = sorted({r["name"] for c in e2e["cases"] for r in c["attribution"]})
        routes = ["#/e2e", "#/e2e/priority"]
        routes += [f"#/e2e/case/{c['case']}" for c in e2e["cases"]]
        routes += [f"#/e2e/override/{n}" for n in names]
        got = self._page(
            e2e,
            "#/e2e",
            f"for (const route of {json.dumps(routes)}) {{"
            " page.go(route);"
            " out[route] = {"
            "  new: ['div.aline', 'div.abar', 'table.atable', 'tr.expand']"
            "   .flatMap(sel => page.view.querySelectorAll(sel)).length,"
            "  toggles: page.findAll(n => n.tagName === 'button' && text(n).includes('by override')).length,"
            "  heads: all('th'), h2: all('h2') }; }",
        )
        self.assertEqual(list(got), routes)
        for route, r in got.items():
            self.assertEqual((r["new"], r["toggles"]), (0, 0), route)
        case = got["#/e2e/case/qwen3_6_35b_a3b"]
        self.assertIn("Attribution: one override at a time", case["h2"])
        self.assertIn("Gain, ms", case["heads"])
        self.assertNotIn("Step with only it, ms", case["heads"])
        over = got["#/e2e/override/moe_router_topk"]["heads"]
        self.assertIn("Gain, ms", over)
        self.assertNotIn("Step with only it, ms", over)


@unittest.skipUnless(shutil.which("node"), "needs node")
class TestRooflineView(unittest.TestCase):
    """The rendered page in node, on tests/dashboard_dom.js: the "Kernel vs:
    roofline" view of the overview and the op page, and the speedup views
    around it."""

    def setUp(self):
        data, _ = render.build([_roof_run()])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.page = Path(tmp.name) / "page.html"
        self.page.write_text(render.render(data))

    def _page(self, hash_: str, steps: str) -> dict:
        """Loads the page at ``hash_`` and runs ``steps`` (JS with ``page``,
        ``text``, ``all`` in scope), which sets ``out``."""
        code = (
            "const fs = require('fs');"
            f"const {{ loadPage }} = require({json.dumps(str(ROOT / 'tests' / 'dashboard_dom.js'))});"
            f"const page = loadPage(fs.readFileSync(process.argv[1], 'utf8'), {json.dumps(hash_)});"
            "const text = n => (n ? page.text(n) : null);"
            "const all = sel => page.view.querySelectorAll(sel).map(text);"
            "const out = {};"
            f"{steps};"
            "console.log(JSON.stringify(out));"
        )
        res = subprocess.run(
            ["node", "-e", code, str(self.page)],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(res.stdout)

    def test_overview(self):
        got = self._page(
            "#/?base=roofline&pass=bwd",
            "out.pressed = page.button('roofline').getAttribute('aria-pressed');"
            "out.kpis = all('div.kpi');"
            "out.cells = all('span.heat');"
            "out.legend = all('div.scale');"
            "out.note = all('div.note-box');"
            "out.titles = all('h2');"
            "out.gemm = all('span.tag');"
            # back to the speedups, then most headroom first
            "page.click(page.button('torch.compile'));"
            "out.compileHash = page.location.hash;"
            "out.compileCells = all('span.heat');"
            "out.compileTitles = all('h2');"
            "page.click(page.button('roofline'));"
            "page.click(page.button('most headroom first (16K)'));"
            "out.sortHash = page.location.hash;",
        )
        self.assertEqual(got["pressed"], "true")
        # The inductor_triton section: swiglu's backward at 57%, the geomean of
        # 40% and 80%. (The triton section's qsa_selected_block_scores has no
        # backward.)
        self.assertEqual(
            got["kpis"][:4],
            [
                "Median % of DRAM roofline57%bwd at 16K tokens, over 1 ops' geomeans · plain copy 88%",
                "Ops below 50% of roofline0 of 1bwd at 16K tokens · headroom, unless compute- or latency-bound",
                "Highest % of roofline57%swiglu",
                "Lowest % of roofline57%swiglu",
            ],
        )
        self.assertIn("57%40%–80% · 2", got["cells"])
        self.assertEqual(
            got["legend"][0],
            "0% · headroom100% of DRAM roofline · mark: plain copy, 88%",
        )
        self.assertIn("Memory roofline only.", got["note"][0])
        self.assertIn(
            "% of the DRAM roofline inductor_triton reaches, by sequence length",
            got["titles"],
        )
        # Its row is there all the same, with the GEMM tag.
        self.assertIn("GEMM inside", got["gemm"])
        # The speedup view: unchanged by the roofline view.
        self.assertEqual(got["compileHash"], "#/?pass=bwd")
        self.assertIn("2.00×2.00×–2.00× · 2", got["compileCells"])
        self.assertIn(
            "Speedup of inductor_triton over torch.compile, by sequence length",
            got["compileTitles"],
        )
        self.assertEqual(got["sortHash"], "#/?pass=bwd&base=roofline&sort=headroom")

    def test_overview_fwd_tiles(self):
        got = self._page(
            "#/?base=roofline",
            "out.kpis = all('div.kpi').map(t => t.split('fwd at')[0]);"
            "out.cells = all('span.heat');",
        )
        # fwd: swiglu at sqrt(80 * 20) = 40%, below half the roofline; the
        # triton section's qsa_selected_block_scores at 2.0%.
        self.assertIn("Ops below 50% of roofline1 of 1", got["kpis"])
        self.assertIn(
            "Lowest % of roofline2.0%qsa_selected_block_scores · GEMM inside",
            got["kpis"],
        )
        self.assertIn("40%20%–80% · 2", got["cells"])
        self.assertIn("2.0%1 case", got["cells"])

    def test_no_fwd_plus_bwd_view(self):
        # The pass is fwd or bwd; an older link's fwd+bwd shows fwd.
        got = self._page(
            "#/?base=roofline&pass=fwd%2Bbwd",
            "out.kpis = all('div.kpi');" "out.text = page.text(page.view);",
        )
        self.assertIn(
            "Ops below 50% of roofline1 of 1fwd at 16K tokens", got["kpis"][1]
        )
        self.assertNotIn("fwd + bwd", got["text"])

    def test_op_page(self):
        got = self._page(
            "#/op/swiglu?base=roofline&pass=bwd",
            "const cases = () => page.view.children[3];"
            "const rows = () => cases().querySelector('tbody').children.map(tr => tr.children.slice(0, 6).map(text));"
            "out.heads = cases().querySelectorAll('th').map(text);"
            "out.rows = rows();"
            "out.foot = cases().querySelectorAll('div.src').map(text)[0];"
            "out.chart = text(page.view.children[1].querySelector('table'));"
            # the speedup view of the same page: kernel % roofline
            "page.click(page.button('torch.compile'));"
            "out.compileHeads = cases().querySelectorAll('th').map(text);"
            "out.compileRows = cases().querySelector('tbody').children.map(tr => tr.children.slice(0, 6).map(text));",
        )
        # Every backend's share, side by side, and the kernel's speedups.
        self.assertEqual(
            got["heads"][:5],
            [
                "Model case",
                "torch.compile",
                "inductor_triton",
                "inductor_triton vs torch.compile",
                "inductor_triton vs native",
            ],
        )
        self.assertNotIn("kernel % roofline", got["heads"])
        self.assertEqual(
            [r[1:4] for r in got["rows"]],
            [["20%", "40%", "2.00×"], ["40%", "80%", "2.00×"]],
        )
        self.assertIn(
            "inductor_triton: geomean 57% of the DRAM roofline over 2 cases (on the same cases: torch.compile 28%)",
            got["foot"],
        )
        self.assertIn("A plain copy reaches 88%", got["foot"])
        # The chart's table: each backend's geomean at 16K, on the same cases.
        self.assertEqual(
            got["chart"],
            "Tokenstorch.compileinductor_tritonCasesFrom16K28%57%2bench.py run · 2026-12-20",
        )
        # µs, speedups, then the kernel's share of the roofline.
        self.assertEqual(
            got["compileHeads"][:6],
            [
                "Model case",
                "torch.compile",
                "inductor_triton",
                "inductor_triton vs torch.compile",
                "inductor_triton vs native",
                "kernel % roofline",
            ],
        )
        self.assertEqual(
            [r[1:] for r in got["compileRows"]],
            [
                ["60.0", "30.0", "2.00×", "", "40%"],
                ["30.0", "15.0", "2.00×", "", "80%"],
            ],
        )


def _rl_run() -> dict:
    """One swiglu case at 16K tokens (fwd and bwd) and at 256 and 8K, the RL
    generator's shapes (fwd only, regime "rl"); torch.compile twice the time."""
    src = "bench:2026-12-20T00:00:00+00:00"
    records = []
    for tokens, passes, regime in (
        (16384, ("fwd", "bwd"), None),
        (256, ("fwd",), "rl"),
        (8192, ("fwd",), "rl"),
    ):
        for series, us in (("inductor_triton", 10.0), ("torch.compile", 20.0)):
            for pss in passes:
                records.append(
                    dict(
                        op="swiglu",
                        case="A",
                        models=["Llama 3 8B"],
                        tokens=tokens,
                        series=series,
                        src=src,
                        error=None,
                        raw=str(us),
                        **{"pass": pss, "metric": "gpu_us", "value": us},
                        **({"regime": regime} if regime else {}),
                    )
                )
    return {
        "schema": 1,
        "description": "RL shapes",
        "sources": {
            src: {
                "kind": "bench",
                "label": "bench.py run",
                "date": "2026-12-20",
                "started": "2026-12-20T00:00:00+00:00",
                "environment": dict(_ENV, dram_roofline_gbps=8000.0),
                "ops": ["swiglu"],
                "kernels": {},
            }
        },
        "records": records,
    }


@unittest.skipUnless(shutil.which("node"), "needs node")
class TestRlShapes(unittest.TestCase):
    """The Shapes switch: the overview's columns become the RL generator's
    token counts, forward only."""

    _page = TestRooflineView._page

    def setUp(self):
        data, _ = render.build([_rl_run()])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.page = Path(tmp.name) / "page.html"
        self.page.write_text(render.render(data))

    def test_switch(self):
        got = self._page(
            "#/?pass=bwd",
            "out.heads = page.view.querySelectorAll('th').map(text);"
            "page.click(page.button('RL generator'));"
            "out.hash = page.location.hash;"
            "out.rlHeads = page.view.querySelectorAll('th').map(text);"
            "out.rlCells = all('span.heat');"
            "out.titles = all('h2');"
            "out.passes = page.filters.querySelectorAll('div.seg').find(d => d.getAttribute('aria-label') === 'Pass').querySelectorAll('button').map(text);"
            "page.click(page.button('training'));"
            "out.backHash = page.location.hash;",
        )
        self.assertIn("16K tokens", got["heads"])
        self.assertNotIn("256 tokens", got["heads"])
        # The generator runs no backward: the switch picks fwd, and 256 tokens.
        self.assertEqual(got["hash"], "#/?shapes=rl&tokens=256")
        self.assertEqual(
            [h for h in got["rlHeads"] if h.endswith("tokens")],
            [
                "16 tokens",
                "64 tokens",
                "256 tokens",
                "1K tokens",
                "2K tokens",
                "8K tokens",
            ],
        )
        self.assertIn("2.00×1 case", got["rlCells"])
        self.assertTrue(
            any("RL generator token count (forward)" in t for t in got["titles"])
        )
        self.assertEqual(got["passes"], ["fwd"])
        self.assertEqual(got["backHash"], "#/")


# swiglu at the RL generator's 256 tokens: (GPU time, kernels' device time) in
# µs per case and backend. A's GPU times tie at the timer floor; its kernel
# times don't. A case's % roofline at t µs is _RL_SHARE[case] / t.
_RL_TIMES = {
    ("A", "native"): (8.0, 4.0),
    ("A", "torch.compile"): (6.0, 3.0),
    ("A", "inductor_triton"): (6.0, 2.0),
    ("B", "native"): (40.0, 24.0),
    ("B", "torch.compile"): (25.0, 16.0),
    ("B", "inductor_triton"): (10.0, 8.0),
}
_RL_SHARE = {"A": 120.0, "B": 400.0}


def _rl_kernel_run(kernel: bool = True, drop: tuple = ()) -> dict:
    """_rl_run with two swiglu cases and native: at 256 tokens (regime "rl")
    _RL_TIMES' GPU times and % roofline, and with ``kernel`` the kernels'
    device time and its % roofline too (bench.py --regime rl's kernel_us,
    kernel_pct_roofline), but for the (case, series) in ``drop``; at 16K
    tokens (training) both passes' GPU times, 10x the RL ones, and % roofline."""
    src = "bench:2026-12-20T00:00:00+00:00"
    models = {"A": ["Llama 3 8B"], "B": ["Llama 3 70B"]}
    records = []

    def rec(case, series, tokens, pss, metric, value, regime=None):
        records.append(
            dict(
                op="swiglu",
                case=case,
                models=models[case],
                tokens=tokens,
                series=series,
                src=src,
                error=None,
                raw=str(value),
                **{"pass": pss, "metric": metric, "value": value},
                **({"regime": regime} if regime else {}),
            )
        )

    for (case, series), (gpu, kern) in _RL_TIMES.items():
        share = _RL_SHARE[case]
        for pss in ("fwd", "bwd"):
            rec(case, series, 16384, pss, "gpu_us", 10 * gpu)
            rec(case, series, 16384, pss, "pct_roofline", share / (10 * gpu))
        rec(case, series, 256, "fwd", "gpu_us", gpu, "rl")
        rec(case, series, 256, "fwd", "pct_roofline", share / gpu, "rl")
        if kernel and (case, series) not in drop:
            rec(case, series, 256, "fwd", "kernel_us", kern, "rl")
            rec(case, series, 256, "fwd", "kernel_pct_roofline", share / kern, "rl")
    run = _rl_run()
    run["records"] = records
    return run


@unittest.skipUnless(shutil.which("node"), "needs node")
class TestRlKernelTime(unittest.TestCase):
    """The RL view on the kernels' device time (kernel_us) where every backend
    of a case has it, else on GPU time (gpu_us) for all of them; data without
    kernel times and the training view as before."""

    _page_at = TestRooflineView._page

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pages = {}
        for name, run in (
            ("kernel", _rl_kernel_run()),
            ("fallback", _rl_kernel_run(drop=(("B", "native"),))),
            ("old", _rl_kernel_run(kernel=False)),
        ):
            self.pages[name] = Path(tmp.name) / f"{name}.html"
            self.pages[name].write_text(render.render(render.build([run])[0]))

    def _page(self, name: str, hash_: str, steps: str) -> dict:
        self.page = self.pages[name]
        return self._page_at(hash_, steps)

    # The overview (speedups vs torch.compile and native, roofline) and the op
    # page's case table, at 256 tokens.
    _STEPS = (
        "const cell = () => all('span.heat').find(t => t !== 'no data');"
        "const tip = () => { page.view.querySelectorAll('span.heat').find(n => text(n) !== 'no data').dispatch('pointermove');"
        " return text(page.document.getElementById('tooltip')); };"
        "out.compile = cell(); out.compileTip = tip();"
        "out.kpis = all('div.kpi');"
        "out.notes = all('p').filter(t => t.includes('RL shapes'));"
        "out.marks = all('span.fb');"
        "page.click(page.button('native (eager)')); out.native = cell();"
        "page.click(page.button('roofline')); out.roof = cell(); out.roofTip = tip();"
        "out.roofKpis = all('div.kpi');"
        "page.go('#/op/swiglu?shapes=rl&tokens=256&base=compile');"
        "const cases = () => page.view.children[3];"
        "out.head = text(cases().querySelector('div.card-head'));"
        "out.rows = cases().querySelector('tbody').children.map(tr => tr.children.slice(0, 7).map(text));"
        "out.foot = text(cases().querySelector('div.src'));"
        "out.chart = text(page.view.children[1].querySelector('table'));"
        "out.chartHead = text(page.view.children[1].querySelector('div.card-head'));"
        "page.click(page.button('roofline'));"
        "out.roofRows = cases().querySelector('tbody').children.map(tr => tr.children.slice(0, 4).map(text));"
    )

    def test_kernel_time_drives_the_rl_view(self):
        got = self._page("kernel", "#/?shapes=rl&tokens=256", self._STEPS)
        # vs torch.compile: A 3/2, B 16/8 (on GPU time A's tie is 1.00x).
        self.assertEqual(got["compile"], "1.73×1.50×–2.00× · 2")
        self.assertIn("Geomean speedup vs torch.compile1.73×", got["kpis"][2])
        self.assertEqual(got["native"], "2.45×2.00×–3.00× · 2")
        # Roofline: kernel_pct_roofline, A 120/2 = 60%, B 400/8 = 50%.
        self.assertEqual(got["roof"], "55%50%–60% · 2")
        self.assertIn("Ops below 50% of roofline0 of 1", got["roofKpis"][1])
        # The view says which time it shows; no case fell back.
        self.assertEqual(len(got["notes"]), 1)
        self.assertIn(
            "RL shapes: the kernels' device time (CUPTI) where measured, else "
            "CUDA-event GPU time (marked *).",
            got["notes"][0],
        )
        self.assertEqual(got["marks"], [])
        self.assertIn("Times: the kernels' device time (CUPTI)", got["compileTip"])
        # The case table: every backend's kernel time, and its speedups.
        self.assertIn("fwd time per call (µs): the kernels' device time", got["head"])
        self.assertEqual(
            got["rows"],
            [
                ["A", "4.0", "3.0", "2.0", "1.50×", "2.00×", "60%"],
                ["B", "24.0", "16.0", "8.0", "2.00×", "3.00×", "50%"],
            ],
        )
        self.assertNotIn("CUDA-event GPU time", got["foot"])
        self.assertIn("2561.73×1.50×2.00×2", got["chart"])
        self.assertIn("RL shapes: the kernels' device time", got["chartHead"])
        self.assertEqual(
            got["roofRows"], [["A", "30%", "40%", "60%"], ["B", "17%", "25%", "50%"]]
        )

    def test_a_case_missing_kernel_time_falls_back(self):
        # B's native has no kernel time: all of B's backends on GPU time
        # (vs torch.compile 25/10, vs native 40/10, inductor_triton at 40% of
        # the roofline); A stays on kernel time.
        got = self._page("fallback", "#/?shapes=rl&tokens=256", self._STEPS)
        self.assertEqual(got["compile"], "1.94×*1.50×–2.50× · 2")
        self.assertEqual(got["native"], "2.83×*2.00×–4.00× · 2")
        self.assertEqual(got["roof"], "49%*40%–60% · 2")
        self.assertEqual(got["marks"], ["*"])
        for tip in (got["compileTip"], got["roofTip"]):
            self.assertIn(
                "* 1 of 2 cases on CUDA-event GPU time (B: no kernel time for "
                "native); the rest on the kernels' device time (CUPTI)",
                tip,
            )
        self.assertEqual(
            got["rows"],
            [
                ["A", "4.0", "3.0", "2.0", "1.50×", "2.00×", "60%"],
                [
                    "B* GPU time: no kernel time for native",
                    "40.0",
                    "25.0",
                    "10.0",
                    "2.50×",
                    "4.00×",
                    "40%",
                ],
            ],
        )
        self.assertIn("over 2 cases (1 on CUDA-event GPU time, *).", got["foot"])
        self.assertIn("2561.94×*1.50×2.50×2", got["chart"])
        self.assertEqual(
            got["roofRows"],
            [
                ["A", "30%", "40%", "60%"],
                ["B* GPU time: no kernel time for native", "10%", "16%", "40%"],
            ],
        )

    def test_older_rl_data_without_kernel_time(self):
        # GPU time throughout, and no label or marker: the page as before.
        got = self._page("old", "#/?shapes=rl&tokens=256", self._STEPS)
        self.assertEqual(got["compile"], "1.58×1.00×–2.50× · 2")
        self.assertEqual(got["native"], "2.31×1.33×–4.00× · 2")
        self.assertEqual(got["roof"], "28%20%–40% · 2")
        self.assertEqual((got["notes"], got["marks"]), ([], []))
        for tip in (got["compileTip"], got["roofTip"]):
            self.assertNotIn("CUPTI", tip)
            self.assertNotIn("CUDA-event", tip)
        self.assertIn("fwd GPU time per call (µs): CUDA-graph replays", got["head"])
        self.assertEqual(
            got["rows"],
            [
                ["A", "8.0", "6.0", "6.0", "1.00×", "1.33×", "20%"],
                ["B", "40.0", "25.0", "10.0", "2.50×", "4.00×", "40%"],
            ],
        )
        self.assertNotIn("RL shapes", got["chartHead"])
        self.assertNotIn("RL shapes", got["head"] + got["foot"])

    def test_training_unaffected(self):
        # The training views of the three runs are the same DOM: kernel times
        # are RL records' alone. (The op page less its "Every run" card, which
        # counts the numbers.)
        steps = "out.views = [];" + "".join(
            f"page.go({json.dumps(h)});"
            "out.views.push(page.serialize(page.filters)"
            " + page.view.children.slice(0, 4).map(n => page.serialize(n)).join(''));"
            for h in (
                "#/?pass=fwd&base=compile",
                "#/?base=native",
                "#/?base=roofline",
                "#/?pass=bwd&base=compile",
                "#/op/swiglu?pass=fwd&base=compile",
                "#/op/swiglu?base=roofline",
                "#/op/swiglu?base=native",
                "#/op/swiglu?pass=bwd&base=compile",
            )
        )
        views = {name: self._page(name, "#/", steps)["views"] for name in self.pages}
        self.assertEqual(views["kernel"], views["old"])
        self.assertEqual(views["fallback"], views["old"])
        self.assertNotIn("CUPTI", "".join(views["kernel"]))
        self.assertNotIn('class="fb"', "".join(views["kernel"]))
        # (the training numbers are there: A 60/60 µs, B 250/100 µs)
        self.assertIn('"1.58×"', views["kernel"][0])


if __name__ == "__main__":
    unittest.main()

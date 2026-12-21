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
    differs, an attribution row that failed and one not run, a declared point
    with no kernel, graphs on after a retry, kernels that fell back to native);
    one whose kernel run failed (calls unknown) and whose deterministic kernel
    run diverged; one that calls no override (its gain is noise) and whose
    bitwise verdict is the default-mode runs', the deterministic ones unable to
    decide."""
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
        },
        "no_kernel": ["gpt_oss_attention_sink_rescale"],
        "cases": [
            {
                "case": "qwen3_6_35b_a3b",
                "model": "Qwen3.6 35B-A3B",
                "layout": "PP 2 x FSDP 4 x EP 8 (last stage)",
                "world": 8,
                "fake_pp_rank": 1,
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


def _public(x):
    """``x`` less the fields render.py keeps off the page, at any depth."""
    if isinstance(x, dict):
        return {k: _public(v) for k, v in x.items() if k not in ("host", "gpu_uuid")}
    if isinstance(x, list):
        return [_public(v) for v in x]
    return x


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
        # on (the GPU's index stays).
        for got, want in zip(cases, e2e["cases"]):
            self.assertNotIn("host", got)
            self.assertEqual(got, _public(want))
        self.assertNotIn("GPU-1234abcd", json.dumps(data))
        self.assertEqual(cases[0]["gpu_index"], "2")
        self.assertEqual(cases[0]["native"]["gpu_index"], "2")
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
            " fmtNoise: [P.fmtNoise(0.354), P.fmtNoise(1.25)],"
            "}));"
        )
        differs = lambda bad, steps, missing=(): dict(
            kind="differs", bad=bad, missing=list(missing), steps=steps
        )
        self.assertEqual(
            got["bitwise"],
            [
                # The deterministic pair decides; default mode differs too
                # (which proves nothing).
                dict(
                    differs(["loss"], 4),
                    mode="deterministic",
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
                "backward ran native's ops in 2 calls",
                None,
            ],
        )
        self.assertEqual(
            got["fellBackNames"],
            [["moe_router_topk", "qwen3_5_attn_output_gate"], [], []],
        )
        self.assertEqual(got["fellBackUses"], [[True], [True], [False], [False]])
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
                    "gpu": "2",
                    "text": "\u00b16.0%",
                },
                {
                    "floor": None,
                    "drift": False,
                    "pairing": None,
                    "gpu": None,
                    "text": None,
                },
                {
                    "floor": None,
                    "drift": False,
                    "pairing": "unpaired",
                    "gpu": None,
                    "text": None,
                },
            ],
        )
        self.assertEqual(got["within"], [True, False, False, False, True, False])
        self.assertTrue(
            got["noiseTip"].startswith("within this case's noise (\u00b16.0%)")
        )
        self.assertEqual(got["fmtNoise"], ["\u00b10.35%", "\u00b11.3%"])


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
console.log(JSON.stringify({ text: ids.view.textContent, els }));
"""


@unittest.skipUnless(shutil.which("node"), "needs node")
class TestE2EPageRender(unittest.TestCase):
    """The e2e pages, rendered in node against a minimal DOM: the noise floor,
    drift flag and GPU index, and gains within noise grayed out."""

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

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _render(self, hash_: str) -> dict:
        tmp = Path(self.tmp.name)
        out = subprocess.run(
            [
                "node",
                str(tmp / "shim.js"),
                str(tmp / "page.js"),
                str(tmp / "data.json"),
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
        # the floor in red, the drift flag, the GPU's index
        self.assertTrue(self._find(page, "bad", "\u00b16.0%", "Noise floor"))
        self.assertTrue(
            self._find(page, "bad", "\u26a0 drift", "The repeats on this GPU")
        )
        self.assertTrue(self._find(page, "muted", "GPU 2"))
        # older runs: unpaired, no floor
        self.assertTrue(self._find(page, "muted", "unpaired", "Older runs"))
        # a gain within noise: gray, the noise on hover ("By override")
        noisy = "within this case's noise (\u00b16.0%)"
        self.assertTrue(self._find(page, "muted", "100 ms \u00b7 10.0%", noisy))
        self.assertNotIn("GPU-1234abcd", json.dumps(page))

    def test_case_page(self):
        page = self._render("#/e2e/case/qwen3_6_35b_a3b")
        noisy = "within this case's noise (\u00b16.0%)"
        # the attribution row within noise: its gain in gray
        self.assertEqual(
            [e[3] for e in self._find(page, "muted", title=noisy)], ["100", "10.0%"]
        )
        self.assertFalse(self._find(page, "slower", "100"))
        # the step card: GPU, floor, drift, each run's median
        self.assertIn(
            "GPU 2 \u00b7 noise floor \u00b16.0% \u00b7 \u26a0 drift", page["text"]
        )
        self.assertTrue(self._find(page, "muted", "1,000, 1,004"))
        self.assertIn("index 2", page["text"])
        self.assertIn(
            "gains within twice the case's noise floor (\u00b16.0%) in gray",
            page["text"],
        )

    def test_override_page(self):
        page = self._render("#/e2e/override/moe_router_topk")
        noisy = "within this case's noise (\u00b16.0%)"
        self.assertEqual(
            [e[3] for e in self._find(page, "muted", title=noisy)], ["100", "10.0%"]
        )


if __name__ == "__main__":
    unittest.main()

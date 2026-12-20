# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/dashboard: model families of MODEL_DIMS keys, and rendering
bench.py's JSON. CPU only; nothing is benchmarked."""

import ast
import json
import sys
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


if __name__ == "__main__":
    unittest.main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/dashboard: reading PR tables, mapping cases to models, and
rendering bench.py's JSON. CPU only; nothing is benchmarked."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "benchmarks" / "dashboard"))

import collect_history as ch  # noqa: E402
import history_specs  # noqa: E402
import meta  # noqa: E402
import render  # noqa: E402


def _table(markdown: str, context: str = "") -> dict:
    (table,) = ch.tables(f"## Results\n\n{context}\n\n{markdown}\n")
    table["id"] = "pr0.t0"
    return table


class TestReadingPrTables(unittest.TestCase):
    def test_summary_cells(self):
        cases = {
            "3.49x": (3.49, None, None),
            "0.98x (0.91-1.16x)": (0.98, 0.91, 1.16),
            "4.2-12.7x faster": (None, 4.2, 12.7),
            # Percentages are time differences: positive is slower.
            "2% faster to 24% slower (geomean 10%)": (1 / 1.10, 1 / 1.24, 1 / 0.98),
            "-19% to -11% (geomean -15%)": (1 / 0.85, 1 / 0.89, 1 / 0.81),
            "10% to 14% slower (12%)": (1 / 1.12, 1 / 1.14, 1 / 1.10),
            "1% slower": (1 / 1.01, None, None),
        }
        for cell, want in cases.items():
            got = ch.parse_ratio(cell, "speedup")
            for key, w in zip(("speedup", "lo", "hi"), want):
                if w is None:
                    self.assertIsNone(got[key], (cell, key))
                else:
                    self.assertAlmostEqual(got[key], w, places=6, msg=(cell, key))
        self.assertAlmostEqual(ch.parse_ratio("1.25", "time_multiple")["speedup"], 0.8)
        self.assertIsNone(ch.parse_ratio("-", "speedup"))

    def test_time_cells(self):
        self.assertEqual(ch.parse_time("1,314.5 us"), (1314.5, None))
        self.assertEqual(ch.parse_time("out of memory"), (None, "out of memory"))
        self.assertEqual(ch.parse_time("118-849"), (None, None))  # a range over models

    def test_bench_table_read_by_its_header(self):
        table = _table(
            "| Model case (F) | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd |\n"
            "|---|---|---|---|\n"
            "| Qwen3.5 4B (9216) | 703.0 / 1046.1 | 138.2 / 343.3 | 148.6 / 220.2 |\n"
            "| Qwen3 8B (+2) (12288) | 931.0 / 1386.5 | 182.0 / 451.7 | 194.0 / 290.1 |",
            context="`python benchmarks/bench.py swiglu` at 16k tokens, in GPU us:",
        )
        records, ratios, problems = ch.apply_spec(table, ch.auto_spec(table), "swiglu")
        self.assertEqual((len(records), ratios, problems), (12, [], []))
        rec = next(
            r
            for r in records
            if r["series"] == "inductor_triton" and r["pass"] == "bwd"
        )
        self.assertEqual(
            (rec["case"], rec["tokens"], rec["value"], rec["metric"]),
            ("Qwen3.5 4B (9216)", 16384, 220.2, "gpu_us"),
        )

    def test_summary_table_read_by_its_header(self):
        table = _table(
            "| Tokens | fwd vs native | fwd vs torch.compile |\n"
            "|---|---|---|\n"
            "| 4k | 3.49x | 0.98x (0.91-1.16x) |\n"
            "| 256k | 4.6x | 3% slower |"
        )
        _, ratios, problems = ch.apply_spec(table, ch.auto_spec(table), "swiglu")
        self.assertEqual((len(ratios), problems), (4, []))
        self.assertEqual({r["tokens"] for r in ratios}, {4096, 262144})

    def test_rows_that_dont_match_the_header_are_reported(self):
        table = _table(
            "| tokens | native fwd | compile fwd | inductor_triton fwd |\n"
            "|---|---|---|---|\n"
            "| 4096 | 21.2 | 9.8 |"
        )
        _, _, problems = ch.apply_spec(table, ch.auto_spec(table), "mse_loss")
        self.assertTrue(any("cell count" in p for p in problems), problems)

    def test_specs_are_well_formed(self):
        kinds = {"data", "ratio", "excerpt", "skip"}
        for table_id, spec in history_specs.SPECS.items():
            self.assertRegex(table_id, r"^pr\d+\.t\d+$")
            self.assertIn(spec.get("kind", "data"), kinds, table_id)
            if spec.get("kind") == "excerpt":
                self.assertTrue(spec["ops"], table_id)
            for entries in spec.get("cols", {}).values():
                for entry in entries:
                    self.assertIn(len(entry), (3, 4, 5), table_id)
                    self.assertIn(entry[2], ("fwd", "bwd", "fwd+bwd", "host"), table_id)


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

    def test_case_coverage(self):
        info = {
            "model_dims": {
                "Qwen3.5 4B": {"F": 9216},
                "Qwen3 8B": {"F": 12288},
                "Qwen3.5 9B": {"F": 12288},
                "Llama 3 8B": {"F": 14336},
            }
        }
        groups = [["Qwen3 8B", "Qwen3.5 9B"]]
        cov = meta.case_coverage("Qwen3 8B (+1) (12288)", info, groups)
        self.assertEqual(cov, {"keys": ["Qwen3 8B", "Qwen3.5 9B"], "level": "shape"})
        self.assertEqual(
            meta.case_coverage("F=14336", info, groups)["keys"], ["Llama 3 8B"]
        )
        self.assertEqual(meta.case_coverage("Qwen3.5", info, groups)["level"], "family")
        self.assertEqual(meta.case_coverage("bf16", info, groups)["level"], "none")
        exact = meta.case_coverage(
            "anything", info, groups, models=["Qwen3.5 4B", "gone"]
        )
        self.assertEqual(exact, {"keys": ["Qwen3.5 4B"], "level": "exact"})


class TestRenderBenchJson(unittest.TestCase):
    def test_bench_run_renders(self):
        import bench  # torch; no GPU needed to convert rows

        rows = [
            {
                "op": "swiglu",
                "models": "Qwen3 8B (+1)",
                "dims": "F=12288",
                "model_list": ["Qwen3 8B", "Qwen3.5 9B"],
                "tokens": 16384,
                "backend": backend,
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
        ] + [
            {
                "op": "swiglu",
                "models": "Llama 3 405B",
                "dims": "F=53248",
                "model_list": ["Llama 3 405B"],
                "tokens": 262144,
                "backend": "native",
                "error": "out of memory",
            }
        ]
        env = {
            "gpu": "NVIDIA GB300",
            "torch": "2.17",
            "triton": "3.9.0",
            "commit": "abc1234",
        }
        run = bench.dashboard_data(rows, env, "2026-12-20T00:00:00+00:00")
        self.assertEqual(len(run["records"]), 3 * 5 + 1)
        data, warnings = render.build([run])
        self.assertEqual(warnings, [])
        self.assertEqual(
            data["case_models"]["swiglu"]["Qwen3 8B (+1) · F=12288"],
            {"keys": ["Qwen3 8B", "Qwen3.5 9B"], "level": "exact"},
        )
        self.assertIn("Qwen3.5", data["families"])
        html = render.render(data)
        payload = html.split('id="data">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(
            json.loads(payload.replace("<\\/", "</"))["records"], run["records"]
        )


if __name__ == "__main__":
    unittest.main()

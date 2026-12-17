# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/dashboard: model families of MODEL_DIMS keys, rendering
bench.py's JSON, and the run store. CPU only; nothing is benchmarked, and the
store's S3 is faked."""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "benchmarks" / "dashboard"))

import meta  # noqa: E402
import render  # noqa: E402
import store  # noqa: E402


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
        self.assertCountEqual(parsed["records"], self.run["records"])
        self.assertEqual(parsed["description"], data["description"])

    def test_unknown_schema_raises(self):
        with self.assertRaises(ValueError):
            render.build([dict(self.run, schema=2)])


def _page_model(data: dict, expr: str):
    """Evaluate ``expr`` against the page's data model (template.html's
    makeModel, run in node) over ``data``."""
    template = (ROOT / "benchmarks" / "dashboard" / "template.html").read_text()
    script = re.search(r"<script>\n(.*?)</script>", template, re.S).group(1)
    js = (
        script
        + f"\nconst M = makeModel({json.dumps(data)});"
        + f"\nprocess.stdout.write(JSON.stringify({expr}));"
    )
    out = subprocess.run(["node"], input=js, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@unittest.skipUnless(shutil.which("node"), "needs node")
class TestMergedRuns(unittest.TestCase):
    """Runs may be partial: each number on the page is the newest result for
    its op, case, token count, pass and backend."""

    def test_each_number_is_its_newest_result(self):
        import bench

        old = bench.dashboard_data(_rows()[:3], _ENV, "2026-12-20T00:00:00+00:00")
        # A newer run of only the kernel, and twice as fast.
        kernel = [
            {k: v for k, v in r.items() if not k.startswith("bwd")} | {"fwd_us": 97.0}
            for r in _rows()[:3]
            if r["backend"] == "inductor_triton"
        ]
        new = bench.dashboard_data(kernel, _ENV, "2026-12-21T00:00:00+00:00")
        data, _ = render.build([old, new])
        (old_src,), (new_src,) = old["sources"], new["sources"]
        res = _page_model(data, 'M.pick("swiglu", 16384, "fwd", "torch.compile", null)')
        (item,) = res["items"]
        # The newest kernel time over the newest (older run's) baseline.
        self.assertEqual((item["kernel"], item["base"]), (97.0, 182.0))
        self.assertEqual((item["src"], item["baseSrc"]), (new_src, old_src))
        self.assertEqual(res["srcs"], [new_src, old_src])
        # bwd: only the old run has it. fwd + bwd: the newest of each.
        bwd = _page_model(data, 'M.pick("swiglu", 16384, "bwd", "torch.compile", null)')
        self.assertEqual(
            (bwd["items"][0]["kernel"], bwd["items"][0]["src"]), (388.0, old_src)
        )
        both = _page_model(
            data, 'M.pick("swiglu", 16384, "fwd+bwd", "torch.compile", null)'
        )
        self.assertEqual(both["items"][0]["kernel"], 97.0 + 388.0)
        # render.py kept only the newest: the old kernel fwd time is gone.
        kernel_fwd = [
            r["value"]
            for r in data["records"]
            if r["series"] == "inductor_triton"
            and r["pass"] == "fwd"
            and r["metric"] == "gpu_us"
        ]
        self.assertEqual(kernel_fwd, [97.0])
        self.assertIn("2 runs merged", data["description"])


class _FakeS3:
    """The S3 calls store.py makes, in memory."""

    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, **_):
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise FileExistsError(Key)  # S3: 412 PreconditionFailed
        self.objects[Bucket, Key] = Body

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Bucket, Key])}

    def get_paginator(self, name):
        objects = self.objects

        class Paginator:
            def paginate(self, Bucket, Prefix):
                keys = [k for b, k in objects if b == Bucket and k.startswith(Prefix)]
                # A listing may repeat a key across pages.
                yield {"Contents": [{"Key": k} for k in keys[:1]]}
                yield {"Contents": [{"Key": k} for k in keys]}
                yield {}

        assert name == "list_objects_v2"
        return Paginator()


class TestStore(unittest.TestCase):
    def setUp(self):
        import bench

        # Two runs that started in the same second, as parallel runners do.
        started = "2026-12-20T00:00:00+00:00"
        self.runs = [bench.dashboard_data(_rows(), _ENV, started) for _ in range(2)]
        self.s3 = _FakeS3()

    def test_upload_and_read_back(self):
        urls = [store.upload(r, "s3://bkt/pre", self.s3) for r in self.runs]
        self.assertEqual(len(set(urls)), 2)
        for url in urls:
            self.assertRegex(
                url, r"^s3://bkt/pre/runs/2026-12-20/2026-12-20T000000Z-\w{8}\.json$"
            )
        with tempfile.TemporaryDirectory() as cache:
            got = store.runs("s3://bkt/pre", self.s3, Path(cache))
            self.assertCountEqual(got, self.runs)
            # Runs never change: a second read comes from the cache.
            self.s3.get_object = None
            self.assertCountEqual(store.runs("s3://bkt/pre", self.s3, Path(cache)), got)
        # The same numbers twice: the page keeps one run's.
        data, warnings = render.build(got)
        self.assertEqual((len(data["sources"]), warnings), (1, []))
        self.assertEqual(len(data["records"]), len(self.runs[0]["records"]))

    def test_upload_never_overwrites(self):
        store.upload(self.runs[0], "s3://bkt", self.s3)
        with self.assertRaises(FileExistsError):
            store.upload(self.runs[0], "s3://bkt", self.s3)

    def test_store_url(self):
        self.assertEqual(store.parse("s3://bkt"), ("bkt", ""))
        self.assertEqual(store.parse("s3://bkt/a/b/"), ("bkt", "a/b"))
        for bad in ("bkt/a", "s3://", "/tmp/runs"):
            with self.assertRaises(ValueError, msg=bad):
                store.parse(bad)
        with mock.patch.dict(os.environ, {store.ENV: "s3://bkt/env"}):
            self.assertEqual(store.resolve(None), "s3://bkt/env")
            self.assertEqual(store.resolve("s3://bkt/arg"), "s3://bkt/arg")
        with mock.patch.dict(os.environ, clear=True), self.assertRaises(ValueError):
            store.resolve(None)


if __name__ == "__main__":
    unittest.main()

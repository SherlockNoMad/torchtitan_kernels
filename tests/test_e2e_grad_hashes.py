# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/e2e/collect.py: the bitwise verdict compares each parameter's
gradient hash, not just loss and grad norm, and comes from the default-mode
timing runs when they reproduce. CPU only; nothing runs a model."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "e2e"))

import collect  # noqa: E402


def _run(hashes_per_step, loss="0x1.8p+3", grad_norm="0x1.4p+5"):
    return {
        "error": None,
        "steps": [
            {
                "step": i + 1,
                "loss": float.fromhex(loss),
                "loss_hex": loss,
                "grad_norm": float.fromhex(grad_norm),
                "grad_norm_hex": grad_norm,
                "grad_hashes": h,
            }
            for i, h in enumerate(hashes_per_step)
        ],
    }


class GradHashVerdict(unittest.TestCase):
    def test_identical_hashes(self):
        h = [{"a": "01", "b": "02"}] * 3
        out = collect._bitwise(_run(h), _run(h))
        self.assertIs(out["grads"], True)
        self.assertIs(out["grads_available"], True)
        self.assertTrue(collect._verdict(out, {"checked": False})["grads"])

    def test_a_differing_gradient_fails_while_loss_and_norm_match(self):
        a = [{"a": "01", "b": "02", "c": None}] * 3
        b = [a[0], {"a": "01", "b": "ff", "c": None}, {"a": "ee", "b": "ff", "c": None}]
        out = collect._bitwise(_run(a), _run(b))
        self.assertIs(out["loss"], True)
        self.assertIs(out["grad_norm"], True)
        self.assertIs(out["grads"], False)
        self.assertEqual(
            out["grads_first_mismatch"],
            {"step": 2, "count": 1, "of": 3, "params": ["b"]},
        )

    def test_a_parameter_on_one_side_only_differs(self):
        out = collect._bitwise(_run([{"a": "01"}]), _run([{"a": "01", "b": "02"}]))
        self.assertIs(out["grads"], False)
        self.assertEqual(out["grads_first_mismatch"]["params"], ["b"])

    def test_runs_without_hashes_are_not_compared(self):
        # default mode and runs from before the hashes: no verdict either way
        out = collect._bitwise(_run([None, None]), _run([{"a": "01"}, {"a": "01"}]))
        self.assertIsNone(out["grads"])
        self.assertIs(out["grads_available"], False)
        self.assertIs(out["loss"], True)

    def test_default_mode_decides_only_without_a_gradient_mismatch(self):
        h = [{"a": "01"}]
        same = collect._bitwise(_run(h), _run(h))
        differs = collect._bitwise(_run(h), _run([{"a": "02"}]))
        unchecked = {"checked": False, "reason": "not run"}
        self.assertEqual(collect._verdict(unchecked, same)["mode"], "default")
        self.assertEqual(collect._verdict(unchecked, differs)["mode"], "deterministic")


def _timing_run(grad_norms=("0x1.4p+5",) * 3, last=None):
    """A default-mode timing run: per-step loss and grad norm, the gradients
    its last step left (``last``), no per-step hashes."""
    r = _run([None] * len(grad_norms))
    for st, g in zip(r["steps"], grad_norms):
        st["grad_norm_hex"], st["grad_norm"] = g, float.fromhex(g)
    r["profiled_steps"] = [dict(r["steps"][-1], step=len(grad_norms) + 1)]
    if last is not None:
        r["last_grad_hashes"] = last
        r["last_grad_hashes_step"] = len(grad_norms) + 1
    return r


class DefaultModeDecides(unittest.TestCase):
    """The timing runs give the verdict when native and all each reproduce
    across their repeats (loss, grad norm at every step, the last
    gradients); else the deterministic pair does, with why."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.case = Path(tmp.name)

    def _write(self, **runs):
        h = {"a": "01", "b": "02"}
        for name in ("native", "native.rep2", "all", "all.rep2"):
            r = runs.get(name.replace(".", "_"), _timing_run(last=h))
            (self.case / name).mkdir(parents=True, exist_ok=True)
            (self.case / name / "e2e.json").write_text(json.dumps(r))
        return collect.default_mode_differs([self.case])

    def test_reproducing_timing_runs_decide(self):
        self.assertIsNone(self._write())
        default = collect._bitwise(
            json.loads((self.case / "native" / "e2e.json").read_text()),
            json.loads((self.case / "all" / "e2e.json").read_text()),
        )
        self.assertIs(default["grads"], True)  # from the last gradients
        unchecked = {"checked": False, "reason": "not run"}
        out = collect._verdict(unchecked, default, None, None)
        self.assertEqual(out["mode"], "default")
        self.assertIn("reproduced", out["mode_reason"])
        self.assertTrue(out["checked"])

    def test_a_grad_norm_that_differs_run_to_run_needs_deterministic_mode(self):
        # e.g. Llama 3 8B: the backward differs from step 1, the loss doesn't
        rep2 = _timing_run(("0x1.41p+5",) * 3, last={"a": "01"})
        for st in rep2["steps"][1:] + rep2["profiled_steps"]:  # the loss from step 2
            st["loss_hex"], st["loss"] = "0x1.81p+3", float.fromhex("0x1.81p+3")
        why = self._write(native_rep2=rep2)
        self.assertEqual(why, "native vs native.rep2: grad norm differs at step 1")
        det = collect._bitwise(_run([{"a": "01"}]), _run([{"a": "01"}]))
        out = collect._verdict(det, {"checked": True}, None, why)
        self.assertEqual(out["mode"], "deterministic")
        self.assertTrue(out["mode_reason"].endswith(why))

    def test_only_the_last_gradients_differ(self):
        why = self._write(all_rep2=_timing_run(last={"a": "01", "b": "ff"}))
        self.assertEqual(why, "all vs all.rep2: gradients differ at step 4")

    def test_runs_without_gradient_hashes_dont_decide(self):
        # older runs, or a pass that didn't hash
        why = self._write(native=_timing_run(), native_rep2=_timing_run())
        self.assertEqual(why, "native vs native.rep2: no gradient hashes")


if __name__ == "__main__":
    unittest.main()

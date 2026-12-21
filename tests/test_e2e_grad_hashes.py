# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/e2e/collect.py: the bitwise verdict compares each parameter's
gradient hash, not just loss and grad norm. CPU only; nothing runs a model."""

import sys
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


if __name__ == "__main__":
    unittest.main()

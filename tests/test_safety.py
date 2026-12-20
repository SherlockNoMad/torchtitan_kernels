# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Each kernel backend's declared ``Safety`` is what its ptxv record supports,
and the record was made on the backend's current kernel sources.

Cheap: it reads files and hashes sources; no GPU, no ptxv. When a kernel
changes, this fails until the record is remade on a GPU with ptxv:

    python verification/ptxv_verify.py OP --backend BACKEND --record
    python verification/ptxv_verify.py --stale   # every stale record

then update the declaration if the claims changed (see verification/README.md).
"""

import dataclasses
import importlib
import pkgutil
import sys
import unittest
from pathlib import Path

import torchtitan_kernels.interfaces as interfaces

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
import records  # noqa: E402

_NOT_OPS = {"numerics", "safety"}


def _ops():
    """``(op, module, kernel backends)`` of every interface with a kernel."""
    for info in pkgutil.iter_modules(interfaces.__path__):
        if info.name in _NOT_OPS:
            continue
        module = importlib.import_module(f"{interfaces.__name__}.{info.name}")
        backends = [b.value for b in module.Backend if b.value != "native"]
        if backends:
            yield info.name, module, backends


def _literal(claims: dict) -> str:
    return "Safety(" + ", ".join(f"{k}={v}" for k, v in claims.items()) + ")"


class TestSafety(unittest.TestCase):
    def test_declarations_match_records(self):
        for op, module, backends in _ops():
            for backend in backends:
                with self.subTest(op=op, backend=backend):
                    rerun = (
                        f"python verification/ptxv_verify.py {op} "
                        f"--backend {backend} --record"
                    )
                    self.assertTrue(
                        hasattr(module, "get_safety"), f"{op} declares no Safety"
                    )
                    why = records.stale(op, backend)
                    self.assertIsNone(why, f"{why}: rerun `{rerun}`")
                    entry = records.load(op)["backends"][backend]
                    claims, reasons = records.safety(
                        entry["checks"], entry["uncovered"]
                    )
                    declared = module.get_safety(backend)
                    self.assertIsNotNone(declared, f"{op} declares no {backend}")
                    self.assertEqual(
                        dataclasses.asdict(declared),
                        claims,
                        f"the record supports {_literal(claims)}; false because:"
                        f" {reasons}",
                    )

    def test_native_declares_none(self):
        for op, module, _ in _ops():
            with self.subTest(op=op):
                self.assertIsNone(module.get_safety("native"))


if __name__ == "__main__":
    unittest.main()

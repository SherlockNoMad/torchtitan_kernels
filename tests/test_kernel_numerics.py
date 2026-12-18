# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-kernel numerics: ``Numerics.includes``, ``FrozenRegion.numerics``, the
contract's checks of a recipe's ``SPECIALIZATION_NUMERICS`` (on
residual_sum_and_offset_rmsnorm; no op declares any yet), and each kernel
README's table of what every specialization declares."""

import dataclasses
import importlib
import unittest
from pathlib import Path
from unittest import mock

# The module, not the class: pytest would collect the class here too.
import test_residual_sum_and_offset_rmsnorm as op_tests
from torchtitan_kernels.interfaces import residual_sum_and_offset_rmsnorm as op
from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.residual_sum_and_offset_rmsnorm import (
    recipe,
    REGION,
)

BACKEND = op.get_numerics("inductor_triton")  # deterministic, batch invariant
# Pinned to D = 4096; test cases run it.
KERNEL = "bf16_4096"

KERNELS_DIR = Path(__file__).resolve().parents[1] / (
    "torchtitan_kernels/kernels/inductor_triton"
)
_COLUMNS = (  # README label, Numerics field
    ("Deterministic", "is_deterministic"),
    ("Bitwise with native", "is_bitwise"),
    ("Batch invariant", "is_batch_invariant"),
)


def readme_table(region):
    """The kernel README's table of every specialization's declared numerics,
    in the manifest's order."""
    lines = [
        "| Specialization | " + " | ".join(label for label, _ in _COLUMNS) + " |",
        "|---" * (1 + len(_COLUMNS)) + "|",
    ]
    for spec in region.specializations:
        numerics = region.numerics(spec)
        cells = ["yes" if getattr(numerics, f) else "no" for _, f in _COLUMNS]
        lines.append(f"| `{spec}` | " + " | ".join(cells) + " |")
    return lines


def _own(numerics):
    return mock.patch.object(
        recipe, "SPECIALIZATION_NUMERICS", {KERNEL: numerics}, create=True
    )


def _contract(test, numerics):
    """Run one contract test with ``KERNEL`` declaring ``numerics``."""
    result = unittest.TestResult()
    with _own(numerics):
        op_tests.TestResidualSumAndOffsetRMSNorm(test).run(result)
    return result


class TestKernelNumerics(unittest.TestCase):
    def test_includes(self):
        every = Numerics(
            is_deterministic=True, is_bitwise=True, is_batch_invariant=True
        )
        self.assertTrue(every.includes(BACKEND))
        self.assertTrue(BACKEND.includes(BACKEND))
        self.assertFalse(BACKEND.includes(every))

    def test_region_numerics(self):
        self.assertEqual(REGION.numerics(KERNEL), BACKEND)
        own = dataclasses.replace(BACKEND, is_bitwise=True)
        with _own(own):
            self.assertEqual(REGION.numerics(KERNEL), own)
            self.assertEqual(REGION.numerics("bf16"), BACKEND)
        with self.assertRaises(ValueError):
            REGION.numerics("no_such_kernel")

    def test_contract_checks_declarations(self):
        # More than the backend passes; less, or just the backend's, fails.
        more = dataclasses.replace(BACKEND, is_bitwise=True)
        less = dataclasses.replace(BACKEND, is_deterministic=False)
        self.assertTrue(_contract("test_kernel_numerics", more).wasSuccessful())
        self.assertFalse(_contract("test_kernel_numerics", less).wasSuccessful())
        self.assertFalse(_contract("test_kernel_numerics", BACKEND).wasSuccessful())

    def test_contract_checks_kernel_claims(self):
        # The kernel adds in Inductor's order, not ATen's: declared bitwise,
        # the bitwise check runs it and fails.
        more = dataclasses.replace(BACKEND, is_bitwise=True)
        self.assertFalse(_contract("test_bitwise_with_native", more).wasSuccessful())


class TestKernelReadmes(unittest.TestCase):
    def test_declared_per_specialization(self):
        # Each kernel README lists what every specialization declares.
        for manifest in sorted(KERNELS_DIR.glob("*/manifest.json")):
            op = manifest.parent.name
            with self.subTest(op=op):
                region = importlib.import_module(
                    f"torchtitan_kernels.kernels.inductor_triton.{op}"
                ).REGION
                want = readme_table(region)
                lines = (manifest.parent / "README.md").read_text().splitlines()
                start = lines.index(want[0]) if want[0] in lines else len(lines)
                end = start
                while end < len(lines) and lines[end].startswith("|"):
                    end += 1
                self.assertEqual(
                    lines[start:end],
                    want,
                    f"{op}/README.md: the table of what each specialization "
                    f"declares should read\n" + "\n".join(want),
                )


if __name__ == "__main__":
    unittest.main()

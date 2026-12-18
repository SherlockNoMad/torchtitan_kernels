# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-kernel numerics: ``Numerics.includes``, ``FrozenRegion.numerics``, and
the contract's checks of a recipe's ``SPECIALIZATION_NUMERICS``, on
mse_loss (no op declares any yet)."""

import dataclasses
import unittest
from unittest import mock

# The module, not the class: pytest would collect the class here too.
import test_mse_loss as op_tests
from torchtitan_kernels.interfaces import mse_loss as op
from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.mse_loss import recipe, REGION

BACKEND = op.get_numerics("inductor_triton")  # deterministic
# 256-pixel images with 64 channels; test cases run it.
KERNEL = "bf16"


def _own(numerics):
    return mock.patch.object(
        recipe, "SPECIALIZATION_NUMERICS", {KERNEL: numerics}, create=True
    )


def _contract(test, numerics):
    """Run one contract test with ``KERNEL`` declaring ``numerics``."""
    result = unittest.TestResult()
    with _own(numerics):
        op_tests.TestMseLoss(test).run(result)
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
            self.assertEqual(REGION.numerics("bf16_any_shape"), BACKEND)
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
        # The kernel sums in Inductor's order, not ATen's: declared bitwise,
        # the bitwise check runs it and fails.
        more = dataclasses.replace(BACKEND, is_bitwise=True)
        self.assertFalse(_contract("test_bitwise_with_native", more).wasSuccessful())


if __name__ == "__main__":
    unittest.main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Retired ops stay retired until their entry in interfaces/RETIRED.md is deleted.

An op listed there was built, measured and deleted. Adding an interface or a
kernel package with its name again, without deleting the entry and saying what
changed, would repeat that work.
"""

import re
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "torchtitan_kernels"


class TestRetired(unittest.TestCase):
    def test_retired_ops_have_no_code(self):
        text = (PACKAGE / "interfaces" / "RETIRED.md").read_text()
        names = re.findall(r"^## `(\w+)`$", text, re.M)
        self.assertTrue(names, "RETIRED.md lists no op")
        for name in names:
            with self.subTest(name):
                self.assertFalse(
                    (PACKAGE / "interfaces" / f"{name}.py").exists(),
                    f"{name} is retired: delete its RETIRED.md entry to bring it back",
                )
                self.assertEqual(
                    [
                        p.parent.parent.name
                        for p in (PACKAGE / "kernels").glob(f"*/{name}/__init__.py")
                    ],
                    [],
                    f"{name} is retired: delete its RETIRED.md entry to bring it back",
                )


if __name__ == "__main__":
    unittest.main()

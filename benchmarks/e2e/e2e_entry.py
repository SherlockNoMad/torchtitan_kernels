# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``python -m torchtitan.train --module e2e_entry --config e2e``: one e2e run.

run.py sets the environment: E2E_CASE, E2E_VARIANT, E2E_OUT, E2E_STEPS,
E2E_GRAPHS (0/1), E2E_DETERMINISTIC (0/1), E2E_META (JSON).
"""

import importlib
import json
import os

from e2e_cases import BY_ID
from e2e_kernels import declare_all, kernels_for
from e2e_trainer import configure_e2e


def e2e():
    case = BY_ID[os.environ["E2E_CASE"]]
    import_errors = declare_all()
    config = importlib.import_module(f"e2e_recipes.{case.id}").build()
    meta = json.loads(os.environ.get("E2E_META", "{}"))
    meta["declare_import_errors"] = import_errors
    return configure_e2e(
        config,
        os.environ["E2E_OUT"],
        kernels=kernels_for(os.environ["E2E_VARIANT"]),
        steps=int(os.environ["E2E_STEPS"]),
        graphs=os.environ["E2E_GRAPHS"] == "1",
        deterministic=os.environ["E2E_DETERMINISTIC"] == "1",
        meta=meta,
        max_num_documents=int(os.environ["E2E_MAX_DOCS"]) if os.environ.get("E2E_MAX_DOCS") else None,
    )

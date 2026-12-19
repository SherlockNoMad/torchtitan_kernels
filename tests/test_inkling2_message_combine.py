# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.inkling2_message_combine``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import inkling2_message_combine as op

# Call site -> (queries of the mix x_TD slices, its query): the MLP's and a
# sliding-window layer's x_TD is a contiguous [T, D]; a full-attention
# layer's key is the middle of its [T, 3, D] query, key and value mix.
SITES = {"contiguous": (1, 0), "full_attention_key": (3, 1)}

# (num_tokens, call site, message slot, dims): every model's dims at a few
# token counts and both layouts, then a model dim no model uses.
CASES = [
    (t, site, slot, dims)
    for dims in op.MODEL_DIMS.values()
    for t, site, slot in (
        (256, "contiguous", 3),
        (256, "full_attention_key", 1),
        (129, "full_attention_key", 0),
        (129, "contiguous", 2),
        (2, "contiguous", 3),
        (3, "full_attention_key", 1),
    )
] + [(17, "contiguous", 3, {"D": 64}), (5, "full_attention_key", 2, {"D": 520})]


def _with_special_values(x_TD):
    """``x_TD`` with signed zeros, subnormals and values where tanh rounds to
    +-1 sprinkled in."""
    special = torch.tensor(
        [0.0, -0.0, 1e-40, -1e-40, 1e-30, -3e-39, 9.5, -12.0], device=x_TD.device
    )
    pick = torch.rand_like(x_TD) < 0.05
    index = torch.randint_like(x_TD, len(special), dtype=torch.long)
    return torch.where(pick, special[index], x_TD)


class TestInkling2MessageCombine(OpContract, unittest.TestCase):
    OP = staticmethod(op.inkling2_message_combine)
    NATIVE = staticmethod(op.native_inkling2_message_combine)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        # Most gates: an MLP or sliding-window input.
        return (num_tokens, "contiguous", 3, dims)

    def make_inputs(self, case, seed=0):
        num_tokens, site, slot, dims = case
        num_queries, query = SITES[site]
        dim = dims["D"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.float32)
        # x_TD and message_TD are fp32 block mixes: slices of [T, Q, D] mix
        # outputs. The gate projections are contiguous linear outputs.
        x_TQD = _with_special_values(torch.randn(num_tokens, num_queries, dim, **kw))
        message_T4D = _with_special_values(torch.randn(num_tokens, 4, dim, **kw))
        forget_TD, gain_TD = (
            _with_special_values(2 * torch.randn(num_tokens, dim, **kw))
            for _ in range(2)
        )
        primals = [
            x_TQD[:, query].requires_grad_(True),
            message_T4D[:, slot].requires_grad_(True),
            forget_TD.requires_grad_(True),
            gain_TD.requires_grad_(True),
        ]
        tangent_TD = _with_special_values(torch.randn(num_tokens, dim, **kw))
        return primals, [tangent_TD]

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#19 declares the override point; torchtitan
        # without it has no reference.
        try:
            from torchtitan.models.inkling2.model import _combine_message
        except ImportError:
            return None
        return inspect.unwrap(_combine_message)


if __name__ == "__main__":
    unittest.main()

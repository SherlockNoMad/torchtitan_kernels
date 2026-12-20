# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.muse_spark_rmsnorm``."""

import inspect
import types
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import muse_spark_rmsnorm as op

# (num_tokens, use[, weight dtype]): every use's dims at a few token counts,
# and the weighted uses with an fp32 weight (a norm FSDP doesn't cast).
CASES = [(t, use) for use in op.MODEL_DIMS for t in (256, 129, 2)] + [
    (129, "Muse Spark 816B-A42B attention_norm/ffn_norm", torch.float32),
    (129, "Muse Spark 816B-A42B norm", torch.float32),
]

# Each use's input dtype, whether it has a weight, its gain_center and its eps, as
# torchtitan builds them: attention_norm and ffn_norm read the fp32 residual
# stream, the final norm reads it cast to bf16.
_USES = {
    "Muse Spark 816B-A42B tok_embeddings.norm": (torch.bfloat16, False, 1.0, 1e-5),
    "Muse Spark 816B-A42B attention_norm/ffn_norm": (torch.float32, True, 1.0, 1e-5),
    "Muse Spark 816B-A42B post_attention_norm": (torch.bfloat16, False, 1.0, 1e-8),
    "Muse Spark 816B-A42B pre_expert_norm": (torch.bfloat16, True, 1.0, 1e-5),
    "Muse Spark 816B-A42B norm": (torch.bfloat16, True, 0.0, 1e-5),
}


class TestMuseSparkRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.muse_spark_rmsnorm)
    NATIVE = staticmethod(op.native_muse_spark_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # weight_D

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model)

    def make_inputs(self, case, seed=0):
        num_tokens, use, weight_dtype = (*case, torch.bfloat16)[:3]
        dim = op.MODEL_DIMS[use]["D"]
        dtype, has_weight, gain_center, _ = _USES[use]
        torch.manual_seed(seed)
        x_TD = torch.randn(num_tokens, dim, device="cuda", dtype=dtype)
        x_TD.requires_grad_(True)
        weight_D = None
        if has_weight:
            # FSDP mixed precision hands the fp32 weight to forward in bf16. The
            # effective weight, weight + gain_center, starts at one.
            weight_D = (1.0 - gain_center) + 0.1 * torch.randn(
                dim, device="cuda", dtype=weight_dtype
            )
            weight_D.requires_grad_(True)
        tangent_TD = torch.randn(num_tokens, dim, device="cuda", dtype=dtype)
        return [x_TD, weight_D], [tangent_TD]

    def scalars(self, case):
        _, _, gain_center, eps = _USES[case[1]]
        return {"gain_center": gain_center, "eps": eps}

    def unsupported_inputs(self, backend):
        # Layouts native's fused RMSNorm doesn't run as these kernels do.
        (x_TD, weight_D), _ = self.make_inputs(CASES[-1])
        num_tokens, dim = x_TD.shape
        offset_TD = x_TD.detach().flatten()[4 : 4 + (num_tokens - 1) * dim]
        return [
            [x_TD.t().contiguous().t(), weight_D],  # column-major
            [x_TD[:, :-4].contiguous(), weight_D[:-4]],  # D % 8 != 0
            [offset_TD.view(num_tokens - 1, dim), weight_D],  # 8-byte offset
        ]

    def torchtitan_reference(self):
        from torchtitan.models.muse_spark.model import MuseSparkRMSNorm

        forward = inspect.unwrap(MuseSparkRMSNorm.forward)

        def reference(x_TD, weight_D, *, gain_center, eps):
            with torch.device("cuda"):
                norm = MuseSparkRMSNorm.Config(
                    normalized_shape=x_TD.shape[-1],
                    eps=eps,
                    elementwise_affine=weight_D is not None,
                    gain_center=gain_center,
                ).build()
            norm.forward = types.MethodType(forward, norm)
            params = {} if weight_D is None else {"weight": weight_D}
            return torch.func.functional_call(norm, params, (x_TD,))

        return reference


if __name__ == "__main__":
    unittest.main()

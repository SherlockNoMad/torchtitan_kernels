# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inductor-Triton backend of ``torchtitan_kernels.interfaces.flux_cat_attn_gelu``.

See README.md for the specializations, target, and performance.
"""

from torchtitan_kernels.kernels.inductor_triton.runtime import FrozenRegion

REGION = FrozenRegion("flux_cat_attn_gelu", __name__)

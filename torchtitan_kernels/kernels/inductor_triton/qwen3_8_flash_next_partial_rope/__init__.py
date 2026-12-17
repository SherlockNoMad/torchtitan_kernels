# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inductor-Triton backend of ``torchtitan_kernels.interfaces.qwen3_8_flash_next_partial_rope``.

See README.md for the specializations, target, and performance.
"""

from torchtitan_kernels.kernels.inductor_triton.runtime import FrozenRegion

REGION = FrozenRegion("qwen3_8_flash_next_partial_rope", __name__)

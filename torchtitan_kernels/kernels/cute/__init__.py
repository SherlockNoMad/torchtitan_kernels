# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CuTe DSL backend: hand-written CuTe DSL kernels (nvidia-cutlass-dsl).

Each kernel package holds ``kernel.py`` (the kernel, as written and verified)
and an ``__init__.py`` that registers it as custom ops in the
``torchtitan_kernels_cute`` namespace with autograd.
"""

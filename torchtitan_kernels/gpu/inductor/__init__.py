# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inductor backend: kernels frozen from Inductor's output of torchtitan functions.

``generate.py`` compiles the eager function a ``@kernel_override`` declares and
writes the kernel's ``generated/`` modules; ``runtime.py`` runs them with no
compiler but Triton.
"""

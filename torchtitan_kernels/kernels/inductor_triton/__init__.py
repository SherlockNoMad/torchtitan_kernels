# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inductor-Triton backend: Inductor's Triton kernels for an op's native reference, frozen.

``generate.py`` compiles the native reference with Inductor and writes a
kernel's ``generated/`` modules; ``runtime.py`` runs them with no compiler but
Triton.
"""

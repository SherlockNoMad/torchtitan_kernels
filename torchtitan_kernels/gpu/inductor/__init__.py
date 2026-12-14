# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inductor backend: kernels frozen from Inductor's output of torchtitan regions.

``dump_local_compile.py`` generates a kernel's ``generated/`` modules from a
``local_compile`` region; ``runtime.py`` runs them with no compiler but Triton.
"""

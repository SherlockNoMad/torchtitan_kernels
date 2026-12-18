# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kernel implementations, one subpackage per backend.

A backend is how kernels are made and for which hardware: ``inductor_triton``
(Inductor-generated Triton) and ``triton`` (hand-written Triton); later, e.g.,
``inductor_helion``, or ROCm and TPU kernels. Each backend owns its runtime
and tools and registers its custom ops in its own namespace
(``custom_ops.py``).
"""

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Hand-written Triton kernels, one package per op (``<op>/``): its kernels,
the ``TritonOp`` (``runtime.py``) that runs them, and a README with their
numerics, the target they hold on, and performance."""

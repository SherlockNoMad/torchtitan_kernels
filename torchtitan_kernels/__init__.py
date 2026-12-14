# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in kernels for torchtitan.

``interfaces/`` has one module per op: its native (eager PyTorch) reference,
the backends that implement it, and the numerics each backend declares.
``kernels/`` has one subpackage per backend. Importing this package loads no
kernels; an op's interface loads its backends when imported.
"""

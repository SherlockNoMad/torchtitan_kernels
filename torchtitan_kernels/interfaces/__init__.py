# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""PyTorch interfaces, one module per op.

Each module defines the op's ``Backend`` enum, its native reference
(``native_<op>``), the ``Numerics`` each backend declares (``get_numerics``),
and ``<op>(..., backend=...)``, which runs forward and backward on the chosen
backend.
"""

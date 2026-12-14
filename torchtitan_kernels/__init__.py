# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in kernels for torchtitan, one subpackage per hardware backend.

Importing this package loads no kernels; each kernel loads when imported.
"""

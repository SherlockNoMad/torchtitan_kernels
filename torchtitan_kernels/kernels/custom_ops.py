# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How every backend registers its kernels as custom ops.

Each backend registers an op's forward and backward as CUDA custom ops in its
own namespace (``torchtitan_kernels_<backend>``), with fake implementations,
so torch.compile, export, fake tensors and dispatch modes see them; an
autograd function calls them. A plain eager call skips the dispatch
(``plain_eager``) and runs the same implementation directly.
"""

from collections.abc import Callable, Sequence
from typing import Any

import torch


def define_op(
    namespace: str, name: str, impl: Callable, fake: Callable
) -> Callable[..., Any]:
    """``impl``, a function with annotated arguments, as the CUDA custom op
    ``namespace::name``, with ``fake`` its fake implementation; returns the
    op."""
    op = torch.library.custom_op(
        f"{namespace}::{name}", impl, mutates_args=(), device_types="cuda"
    )
    op.register_fake(fake)
    return op


def plain_eager(tensors: Sequence[torch.Tensor]) -> bool:
    """Whether a custom op call on ``tensors`` would only run its CUDA
    implementation: no torch.compile or torch.export tracing, no dispatch or
    function mode (fake tensors, make_fx, functionalization, selective
    activation checkpointing), no functorch transform, and plain CUDA tensors
    (no subclass such as FakeTensor or DTensor). Calling the implementation
    directly then skips the dispatch, about 15 us per call."""
    # TODO: private PyTorch APIs; a public check of whether a custom op call
    # would run only its backend implementation would replace them.
    return (
        not torch.compiler.is_compiling()
        and torch._C._len_torch_dispatch_stack() == 0
        and not torch._C._is_torch_function_mode_enabled()
        and torch._C._functorch.peek_interpreter_stack() is None
        and all(type(t) is torch.Tensor and t.is_cuda for t in tensors)
    )

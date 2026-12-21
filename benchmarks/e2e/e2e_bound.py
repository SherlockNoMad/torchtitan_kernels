# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kernels with their backend bound, by attribute name: ``e2e_bound.<op>__<backend>``
is ``<op>(..., backend=<backend>)``, through the op's adapter in e2e_adapters.py
when it has one. torchtitan's ``override.kernels`` takes such a
``module.attribute`` path."""

import importlib
from collections.abc import Callable
from typing import Any

import e2e_adapters


def __getattr__(attr: str) -> Callable[..., Any]:
    op, sep, backend = attr.rpartition("__")
    if attr.startswith("__") or not (sep and op and backend):
        raise AttributeError(f"module {__name__!r} has no attribute {attr!r}")
    fn = getattr(e2e_adapters, op, None)
    if fn is None:
        fn = getattr(importlib.import_module(f"torchtitan_kernels.interfaces.{op}"), op)

    # A function, not a functools.partial: torchtitan logs the kernel's
    # __module__ and __qualname__, which a partial lacks.
    def kernel(*args: Any, **kwargs: Any) -> Any:
        return fn(*args, backend=backend, **kwargs)

    kernel.__name__ = kernel.__qualname__ = attr
    globals()[attr] = kernel
    return kernel

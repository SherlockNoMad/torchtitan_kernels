# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How every backend launches its Triton kernels, with little host time.

``kernel[grid](*args, **kwargs)`` on a ``@triton.jit`` function runs
``JITFunction.run``, about 9 us of Python per launch on top of the compiled
kernel's own launcher (3.5 us; Grace CPU, Triton 3.9): it formats the
compile options into a string for its cache key, and builds launch metadata
and calls the launch hooks (empty ``HookChain``s) even when no hook is set.
In a host-bound step (the main thread on-CPU all step) that time is the
step's.

``TritonLauncher`` launches the same compiled kernel with what
``JITFunction.run`` must compute per call and nothing else: Triton's binder
(argument specialization: dtypes, pointer alignment, integer ranges and
divisibility), a lookup of the kernel compiled for that specialization, and
the compiled kernel's launcher. A specialization's first launch, and any
launch while a hook that changes ``JITFunction.run``'s behavior is set, goes
through ``JITFunction.run``, which compiles the kernel (or finds it in its
cache) exactly as before. The kernels and their bits don't change.

``cdiv`` and ``next_power_of_2`` are ``triton.cdiv`` and
``triton.next_power_of_2`` for host code: Triton's are ``ConstexprFunction``s,
about 1 us per call from Python.
"""

from collections.abc import Callable, Sequence
from typing import Any

import triton
from triton import knobs
from triton.runtime.driver import driver


def cdiv(a: int, b: int) -> int:
    """``triton.cdiv(a, b)`` for host code."""
    return (a + (b - 1)) // b


def next_power_of_2(n: int) -> int:
    """``triton.next_power_of_2(n)`` for host code (0 for 0, as Triton's)."""
    n -= 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n |= n >> 32
    return n + 1


_NOT_PRESENT = object()


class TritonLauncher:
    """A ``@triton.jit`` function, launched as ``launcher[grid](*args,
    **kwargs)`` with the arguments ``fn[grid]`` takes (see the module
    docstring).

    Kernel modules apply it to each kernel they launch, above
    ``@triton.jit``::

        @TritonLauncher
        @triton.jit
        def _kernel(X, Y, N, BLOCK: tl.constexpr): ...

        _kernel[(cdiv(n, 1024),)](x, y, n, BLOCK=1024, num_warps=4)

    ``options`` are compile options every launch takes (``FrozenTritonKernel``
    passes Inductor's ``num_warps``, ``num_stages``, ...), on top of each
    launch's keyword arguments.
    """

    def __init__(self, fn: triton.runtime.JITFunction, **options: Any) -> None:
        self.fn = fn
        self.options = options
        # Compiled kernels, by device, argument specialization, the launch's
        # compile options and the knobs JITFunction.run adds to them.
        self._compiled: dict[tuple[Any, ...], Any] = {}

    def __getitem__(self, grid: Any) -> Callable[..., None]:
        return lambda *args, **kwargs: self.run(grid, args, kwargs)

    def run(self, grid: Any, args: Sequence[Any], kwargs: dict[str, Any]) -> None:
        """Launch on the current stream, as ``fn[grid](*args, **kwargs)``."""
        # What JITFunction.run does per launch (Triton is pinned by the
        # kernels' validated targets): bind and specialize the arguments, then
        # look the compiled kernel up by the specialization and options.
        # TODO: this reaches into Triton internals (JITFunction.device_caches,
        # its binder, used_global_vals, HookChain.calls, CompiledKernel's
        # launcher signature); a public low-overhead launch API in Triton
        # would replace it.
        fn = self.fn
        device = driver.active.get_current_device()
        params, specialization, options = fn.device_caches[device][-1](*args, **kwargs)
        key = (
            device,
            *specialization,
            *options.items(),
            knobs.runtime.debug,
            knobs.compilation.instrumentation_mode,
            knobs.compilation.fpsan_homomorphic_casts,
        )
        kernel = self._compiled.get(key)
        # Hooks that change JITFunction.run's behavior take its path.
        if (
            kernel is None
            or fn.pre_run_hooks
            or knobs.runtime.add_stages_inspection_hook is not None
        ):
            self._compiled[key] = fn.run(
                *args, grid=grid, warmup=False, **kwargs, **self.options
            )
            return
        # As JITFunction.run: a global the kernel read must keep its value.
        for (name, _), (value, globals_dict) in fn.used_global_vals.items():
            if globals_dict.get(name, _NOT_PRESENT) != value:
                raise RuntimeError(
                    f"Global variable {name} has changed since we compiled this "
                    f"kernel, from {value} to {globals_dict.get(name)}"
                )
        if callable(grid):
            grid = grid(params)
        grid_x = grid[0]
        grid_y = grid[1] if len(grid) > 1 else 1
        grid_z = grid[2] if len(grid) > 2 else 1
        stream = driver.active.get_current_stream(device)
        launch_args = params.values()
        enter_hook = knobs.runtime.launch_enter_hook
        exit_hook = knobs.runtime.launch_exit_hook
        if enter_hook.calls or exit_hook.calls:
            # A hook (a profiler's) reads the launch metadata.
            metadata = kernel.launch_metadata(grid, stream, *launch_args)
        else:
            # No hook to call: launch without metadata, as with no hook set.
            metadata = enter_hook = exit_hook = None
        kernel.run(
            grid_x,
            grid_y,
            grid_z,
            stream,
            kernel.function,
            kernel.packed_metadata,
            metadata,
            enter_hook,
            exit_hook,
            *launch_args,
        )

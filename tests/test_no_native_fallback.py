# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Every kernel backend the e2e benchmark binds takes each model's inputs: no
call falls back to native.

benchmarks/e2e binds each override's op to its first bitwise kernel backend
(``e2e_kernels.bound_backend``). A dispatcher runs ``native_<op>`` for inputs
that backend's kernels don't take (``covers``): the same bits, so only the step
time would show it. For every ``MODEL_DIMS`` entry at ``TOKENS`` (the op test's
``model_case`` and ``make_inputs``, as benchmarks/bench.py builds them; they
include the documented model layouts, such as ``mla_kv.model_layout``'s
slices), this runs the op on the bound backend up to its kernel and checks
that it gets there: it doesn't run native (``e2e_fallbacks.hook_native``, the
hook the e2e runs count with) and doesn't raise (a triton kernel's
``covers``, or no ``inductor_triton`` specialization that fits, which would
fail the run).

No GPU: the inputs are fake CUDA tensors (``covers`` and specialization
matching read only sizes, strides, dtypes and devices), and the op stops where
a kernel would launch (``TritonOp.__call__``, ``FrozenRegion._forward``; a
backend with its own custom op runs its fake implementation). An op whose
``make_inputs`` reads data (document lengths, expert counts) builds them on
the CPU, then as fake CUDA tensors of the same layout.

A backward that runs native's ops for a non-contiguous tangent
(``e2e_fallbacks.EAGER_BACKWARD_OPS``) depends on the model's tangents, which
this doesn't see; the e2e runs count it.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.overrides import TorchFunctionMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "benchmarks" / "e2e"))

import bench  # noqa: E402
import e2e_fallbacks  # noqa: E402
import e2e_kernels  # noqa: E402
from contract import _FAKE_ERRORS  # noqa: E402
from torchtitan_kernels.kernels.inductor_triton import (  # noqa: E402
    runtime as inductor_runtime,
)
from torchtitan_kernels.kernels.triton import runtime as triton_runtime  # noqa: E402

#: Token counts each model's case runs at: the bitwise check's, and an e2e
#: config's microbatch.
TOKENS = (4096, 16384)

#: (op, MODEL_DIMS key) -> why the bound backend doesn't take that model's
#: inputs. Expected to fail; one that passes fails until its entry goes.
KNOWN_GAPS: dict[tuple[str, str], str] = {}


class _KernelReached(Exception):
    """The op got to its kernel: the dry run stops there."""


class _RanNative(Exception):
    """The dispatcher ran native_<op> for the bound backend."""


def _reach(*args: object, **kwargs: object) -> None:
    raise _KernelReached


def _is_cuda(value: object) -> bool:
    if isinstance(value, torch.device):
        return value.type == "cuda"
    return isinstance(value, str) and value.split(":")[0] == "cuda"


class _CudaOnCpu(TorchFunctionMode):
    """Builds on the CPU the tensors code asks for on CUDA, and normal draws
    (activations, weights, tangents: values nothing here reads) on the meta
    device, sizes only."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.cuda:
            return args[0]
        kwargs = dict(kwargs or {})
        if func in (torch.randn, torch.randn_like) and "generator" not in kwargs:
            kwargs["device"] = "meta"
        elif _is_cuda(kwargs.get("device")):
            kwargs["device"] = "cpu"
        args = tuple("cpu" if _is_cuda(a) else a for a in args)  # .to("cuda")
        return func(*args, **kwargs)


def _as_fake_cuda(t: torch.Tensor, mode: FakeTensorMode) -> torch.Tensor:
    """A fake CUDA tensor with ``t``'s dtype, sizes, strides, storage offset
    and requires_grad."""
    extent = sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1
    with mode:
        base = torch.empty(
            t.storage_offset() + extent if t.numel() else 0,
            dtype=t.dtype,
            device="cuda",
        )
        view = base.as_strided(t.shape, t.stride(), t.storage_offset())
    return view.requires_grad_(t.requires_grad)


def _fake_inputs(test: object, case: object, mode: FakeTensorMode) -> list[object]:
    """``test.make_inputs(case)``'s primals as fake CUDA tensors."""
    try:
        with mode:
            primals, _ = test.make_inputs(case)
        return primals
    except _FAKE_ERRORS:
        pass  # it reads data (lengths, counts): build those on the CPU
    with _CudaOnCpu():
        primals, _ = test.make_inputs(case)
    return [
        _as_fake_cuda(p, mode) if isinstance(p, torch.Tensor) else p for p in primals
    ]


def _bound_ops() -> dict[str, str]:
    """Every interface with a kernel backend the e2e runs bind -> that backend."""
    return {
        op: backend
        for op in bench.kernel_ops()
        if (backend := e2e_kernels.bound_backend(op)) is not None
    }


BOUND = _bound_ops()


class TestBoundBackendTakesModelInputs(unittest.TestCase):
    """One test per op: a subtest per MODEL_DIMS entry and token count."""

    def _check(self, op: str) -> None:
        backend = BOUND[op]
        test = bench._test_case(op)
        model_dims = sys.modules[type(test).OP.__module__].MODEL_DIMS

        def ran_native(args: dict[str, object]) -> None:
            raise _RanNative(
                ", ".join(f"{k}={e2e_fallbacks.describe(v)}" for k, v in args.items())
            )

        undo = e2e_fallbacks.hook_native(op, backend, ran_native)
        self.addCleanup(undo)
        for patch in (
            mock.patch.object(triton_runtime.TritonOp, "__call__", _reach),
            mock.patch.object(inductor_runtime.FrozenRegion, "_forward", _reach),
            mock.patch.object(
                inductor_runtime._FrozenRegionFunction, "apply", staticmethod(_reach)
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        for model, dims in model_dims.items():
            for num_tokens in TOKENS:
                with self.subTest(model=model, tokens=num_tokens):
                    case = test.model_case(model, dims, num_tokens)
                    problem = self._problem(test, case, backend)
                    gap = KNOWN_GAPS.get((op, model))
                    if gap is None:
                        self.assertIsNone(problem, f"{backend}: {problem}")
                    else:
                        self.assertIsNotNone(
                            problem,
                            f"{backend} now takes these inputs: drop KNOWN_GAPS"
                            f"[{(op, model)!r}] ({gap})",
                        )

    @staticmethod
    def _problem(test: object, case: object, backend: str) -> str | None:
        """Why ``case`` doesn't reach the ``backend`` kernel, or None."""
        mode = FakeTensorMode()
        primals = _fake_inputs(test, case, mode)
        try:
            with mode:
                type(test).OP(*primals, **test.scalars(case), backend=backend)
        except _KernelReached:
            pass
        except _RanNative as e:
            return f"falls back to native for {e}"
        except (ValueError, NotImplementedError) as e:
            return f"raises {type(e).__name__}: {str(e)[:400]}"
        return None


for _op in BOUND:
    setattr(
        TestBoundBackendTakesModelInputs,
        f"test_{_op}",
        lambda self, op=_op: self._check(op),
    )


if __name__ == "__main__":
    unittest.main()

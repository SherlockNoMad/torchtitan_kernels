# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The checks every op's tests run, as a mixin.

An op's test case subclasses ``OpContract`` and ``unittest.TestCase`` and sets:

- ``OP``: the interface function, ``op(*primals, backend=...)``;
- ``NATIVE``: its native reference;
- ``BACKEND``, ``get_numerics``: the interface's ``Backend`` and numerics;
- ``REGION``: the ``inductor_triton`` backend's ``FrozenRegion``, or None for
  an op without one;
- ``CASES``: shape cases ``make_inputs`` takes, production shapes first;
- ``make_inputs(case, seed)``: ``(primals, tangents)``; primals that take a
  gradient require grad; one tangent per output (None for an output that
  takes no gradient);
- optionally ``model_case(model, dims, num_tokens)`` (the case a model runs,
  for benchmarks; the default is ``(num_tokens, dims)``), ``scalars(case)``
  (the non-tensor arguments the op takes by
  keyword, such as an epsilon; passed to ``OP``, ``NATIVE`` and the torchtitan
  reference), ``torchtitan_reference()`` (the torchtitan function the native
  reference copies, or None if torchtitan isn't installed), and
  ``unsupported_inputs(backend)`` (primals that backend must reject).

Batch invariance runs the first k tokens alone, for every case and every k in
``batch_splits(primals)``, and compares them with the same tokens in the full
batch: every output, and the gradient of every primal indexed by token. It slices dim 0 of those;
``NON_TOKEN_PRIMALS`` lists the primals that aren't indexed by token (weights,
per-head parameters), which are passed whole and whose gradients, sums over
every token, aren't compared. An op that mixes tokens within a sequence
overrides ``batch_splits`` to split at sequence boundaries; an op whose token
dim isn't dim 0 overrides ``slice_tokens``.
"""

import importlib
import importlib.util
from unittest import mock

import torch

from torchtitan_kernels.kernels.inductor_triton.runtime import FrozenTritonKernel

HAS_TORCHTITAN = importlib.util.find_spec("torchtitan") is not None


def as_tuple(outputs):
    return (outputs,) if isinstance(outputs, torch.Tensor) else tuple(outputs)


def forward_backward(fn, primals, tangents, **kwargs):
    """Outputs, then the gradient of every primal that requires grad."""
    # detach, not clone: a clone of a strided view is contiguous.
    primals = [
        p.detach().requires_grad_(p.requires_grad) if isinstance(p, torch.Tensor) else p
        for p in primals
    ]
    outputs = as_tuple(fn(*primals, **kwargs))
    diff = [p for p in primals if isinstance(p, torch.Tensor) and p.requires_grad]
    diff_outputs = [o for o in outputs if o.requires_grad]
    diff_tangents = [t for o, t in zip(outputs, tangents) if o.requires_grad]
    grads = (
        torch.autograd.grad(diff_outputs, diff, diff_tangents) if diff_outputs else ()
    )
    return [o.detach() for o in outputs] + list(grads)


class OpContract:
    OP = None
    NATIVE = None
    BACKEND = None
    get_numerics = None
    REGION = None
    CASES = ()
    NON_TOKEN_PRIMALS: tuple[int, ...] = ()

    def make_inputs(self, case, seed=0):
        raise NotImplementedError

    def torchtitan_reference(self):
        return None

    def unsupported_inputs(self, backend):
        return []

    def scalars(self, case):
        return {}

    def model_case(self, model, dims, num_tokens):
        """The case for ``MODEL_DIMS[model]`` (``dims``) at ``num_tokens``
        tokens, as the model runs the op; benchmarks/bench.py measures these.
        The default fits cases written ``(num_tokens, dims)``."""
        return (num_tokens, dims)

    def batch_splits(self, primals):
        num_tokens = next(
            p.shape[0]
            for i, p in enumerate(primals)
            if i not in self.NON_TOKEN_PRIMALS and isinstance(p, torch.Tensor)
        )
        # At least 2 tokens: backends compile symbolic sizes as >= 2.
        candidates = (2, num_tokens // 3, num_tokens - 1)
        return sorted({k for k in candidates if 2 <= k < num_tokens})

    def slice_tokens(self, tensors, k):
        # A dense copy in the same dim order: the layout a k-token batch has.
        return [
            t[:k].clone(memory_format=torch.preserve_format)
            if isinstance(t, torch.Tensor)
            else t
            for t in tensors
        ]

    # -- helpers ------------------------------------------------------------

    def assert_bitwise(self, got, want):
        for g, w in zip(got, want, strict=True):
            self.assertEqual((g.shape, g.dtype), (w.shape, w.dtype))
            same = torch.equal(
                g.reshape(-1).contiguous().view(torch.uint8),
                w.reshape(-1).contiguous().view(torch.uint8),
            )
            mismatched = (g != w).float().mean().item() if not same else 0.0
            self.assertTrue(same, f"{mismatched:.2e} of elements differ")

    def _backends(self, claim):
        return [
            b.value
            for b in type(self).BACKEND
            if getattr(type(self).get_numerics(b.value), claim)
        ]

    def _op(self, *primals, **kwargs):
        return type(self).OP(*primals, **kwargs)

    # -- checks -------------------------------------------------------------

    def test_model_cases(self):
        # Every MODEL_DIMS entry's case builds and runs (CASES cover each
        # distinct dims; benchmarks/bench.py measures every entry).
        model_dims = importlib.import_module(type(self).OP.__module__).MODEL_DIMS
        for model, dims in model_dims.items():
            with self.subTest(model=model):
                case = self.model_case(model, dims, 64)
                primals, tangents = self.make_inputs(case)
                forward_backward(
                    type(self).NATIVE, primals, tangents, **self.scalars(case)
                )

    def test_bitwise_with_native(self):
        native = type(self).NATIVE
        backends = [b for b in self._backends("is_bitwise") if b != "native"]
        if not backends:
            self.skipTest("no backend besides native claims bitwise")
        for backend in backends:
            for case in self.CASES:
                with self.subTest(backend=backend, case=case):
                    primals, tangents = self.make_inputs(case)
                    kw = self.scalars(case)
                    self.assert_bitwise(
                        forward_backward(
                            self._op, primals, tangents, backend=backend, **kw
                        ),
                        forward_backward(native, primals, tangents, **kw),
                    )

    def test_native_matches_torchtitan(self):
        if not HAS_TORCHTITAN:
            self.skipTest("torchtitan is not installed")
        reference = self.torchtitan_reference()
        if reference is None:
            self.skipTest("no torchtitan reference")
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                self.assert_bitwise(
                    forward_backward(type(self).NATIVE, primals, tangents, **kw),
                    forward_backward(reference, primals, tangents, **kw),
                )

    def test_deterministic(self):
        primals, tangents = self.make_inputs(self.CASES[0])
        kw = self.scalars(self.CASES[0])
        for backend in self._backends("is_deterministic"):
            with self.subTest(backend=backend):
                self.assert_bitwise(
                    forward_backward(
                        self._op, primals, tangents, backend=backend, **kw
                    ),
                    forward_backward(
                        self._op, primals, tangents, backend=backend, **kw
                    ),
                )

    def test_batch_invariant(self):
        backends = self._backends("is_batch_invariant")
        if not backends:
            self.skipTest("no backend claims batch invariance")
        for case in self.CASES:
            primals, tangents = self.make_inputs(case)
            kw = self.scalars(case)
            is_token = [i not in self.NON_TOKEN_PRIMALS for i in range(len(primals))]
            # forward_backward returns the outputs, then one gradient per
            # primal that requires grad, in order; keep outputs and
            # token-indexed gradients.
            grad_is_token = [
                token
                for p, token in zip(primals, is_token)
                if isinstance(p, torch.Tensor) and p.requires_grad
            ]

            def compared(results):
                num_outputs = len(results) - len(grad_is_token)
                keep = [True] * num_outputs + grad_is_token
                return [r for r, kept in zip(results, keep) if kept]

            for backend in backends:
                batch = forward_backward(
                    self._op, primals, tangents, backend=backend, **kw
                )
                for k in self.batch_splits(primals):
                    with self.subTest(backend=backend, case=case, split=k):
                        alone_primals = [
                            self.slice_tokens([p], k)[0] if token else p
                            for p, token in zip(primals, is_token)
                        ]
                        alone = forward_backward(
                            self._op,
                            alone_primals,
                            self.slice_tokens(tangents, k),
                            backend=backend,
                            **kw,
                        )
                        self.assert_bitwise(
                            compared(alone), self.slice_tokens(compared(batch), k)
                        )

    def test_inductor_triton_opcheck(self):
        region = type(self).REGION
        if region is None:
            self.skipTest("no inductor_triton backend")
        primals, tangents = self.make_inputs(self.CASES[0])
        spec = region.specialization(primals)
        primals = [p.detach() for p in primals]
        forward_outputs = region.forward_op(spec, primals)
        for op, args in [
            (region.forward_op, (spec, primals)),
            (region.backward_op, (spec, primals, forward_outputs, tangents)),
        ]:
            torch.library.opcheck(
                op, args, test_utils=("test_schema", "test_faketensor")
            )

    def assert_every_launch_config_bitwise(self, primals, tangents, **kwargs):
        """Run ``primals`` with each of the inductor_triton kernels' launch
        configs in turn, bitwise with native: configs are tuned per problem
        size, so small test shapes otherwise run only the first."""
        region = type(self).REGION
        num_configs = max(
            len(kernel.configs)
            for module in region.specializations.values()
            for kernel in vars(module).values()
            if isinstance(kernel, FrozenTritonKernel)
        )
        want = forward_backward(type(self).NATIVE, primals, tangents, **kwargs)
        for i in range(num_configs):

            def config_index(kernel, args, i=i):
                return min(i, len(kernel.configs) - 1)

            with self.subTest(config=i), mock.patch.object(
                FrozenTritonKernel, "config_index", config_index
            ):
                got = forward_backward(
                    self._op, primals, tangents, backend="inductor_triton", **kwargs
                )
                self.assert_bitwise(got, want)

    def test_inductor_triton_every_launch_config(self):
        if type(self).REGION is None:
            self.skipTest("no inductor_triton backend")
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                self.assert_every_launch_config_bitwise(
                    primals, tangents, **self.scalars(case)
                )

    def _accelerated_backends(self):
        return [b.value for b in type(self).BACKEND if b.value != "native"]

    def test_torch_compile_dynamic(self):
        if not self._accelerated_backends():
            self.skipTest("native only")
        compiled = torch.compile(
            type(self).OP, fullgraph=True, backend="aot_eager", dynamic=True
        )
        for backend in self._accelerated_backends():
            for case in self.CASES[:2]:
                with self.subTest(backend=backend, case=case):
                    primals, tangents = self.make_inputs(case)
                    kw = dict(self.scalars(case), backend=backend)
                    self.assert_bitwise(
                        forward_backward(compiled, primals, tangents, **kw),
                        forward_backward(self._op, primals, tangents, **kw),
                    )

    def test_cuda_graph(self):
        if not self._accelerated_backends():
            self.skipTest("native only")
        primals, tangents = self.make_inputs(self.CASES[0])
        for backend in self._accelerated_backends():
            kw = dict(self.scalars(self.CASES[0]), backend=backend)
            with self.subTest(backend=backend):
                static = [
                    p.detach().requires_grad_(p.requires_grad)
                    if isinstance(p, torch.Tensor)
                    else p
                    for p in primals
                ]
                # Warm up on a side stream, then capture.
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    forward_backward(self._op, static, tangents, **kw)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = forward_backward(self._op, static, tangents, **kw)
                graph.replay()
                self.assert_bitwise(
                    captured, forward_backward(self._op, primals, tangents, **kw)
                )

    def test_unsupported_raise(self):
        primals, _ = self.make_inputs(self.CASES[0])
        kw = self.scalars(self.CASES[0])
        with self.assertRaisesRegex(ValueError, "Unknown backend"):
            self._op(*primals, backend="no_such_backend", **kw)
        for backend in self._accelerated_backends():
            for i, bad in enumerate(self.unsupported_inputs(backend)):
                with self.subTest(backend=backend, case=i):
                    with self.assertRaises(ValueError):
                        self._op(*bad, backend=backend, **kw)

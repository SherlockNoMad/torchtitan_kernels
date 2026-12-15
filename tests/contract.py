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
- optionally ``torchtitan_reference()`` (the torchtitan function the native
  reference copies, or None if torchtitan isn't installed),
  ``unsupported_inputs(backend)`` (primals that backend must reject), and
  ``region_inputs(primals)`` (for an op with scalar arguments: the tensor
  inputs and the scalars, by name, that ``REGION`` takes).

Batch invariance slices dim 0 (tokens) of every primal, output and tangent;
override ``slice_tokens`` for ops whose inputs don't all start with tokens.
"""

import importlib.util

import torch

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

    def make_inputs(self, case, seed=0):
        raise NotImplementedError

    def torchtitan_reference(self):
        return None

    def unsupported_inputs(self, backend):
        return []

    def region_inputs(self, primals):
        return primals, {}

    def slice_tokens(self, tensors, k):
        return [t[:k] if isinstance(t, torch.Tensor) else t for t in tensors]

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

    def test_bitwise_with_native(self):
        native = type(self).NATIVE
        backends = [b for b in self._backends("is_bitwise") if b != "native"]
        if not backends:
            self.skipTest("no backend besides native claims bitwise")
        for backend in backends:
            for case in self.CASES:
                with self.subTest(backend=backend, case=case):
                    primals, tangents = self.make_inputs(case)
                    self.assert_bitwise(
                        forward_backward(self._op, primals, tangents, backend=backend),
                        forward_backward(native, primals, tangents),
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
                self.assert_bitwise(
                    forward_backward(type(self).NATIVE, primals, tangents),
                    forward_backward(reference, primals, tangents),
                )

    def test_deterministic(self):
        primals, tangents = self.make_inputs(self.CASES[0])
        for backend in self._backends("is_deterministic"):
            with self.subTest(backend=backend):
                self.assert_bitwise(
                    forward_backward(self._op, primals, tangents, backend=backend),
                    forward_backward(self._op, primals, tangents, backend=backend),
                )

    def test_batch_invariant(self):
        primals, tangents = self.make_inputs(self.CASES[0])
        k = max(2, primals[0].shape[0] // 3)
        for backend in self._backends("is_batch_invariant"):
            with self.subTest(backend=backend):
                batch = forward_backward(self._op, primals, tangents, backend=backend)
                alone = forward_backward(
                    self._op,
                    self.slice_tokens(primals, k),
                    self.slice_tokens(tangents, k),
                    backend=backend,
                )
                self.assert_bitwise(alone, self.slice_tokens(batch, k))

    def test_inductor_triton_opcheck(self):
        region = type(self).REGION
        if region is None:
            self.skipTest("no inductor_triton backend")
        primals, tangents = self.make_inputs(self.CASES[0])
        primals, scalars = self.region_inputs(primals)
        spec = region.specialization(primals, scalars)
        primals = [p.detach() for p in primals]
        forward_outputs = region.forward_op(spec, primals)
        ops = [(region.forward_op, (spec, primals))]
        if getattr(region, "backward_op", None) is not None:
            module = region.specializations[spec]
            grad_tangents = [tangents[i] for i in module.TANGENT_OUTPUTS]
            ops.append(
                (region.backward_op, (spec, primals, forward_outputs, grad_tangents))
            )
        for op, args in ops:
            torch.library.opcheck(
                op, args, test_utils=("test_schema", "test_faketensor")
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
                    self.assert_bitwise(
                        forward_backward(compiled, primals, tangents, backend=backend),
                        forward_backward(self._op, primals, tangents, backend=backend),
                    )

    def test_cuda_graph(self):
        if not self._accelerated_backends():
            self.skipTest("native only")
        primals, tangents = self.make_inputs(self.CASES[0])
        for backend in self._accelerated_backends():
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
                    forward_backward(self._op, static, tangents, backend=backend)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = forward_backward(
                        self._op, static, tangents, backend=backend
                    )
                graph.replay()
                self.assert_bitwise(
                    captured,
                    forward_backward(self._op, primals, tangents, backend=backend),
                )

    def test_unsupported_raise(self):
        primals, _ = self.make_inputs(self.CASES[0])
        with self.assertRaisesRegex(ValueError, "Unknown backend"):
            self._op(*primals, backend="no_such_backend")
        for backend in self._accelerated_backends():
            for i, bad in enumerate(self.unsupported_inputs(backend)):
                with self.subTest(backend=backend, case=i):
                    with self.assertRaises(ValueError):
                        self._op(*bad, backend=backend)

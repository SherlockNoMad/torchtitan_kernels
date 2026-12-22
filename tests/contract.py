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
  keyword, such as an epsilon; passed to ``OP``, ``NATIVE``, ``REGION`` and
  the torchtitan reference), ``torchtitan_reference()`` (the torchtitan function the native
  reference copies, or None if torchtitan isn't installed), and
  ``unsupported_inputs(backend)`` (primals that backend must reject).

The numerics checks (bitwise with native, deterministic, batch invariant) run
every backend that declares the property; the bitwise check runs the CASES and
every model's case at 4096 tokens. The ``REGION`` checks below are the
``inductor_triton`` backend's alone.

The bitwise check runs again on the CASES with FSDP's parameter gradients:
each argument ``FSDP_BF16_PARAMETERS`` lists, where a case passes it in bf16,
gets ``grad_dtype`` fp32, as FSDP2 sets on its unsharded parameters (the
reduce dtype). Autograd then casts the parameter's gradient to fp32, not to
bf16, so it keeps the precision of the node that hands it on: unrounded fp32
where native reads the parameter by type promotion in an fp32 op
(``a.float() + dt_bias``), bf16 where an explicit cast's backward rounds it
(``A_log.float()``). A kernel must hand on the same bits. Plain bf16 leaves,
as the other checks use, round native's gradient to bf16 too.

The bitwise check runs once more on the CASES with another use of every
primal that takes a gradient (``p * 1.5``, made after the op, so autograd adds
its gradient to the primal's first), as a model's residual or tied weight
does. Native can hand autograd an input's gradient as several terms, one per
op that reads it (``x.square()`` and ``x * rstd``), which autograd adds one by
one: ``(other + a) + b``. A kernel that returns ``a + b`` is bitwise with
native alone, but rounds ``other + (a + b)`` differently.
``OTHER_USE_ORDER_EXCEPTIONS`` lists the interfaces known to differ, and why;
the check fails for a listed interface that no longer differs.

``COMPILE_OPTIONS`` records the Inductor options that ``torch.compile`` of the
native reference takes in benchmarks/bench.py, its baseline for the op's
kernels: the options of the kernel's recipe (such as ``strict_pointwise``,
which computes as CUDA eager does) that the kernel needs for its numerics,
bitwise with native or close to it, when default ``torch.compile`` doesn't
compute as native does. Ops that don't need any leave it empty; the test
checks that a recorded option is the recipe's and that default
``torch.compile`` does differ from native.

Batch invariance runs the first k tokens alone, for every case and every k in
``batch_splits(primals)``, and compares them with the same tokens in the full
batch: every output, and the gradient of every primal indexed by token. It slices dim 0 of those;
``NON_TOKEN_PRIMALS`` lists the primals that aren't indexed by token (weights,
per-head parameters), which are passed whole and whose gradients, sums over
every token, aren't compared. An op that mixes tokens within a sequence
overrides ``batch_splits`` to split at sequence boundaries; an op whose token
dim isn't dim 0 overrides ``slice_tokens``.

Each ``inductor_triton`` specialization (kernel) declares its own numerics
(``REGION.numerics``): the backend's, or more, for every input it can run. The
bitwise, determinism and batch-invariance checks run each kernel on every case
it can run (including cases dispatch gives another kernel) and check that
kernel's own claims; ``REGION`` takes the op's primals and scalars. The
backend's batch invariance also runs each case as dispatched, where a batch and
its first tokens can run different kernels. Every kernel must run on some test
case, except the int64-indexed copies and ``UNRUN_KERNELS`` (kernels no model
input dispatches to).

A larger batch can dispatch to another ``inductor_triton`` specialization (an
int64-indexed copy). For each model, the specializations its case reaches at
256 to 2^31 tokens (``model_case`` on fake inputs) each run the 256-token
case and must match the one it dispatches to. When ``make_inputs`` can't
build fake inputs, every specialization that fits the 256-token case runs it.
A reduction that adds in another order shows in a few tokens of 256 and can
hide at 2.
"""

import importlib
import importlib.util
import inspect
from unittest import mock

import torch
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensorMode,
    UnsupportedOperatorException,
)

HAS_TORCHTITAN = importlib.util.find_spec("torchtitan") is not None
# make_inputs that builds inputs from data (lengths, indices) can't run on
# fake tensors.
_FAKE_ERRORS = (
    DataDependentOutputException,
    DynamicOutputShapeException,
    UnsupportedOperatorException,
)


# Each interface's arguments (named as in the test's ``NATIVE``) that are
# model parameters bf16 under FSDP mixed precision in some model. Not listed:
# parameters every model keeps in fp32 (``preserve_dtype_params``: GDN's A_log
# and dt_bias in Qwen3.5-3.8, the Qwen3.5 gated norm's weight, DeepSeek V4's
# hc_*, Inkling 2's short convolution weights and block-mix queries) and
# buffers (expert biases, RoPE caches).
FSDP_BF16_PARAMETERS: dict[str, tuple[str, ...]] = {
    "attention_residual": ("projection_weight_1D", "norm_weight_D"),
    "deepseek_v4_compressor_pool": ("norm_weight_D",),
    "flux_qkv_split_qk_norm": ("query_weight_K", "key_weight_K"),
    "gdn_gate": ("A_log_H", "dt_bias_H"),
    "gpt_oss_expand_grouped_bias": ("bias_EO",),
    "grouped_offset_rmsnorm": ("weight_C",),
    "inkling2_dynamic_convolution": ("static_KD",),
    "inkling2_l2_clip": ("scale",),
    "inkling2_rms_norm": ("weight_D",),
    "input_dtype_sigmoid_gated_rmsnorm": ("weight_V",),
    "layer_norm": ("weight", "bias"),
    "muse_spark_input_scaled_rmsnorm": ("weight_D",),
    "muse_spark_residual": ("gate_D",),
    "muse_spark_rmsnorm": ("weight_D",),
    "offset_rmsnorm": ("weight_D",),
    "ple_conv": ("conv_weight_C1W",),
    "ple_gate": ("norm_key_weight_C", "norm_query_weight_C", "norm_conv_weight_C"),
    "residual_sum_and_offset_rmsnorm": ("weight_D",),
    "residual_sum_and_rmsnorm": ("weight_D",),
    "sigmoid_gated_rmsnorm": ("weight_V",),
}

# Interfaces whose bitwise backends differ from native once another use of an
# input adds its gradient first (see the module docstring): native hands the
# input these terms one by one, the kernel their sum. Whether to hand them on
# separately (slower backward, e.g. #348) is decided per interface; one that
# does is removed from here.
OTHER_USE_ORDER_EXCEPTIONS: dict[str, str] = {
    "cross_entropy_and_logsumexp": "fp32 logits: logsumexp and the target gather",
    "deepseek_v4_q_rms_rescale": "q: q.square() and q * rstd",
    "inkling2_block_mix": (
        "each block: its score and its mix; an fp32 partial: x.square() and x * rstd"
    ),
    "inkling2_dynamic_convolution": "x: x.float() for the windows and the residual",
    "inkling2_l2_clip": "fp32 x without a scale: the norm and x * factor",
    "inkling2_message_gate_input": "fp32 x and message: x.square() and x * rstd",
    "inkling2_short_convolution": "x: x.float() for the windows and the residual",
    "microbatch_load_balance_local_stats": "scores: normalize's norm and division",
    "ple_conv": "normed: one gather per tap",
    "qwen3_8_flash_next_rope": "query and key: x * cos and the rotated halves * sin",
}


def as_tuple(outputs):
    return (outputs,) if isinstance(outputs, torch.Tensor) else tuple(outputs)


def _same_bits(got, want):
    return torch.equal(
        got.reshape(-1).contiguous().view(torch.uint8),
        want.reshape(-1).contiguous().view(torch.uint8),
    )


def forward_backward(
    fn, primals, tangents, *, fsdp_params=(), other_use_first=False, **kwargs
):
    """Outputs, then the gradient of every primal that requires grad.

    ``fsdp_params``: the indices of primals that stand for FSDP's unsharded
    parameters, whose ``grad_dtype`` is the fp32 reduce dtype.
    ``other_use_first``: every primal that requires grad has another use,
    ``p * 1.5`` (with a seeded random tangent), whose gradient autograd adds
    to the primal's first."""
    # detach, not clone: a clone of a strided view is contiguous.
    primals = [
        p.detach().requires_grad_(p.requires_grad) if isinstance(p, torch.Tensor) else p
        for p in primals
    ]
    for i in fsdp_params:
        primals[i].grad_dtype = torch.float32
    outputs = as_tuple(fn(*primals, **kwargs))
    diff = [p for p in primals if isinstance(p, torch.Tensor) and p.requires_grad]
    diff_outputs = [o for o in outputs if o.requires_grad]
    diff_tangents = [t for o, t in zip(outputs, tangents) if o.requires_grad]
    if other_use_first:
        # Made after fn's nodes, so autograd runs their backward first.
        for i, p in enumerate(diff):
            generator = torch.Generator(p.device).manual_seed(i)
            diff_outputs.append(p * 1.5)
            diff_tangents.append(
                torch.randn(p.shape, generator=generator, device=p.device).to(p.dtype)
            )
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
    COMPILE_OPTIONS: dict[str, object] = {}
    # Kernels no test case runs: no model input dispatches to them.
    UNRUN_KERNELS: tuple[str, ...] = ()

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
            same = _same_bits(g, w)
            mismatched = (g != w).float().mean().item() if not same else 0.0
            self.assertTrue(same, f"{mismatched:.2e} of elements differ")

    def _backends(self, claim):
        return [
            b.value
            for b in type(self).BACKEND
            if getattr(type(self).get_numerics(b.value), claim)
        ]

    def _kernel_names(self):
        region = type(self).REGION
        return list(region.specializations) if region is not None else []

    def _kernels(self, backend, claim, primals, kw):
        """The kernels of ``backend`` that declare ``claim`` and can run
        ``primals``: for ``inductor_triton``, its fitting specializations (none
        for inputs it doesn't support, which claims don't cover); for another
        backend, None (its one kernel) if it declares ``claim``."""
        region = type(self).REGION
        if backend != "inductor_triton" or region is None:
            return [None] if getattr(type(self).get_numerics(backend), claim) else []
        return [
            spec
            for spec in self._fitting(primals, kw)
            if getattr(region.numerics(spec), claim)
        ]

    def _fitting(self, primals, kw):
        """The ``inductor_triton`` specializations that can run ``primals``."""
        try:
            return type(self).REGION.fitting_specializations(primals, **kw)
        except ValueError:  # inputs the backend doesn't support
            return []

    def _claimed(self, claim):
        """Whether a backend besides native, or an ``inductor_triton`` kernel,
        declares ``claim``."""
        region = type(self).REGION
        return any(b != "native" for b in self._backends(claim)) or any(
            getattr(region.numerics(s), claim) for s in self._kernel_names()
        )

    def _run(self, kernel, primals, tangents, **kwargs):
        """``forward_backward`` of the op, on ``kernel`` (an ``inductor_triton``
        specialization, whatever dispatch would pick) unless it is None."""
        if kernel is None:
            return forward_backward(self._op, primals, tangents, **kwargs)
        region = type(self).REGION
        with mock.patch.object(region, "specialization", return_value=kernel):
            return forward_backward(self._op, primals, tangents, **kwargs)

    def _op(self, *primals, **kwargs):
        return type(self).OP(*primals, **kwargs)

    def _token_results(self, primals, results):
        # forward_backward returns the outputs, then one gradient per primal
        # that requires grad, in order; keep outputs and token-indexed
        # gradients.
        grad_is_token = [
            i not in self.NON_TOKEN_PRIMALS
            for i, p in enumerate(primals)
            if isinstance(p, torch.Tensor) and p.requires_grad
        ]
        keep = [True] * (len(results) - len(grad_is_token)) + grad_is_token
        return [r for r, kept in zip(results, keep) if kept]

    def _specializations_as_tokens_grow(self, model, dims):
        """The specializations ``REGION`` dispatches ``model``'s case to at
        256, 512, ..., 2^31 tokens, from fake inputs (dispatch reads only sizes
        and strides); None if ``make_inputs`` can't build fake ones."""
        region, specs = type(self).REGION, []
        for num_tokens in (2**i for i in range(8, 32)):
            case = self.model_case(model, dims, num_tokens)
            try:
                with FakeTensorMode():
                    primals, _ = self.make_inputs(case)
            except _FAKE_ERRORS:
                return None
            try:
                spec = region.specialization(primals, **self.scalars(case))
            except ValueError:  # no specialization runs this many tokens
                break
            if spec not in specs:
                specs.append(spec)
        return specs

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
        if not self._claimed("is_bitwise"):
            self.skipTest("no backend or kernel besides native claims bitwise")
        # Also every model case at 4096 tokens: an order that differs from
        # native's only over many rows (a contraction's, or a weight
        # gradient's sum over tokens) can round the same at 256.
        model_dims = importlib.import_module(type(self).OP.__module__).MODEL_DIMS
        many_tokens = {
            repr(case): case
            for case in (self.model_case(m, d, 4096) for m, d in model_dims.items())
        }
        for case in [*self.CASES, *many_tokens.values()]:
            primals, tangents = self.make_inputs(case)
            kw = self.scalars(case)
            want = None
            for backend in self._accelerated_backends():
                for kernel in self._kernels(backend, "is_bitwise", primals, kw):
                    with self.subTest(backend=backend, kernel=kernel, case=case):
                        if want is None:
                            want = forward_backward(
                                type(self).NATIVE, primals, tangents, **kw
                            )
                        self.assert_bitwise(
                            self._run(kernel, primals, tangents, backend=backend, **kw),
                            want,
                        )

    def test_param_grads_under_fsdp_grad_dtype(self):
        # The bitwise check, with FSDP's grad_dtype on the bf16 parameters (see
        # the module docstring).
        op_name = type(self).OP.__module__.rsplit(".", 1)[1]
        names = FSDP_BF16_PARAMETERS.get(op_name, ())
        if not names:
            self.skipTest("no parameter that is bf16 under FSDP")
        if not self._claimed("is_bitwise"):
            self.skipTest("no backend or kernel besides native claims bitwise")
        args = list(
            inspect.signature(type(self).NATIVE, follow_wrapped=False).parameters
        )
        params = [args.index(name) for name in names]
        checked = set()
        for case in self.CASES:
            primals, tangents = self.make_inputs(case)
            fsdp_params = [
                i
                for i in params
                if isinstance(primals[i], torch.Tensor)
                and primals[i].dtype == torch.bfloat16
            ]
            if not fsdp_params:
                continue
            checked.update(fsdp_params)
            kw = self.scalars(case)
            run = dict(kw, fsdp_params=fsdp_params)
            want = None
            for backend in self._accelerated_backends():
                for kernel in self._kernels(backend, "is_bitwise", primals, kw):
                    with self.subTest(backend=backend, kernel=kernel, case=case):
                        if want is None:
                            want = forward_backward(
                                type(self).NATIVE, primals, tangents, **run
                            )
                        self.assert_bitwise(
                            self._run(
                                kernel, primals, tangents, backend=backend, **run
                            ),
                            want,
                        )
        self.assertEqual(checked, set(params), "a parameter no case passes in bf16")

    def test_bitwise_with_other_use_first(self):
        # The bitwise check, with another use of every primal that takes a
        # gradient, whose gradient autograd adds first (see the module
        # docstring).
        op_name = type(self).OP.__module__.rsplit(".", 1)[1]
        listed = op_name in OTHER_USE_ORDER_EXCEPTIONS
        if not listed and not self._claimed("is_bitwise"):
            self.skipTest("no backend or kernel besides native claims bitwise")
        for case in self.CASES:
            primals, tangents = self.make_inputs(case)
            if not any(
                isinstance(p, torch.Tensor) and p.requires_grad for p in primals
            ):
                continue
            kw = self.scalars(case)
            run = dict(kw, other_use_first=True)
            want = None
            for backend in self._accelerated_backends():
                for kernel in self._kernels(backend, "is_bitwise", primals, kw):
                    if want is None:
                        want = forward_backward(
                            type(self).NATIVE, primals, tangents, **run
                        )
                    got = self._run(kernel, primals, tangents, backend=backend, **run)
                    if not listed:
                        with self.subTest(backend=backend, kernel=kernel, case=case):
                            self.assert_bitwise(got, want)
                    elif not all(map(_same_bits, got, want)):
                        return  # differs, as listed
        if listed:
            self.fail("bitwise with native: remove it from OTHER_USE_ORDER_EXCEPTIONS")

    def test_native_matches_torchtitan(self):
        in_upstream = importlib.import_module(
            type(self).OP.__module__
        ).IN_UPSTREAM_TORCHTITAN
        self.assertIsInstance(in_upstream, bool)
        if not HAS_TORCHTITAN:
            self.skipTest("torchtitan is not installed")
        reference = self.torchtitan_reference()
        if reference is None:
            # Only an interface whose function is still in a torchtitan PR may
            # skip: one in upstream torchtitan must find it.
            self.assertFalse(
                in_upstream, "IN_UPSTREAM_TORCHTITAN, but torchtitan has no reference"
            )
            self.skipTest("not in upstream torchtitan yet")
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                self.assert_bitwise(
                    forward_backward(type(self).NATIVE, primals, tangents, **kw),
                    forward_backward(reference, primals, tangents, **kw),
                )

    def test_deterministic(self):
        # Each kernel on the first case it can run.
        checked = set()
        for case in self.CASES:
            primals, tangents = self.make_inputs(case)
            kw = self.scalars(case)
            for backend in [b.value for b in type(self).BACKEND]:
                for kernel in self._kernels(backend, "is_deterministic", primals, kw):
                    if (backend, kernel) in checked:
                        continue
                    checked.add((backend, kernel))
                    with self.subTest(backend=backend, kernel=kernel, case=case):
                        run = dict(backend=backend, **kw)
                        self.assert_bitwise(
                            self._run(kernel, primals, tangents, **run),
                            self._run(kernel, primals, tangents, **run),
                        )

    def _first_tokens(self, primals, tangents, k):
        """The first ``k`` tokens' primals and tangents, as a batch of their own."""
        alone_primals = [
            p if i in self.NON_TOKEN_PRIMALS else self.slice_tokens([p], k)[0]
            for i, p in enumerate(primals)
        ]
        return alone_primals, self.slice_tokens(tangents, k)

    def test_batch_invariant(self):
        # Each backend as dispatched: a batch and its first tokens may run
        # different kernels.
        backends = self._backends("is_batch_invariant")
        if not backends:
            self.skipTest("no backend claims batch invariance")
        for case in self.CASES:
            primals, tangents = self.make_inputs(case)
            kw = self.scalars(case)
            for backend in backends:
                batch = forward_backward(
                    self._op, primals, tangents, backend=backend, **kw
                )
                for k in self.batch_splits(primals):
                    with self.subTest(backend=backend, case=case, split=k):
                        alone_primals, alone_tangents = self._first_tokens(
                            primals, tangents, k
                        )
                        alone = forward_backward(
                            self._op,
                            alone_primals,
                            alone_tangents,
                            backend=backend,
                            **kw,
                        )
                        self.assert_bitwise(
                            self._token_results(primals, alone),
                            self.slice_tokens(self._token_results(primals, batch), k),
                        )

    def test_kernel_batch_invariant(self):
        # Each inductor_triton kernel that claims batch invariance, on every
        # case and split it can run, the batch and its first tokens both on it.
        # TODO: across kernels, which batches can grow into which kernels.
        region = type(self).REGION
        if region is None or not any(
            region.numerics(s).is_batch_invariant for s in self._kernel_names()
        ):
            self.skipTest("no inductor_triton kernel claims batch invariance")
        for case in self.CASES:
            primals, tangents = self.make_inputs(case)
            kw = self.scalars(case)
            run = dict(backend="inductor_triton", **kw)
            for kernel in self._kernels(
                "inductor_triton", "is_batch_invariant", primals, kw
            ):
                batch = self._run(kernel, primals, tangents, **run)
                for k in self.batch_splits(primals):
                    alone_primals, alone_tangents = self._first_tokens(
                        primals, tangents, k
                    )
                    if kernel not in self._fitting(alone_primals, kw):
                        continue
                    with self.subTest(kernel=kernel, case=case, split=k):
                        alone = self._run(kernel, alone_primals, alone_tangents, **run)
                        self.assert_bitwise(
                            self._token_results(primals, alone),
                            self.slice_tokens(self._token_results(primals, batch), k),
                        )

    def test_kernel_numerics(self):
        # Each inductor_triton kernel declares the backend's numerics or more,
        # and a test case checks each kernel that declares more.
        region = type(self).REGION
        if region is None:
            self.skipTest("no inductor_triton backend")
        backend = type(self).get_numerics("inductor_triton")
        op_name = type(self).OP.__module__.rsplit(".", 1)[1]
        recipe = importlib.import_module(
            f"torchtitan_kernels.kernels.inductor_triton.{op_name}.recipe"
        )
        self.assertEqual(recipe.NUMERICS, backend)
        own = getattr(recipe, "SPECIALIZATION_NUMERICS", {})
        self.assertLessEqual(set(own), set(region.specializations))
        for spec, numerics in own.items():
            with self.subTest(kernel=spec):
                self.assertTrue(numerics.includes(backend), "claims less than NUMERICS")
                self.assertNotEqual(numerics, backend, "claims just NUMERICS")
        # A claim every kernel declares is the backend's (batch invariance
        # also covers batches growing across kernels).
        for claim in ("is_deterministic", "is_bitwise"):
            with self.subTest(claim=claim):
                kernels = [region.numerics(s) for s in region.specializations]
                self.assertFalse(
                    not getattr(backend, claim)
                    and all(getattr(k, claim) for k in kernels),
                    "every kernel declares it: declare it for the backend",
                )
        # Every kernel, too, runs on some test case.
        # TODO: int64-indexed copies are exempt until it's decided whether
        # they stay.
        unchecked = set(own) | (
            {s for s in region.specializations if not s.endswith("_int64_indexing")}
            - set(type(self).UNRUN_KERNELS)
        )
        for case in self.CASES:
            primals, _ = self.make_inputs(case)
            unchecked -= set(self._fitting(primals, self.scalars(case)))
        self.assertFalse(unchecked, "no test case runs these kernels")

    def test_batch_invariant_across_specializations(self):
        # A larger batch of the same model can dispatch to another
        # specialization (an int64-indexed copy); each token's results must
        # not change. Run each model's 256-token case through every
        # specialization its case reaches as the tokens grow.
        region = type(self).REGION
        if region is None or "inductor_triton" not in self._backends(
            "is_batch_invariant"
        ):
            self.skipTest("inductor_triton doesn't claim batch invariance")
        model_dims = importlib.import_module(type(self).OP.__module__).MODEL_DIMS
        cases = {}
        for model, dims in model_dims.items():
            cases.setdefault(repr(self.model_case(model, dims, 256)), (model, dims))
        for model, dims in cases.values():
            case = self.model_case(model, dims, 256)
            primals, tangents = self.make_inputs(case)
            kw = dict(self.scalars(case), backend="inductor_triton")
            fitting = region.fitting_specializations(primals, **self.scalars(case))
            specs = self._specializations_as_tokens_grow(model, dims)
            if specs is None:  # can't tell which ones grow; check all that fit
                specs = fitting
            # A larger batch can also change the scalars or layout (e.g.
            # fp32_to_bf16_split stacks columns once the tokens outnumber the
            # rows); specializations reached only that way can't run this case.
            specs = [spec for spec in specs if spec in fitting]
            dispatched = region.specialization(primals, **self.scalars(case))
            want = self._token_results(
                primals, forward_backward(self._op, primals, tangents, **kw)
            )
            for spec in specs:
                if spec == dispatched:
                    continue
                forced = mock.patch.object(region, "specialization", return_value=spec)
                with self.subTest(model=model, specialization=spec), forced:
                    got = forward_backward(self._op, primals, tangents, **kw)
                    self.assert_bitwise(self._token_results(primals, got), want)

    def test_inductor_triton_opcheck(self):
        region = type(self).REGION
        if region is None:
            self.skipTest("no inductor_triton backend")
        primals, tangents = self.make_inputs(self.CASES[0])
        spec = region.specialization(primals, **self.scalars(self.CASES[0]))
        # The custom ops take the tensors; the specialization holds the rest.
        primals = [p.detach() for p in primals if isinstance(p, torch.Tensor)]
        forward_outputs = region.forward_op(spec, primals)
        checks = [(region.forward_op, (spec, primals))]
        tangent_outputs = region.specializations[spec].TANGENTS
        if tangent_outputs:  # not a forward-only op
            tangents = [tangents[i] for i in tangent_outputs]
            checks.append(
                (region.backward_op, (spec, primals, forward_outputs, tangents))
            )
        for op, args in checks:
            torch.library.opcheck(
                op, args, test_utils=("test_schema", "test_faketensor")
            )

    def _accelerated_backends(self):
        return [b.value for b in type(self).BACKEND if b.value != "native"]

    def test_compile_options(self):
        options = type(self).COMPILE_OPTIONS
        if not options:
            self.skipTest("no COMPILE_OPTIONS")
        op_name = type(self).OP.__module__.rsplit(".", 1)[1]
        recipe = importlib.import_module(
            f"torchtitan_kernels.kernels.inductor_triton.{op_name}.recipe"
        )
        self.assertLessEqual(options.items(), recipe.INDUCTOR_CONFIG.items())
        # Needed: default torch.compile differs from native in some case.
        native = type(self).NATIVE
        for case in self.CASES:
            primals, tangents = self.make_inputs(case)
            kw = self.scalars(case)
            want = forward_backward(native, primals, tangents, **kw)
            torch._dynamo.reset()
            got = forward_backward(
                torch.compile(native, dynamic=False), primals, tangents, **kw
            )
            same_bits = all(
                torch.equal(
                    g.reshape(-1).contiguous().view(torch.uint8),
                    w.reshape(-1).contiguous().view(torch.uint8),
                )
                for g, w in zip(got, want, strict=True)
            )
            if not same_bits:
                return
        self.fail("default torch.compile is bitwise with native: drop COMPILE_OPTIONS")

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
        # A float input generated without a gradient must not drop one.
        for i, p in enumerate(primals if type(self).REGION else ()):
            if not (isinstance(p, torch.Tensor) and p.is_floating_point()):
                continue
            if not p.requires_grad:
                bad = list(primals)
                bad[i] = p.detach().requires_grad_(True)
                with self.subTest(input=i):
                    with self.assertRaisesRegex(ValueError, "without a gradient"):
                        self._op(*bad, backend="inductor_triton", **kw)

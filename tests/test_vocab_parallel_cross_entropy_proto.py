# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bitwise tests for the vocab-parallel cross-entropy prototype
(``kernels/triton/vocab_parallel_cross_entropy``): every output and saved
tensor of the Triton stages against the eager reference (a copy of
torchtitan's ``_LossParallelCrossEntropy``), on bf16 and fp32 logits, with an
identity all-reduce (a TP group of 1) and simulated TP2, TP4 and TP8 groups
(the vocab split into shards, the partials combined in rank order as the
all-reduces would)."""

import pytest
import torch
import triton
import triton.language as tl

import torchtitan_kernels.kernels.triton.vocab_parallel_cross_entropy as vpce
from torchtitan_kernels.kernels.triton.vocab_parallel_cross_entropy import (
    kernels,
    reference as ref,
)

IG = ref.IGNORE_INDEX
QWEN_VOCAB = 248320  # Qwen3.5 / 3.6 (bf16 logits): 124160 per rank at TP2, 31040 at TP8
MUSE_VOCAB = 202048  # Muse Spark (fp32 logits): 50512 per rank at TP4
BF16, FP32 = torch.bfloat16, torch.float32
KINDS = ["randn", "wide", "heavy", "peaked", "threshold", "ties", "inf", "denorm"]

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def make_case(kind, num_tokens, vocab_size, seed, dtype=BF16):
    """Logits ``[T, V]`` over the global vocab and int64 labels ``[T]``."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    T, V = num_tokens, vocab_size
    labels = torch.randint(0, V, (T,), generator=g, device="cuda")
    labels[torch.rand(T, generator=g, device="cuda") < 0.12] = IG
    # Shard edges for TP2, TP4 and TP8, and the vocab's ends.
    edges = [0, V - 1, V // 2 - 1, V // 2, V // 8, V // 8 - 1, V // 4, 3 * V // 4 - 1]
    for i, label in enumerate(edges):
        if i + 1 < T:
            labels[i + 1] = label
    x = torch.randn(T, V, generator=g, device="cuda")
    rows = torch.arange(T, device="cuda")
    labeled = labels != IG
    if kind == "randn":
        x = x * 2
    elif kind == "wide":  # exp underflows to denormals and zeros
        x = x * 30
    elif kind == "heavy":  # a few large, many very negative: x - max often < -69.3
        x = x * 12 - 30
        big = torch.rand(T, V, generator=g, device="cuda") < 0.01
        x[big] = torch.randn(T, V, generator=g, device="cuda")[big] * 5 + 20
    elif kind == "peaked":  # target probability from ~0 to 1: both target_grad branches
        x[rows[labeled], labels[labeled]] += torch.linspace(0, 32, T, device="cuda")[
            labeled
        ]
    elif kind == "threshold":  # target probability near 1/4
        lse_others = torch.logsumexp(x, dim=-1)
        jitter = (torch.rand(T, generator=g, device="cuda") - 0.5) * 0.02
        target = lse_others - torch.log(torch.tensor(3.0, device="cuda")) + jitter
        x[rows[labeled], labels[labeled]] = target[labeled]
    elif kind == "ties":
        x = torch.round(x * 2) / 2
        x[0::3] = 1.0
        x[1::3, ::7] = 4.0
    elif kind == "inf":
        x = x * 3
        x[torch.rand(T, V, generator=g, device="cuda") < 0.01] = float("-inf")
        if T > 8:
            x[2] = float("-inf")  # all -inf: NaN
            x[3] = float("-inf")
            if labels[3] != IG:
                x[3, labels[3]] = 1.0  # only the target finite: no non-target mass
            x[4, V // 3] = float("inf")  # NaN
            x[5, labels[5].clamp(min=0)] = float("-inf")
            x[6, :] = -3.0e38
            x[6, V - 1] = 3.0e38
    elif kind == "denorm":  # x - max in expf's denormal range
        x = -87.0 - torch.rand(T, V, generator=g, device="cuda") * 18.0
        x[:, 0] = 0.0
    return x.to(dtype).contiguous(), labels


def bits_equal(a, b):
    """Same shape, dtype and bits; NaNs at the same positions with the same
    payloads."""
    if a is None or b is None:
        return a is None and b is None
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.is_floating_point:
        int_dtype = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[a.dtype]
        return torch.equal(
            a.contiguous().view(int_dtype), b.contiguous().view(int_dtype)
        )
    return torch.equal(a, b)


def forward_tp(shards, labels, vocab_starts, reduction, return_lse):
    """The prototype's stages in lockstep over a TP group's shards, the
    all-reduces as ``reference.forward_tp``'s."""
    maxima = [vpce.local_max(x) for x in shards]
    max_T1 = ref.all_reduce_max(maxima)
    outs = [
        vpce.local_target_and_sumexp(x, labels, max_T1, s)
        for x, s in zip(shards, vocab_starts)
    ]
    target_parts = [o[0] for o in outs]
    sumexp_parts = [o[1] for o in outs]
    target_shifted = ref.all_reduce_sum(target_parts)
    non_target_sumexp = ref.all_reduce_sum(sumexp_parts)
    loss, lse, sum_exp, target_grad = vpce.finalize(
        labels, target_shifted, non_target_sumexp, max_T1, reduction, return_lse
    )
    return {
        "loss": loss,
        "lse": lse,
        "max": max_T1,
        "target_shifted": target_shifted,
        "non_target_sumexp": non_target_sumexp,
        "sum_exp": sum_exp,
        "target_grad": target_grad,
        "target_lane": [o[2] for o in outs],
        "local_max": maxima,
        "target_shifted_part": target_parts,
        "non_target_sumexp_part": sumexp_parts,
    }


def backward_tp(shards, labels, fwd, grad_output, grad_lse, reduction):
    return [
        vpce.backward(
            x,
            labels,
            lane,
            fwd["max"],
            fwd["sum_exp"],
            fwd["target_grad"],
            grad_output,
            grad_lse,
            reduction,
        )
        for x, lane in zip(shards, fwd["target_lane"])
    ]


def check_case(x, labels, tp, reductions=("sum", "none"), lses=(False, True)):
    """Every output, saved tensor and per-rank partial, and each rank's
    gradient, for each reduction and return_lse. Returns (checks, failures)."""
    T, V = x.shape
    chunk = -(-V // tp)
    starts = [min(V, chunk * r) for r in range(tp)]
    shards = [x[:, s : min(V, s + chunk)].contiguous() for s in starts]
    g = torch.Generator(device="cuda").manual_seed(1234)
    checks, failures = 0, []

    def check(name, a, b):
        nonlocal checks
        checks += 1
        if not bits_equal(a, b):
            failures.append(name)

    for reduction in reductions:
        for return_lse in lses:
            tag = f"{reduction} lse={return_lse}"
            want = ref.forward_tp(shards, labels, starts, reduction, return_lse)
            got = forward_tp(shards, labels, starts, reduction, return_lse)
            for k in (
                "loss",
                "lse",
                "max",
                "target_shifted",
                "non_target_sumexp",
                "sum_exp",
                "target_grad",
            ):
                check(f"{tag} {k}", got[k], want[k])
            for k in ("target_lane", "target_shifted_part", "non_target_sumexp_part"):
                for r in range(tp):
                    check(f"{tag} {k}[{r}]", got[k][r], want[k][r])
            for r in range(tp):
                check(
                    f"{tag} local_max[{r}]",
                    got["local_max"][r],
                    ref.local_max(shards[r]),
                )
            if reduction == "sum":
                grads = [torch.tensor(0.37, device="cuda")]
            else:
                grad = torch.randn(T, generator=g, device="cuda")
                grad[::5] = 0.0
                grads = [grad, torch.tensor(0.5, device="cuda").expand(T)]  # stride 0
            for i, grad_output in enumerate(grads):
                grad_lse = (
                    torch.randn(T, generator=g, device="cuda") * 0.1
                    if return_lse
                    else None
                )
                want_g = ref.backward_tp(
                    shards, labels, want, grad_output, grad_lse, reduction, return_lse
                )
                got_g = backward_tp(
                    shards, labels, got, grad_output, grad_lse, reduction
                )
                for r in range(tp):
                    check(f"{tag} grad_output#{i} grad[{r}]", got_g[r], want_g[r])
    return checks, failures


# (tp, T, global V, dtype): identity all-reduces at a rank's vocab, and
# simulated TP groups over Qwen's vocab (bf16) and Muse Spark's (fp32).
SMALL = [
    (1, 16, QWEN_VOCAB // 2, BF16),
    (1, 17, QWEN_VOCAB // 2, BF16),
    (1, 333, QWEN_VOCAB // 2, BF16),
    (1, 16, QWEN_VOCAB // 8, BF16),
    (1, 333, QWEN_VOCAB // 8, BF16),
    (2, 16, QWEN_VOCAB, BF16),
    (2, 609, QWEN_VOCAB, BF16),
    (8, 16, QWEN_VOCAB, BF16),
    (1, 16, MUSE_VOCAB // 4, FP32),
    (1, 333, MUSE_VOCAB // 4, FP32),
    (1, 609, MUSE_VOCAB, FP32),  # from 609 rows ATen sums a 202048 row in one CTA
    (2, 16, MUSE_VOCAB, FP32),
    (2, 609, MUSE_VOCAB, FP32),
    (4, 16, MUSE_VOCAB, FP32),
    (4, 609, MUSE_VOCAB, FP32),
]
LARGE = [
    ("randn", 2, 4096, QWEN_VOCAB, BF16),
    ("peaked", 2, 4096, QWEN_VOCAB, BF16),
    ("inf", 2, 4096, QWEN_VOCAB, BF16),
    ("randn", 8, 2048, QWEN_VOCAB, BF16),
    # Qwen3.5 TP2's per-call shape on logits that take the small-e division.
    ("heavy", 1, 8192, QWEN_VOCAB // 2, BF16),
    # Qwen3.6 TP2's per-call shape: ATen sums it in 4096-row 32-bit pieces.
    ("peaked", 1, 16384, QWEN_VOCAB // 2, BF16),
    # Muse Spark TP4's per-call shape.
    ("randn", 4, 3072, MUSE_VOCAB, FP32),
    ("heavy", 4, 3072, MUSE_VOCAB, FP32),
    ("peaked", 4, 3072, MUSE_VOCAB, FP32),
]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("tp,num_tokens,vocab_size,dtype", SMALL)
def test_bitwise(kind, tp, num_tokens, vocab_size, dtype):
    x, labels = make_case(kind, num_tokens, vocab_size, num_tokens * 31 + tp, dtype)
    checks, failures = check_case(x, labels, tp)
    assert checks > 0 and not failures, failures


@pytest.mark.parametrize("kind,tp,num_tokens,vocab_size,dtype", LARGE)
def test_bitwise_large(kind, tp, num_tokens, vocab_size, dtype):
    x, labels = make_case(kind, num_tokens, vocab_size, 7, dtype)
    lses = (False, True) if num_tokens <= 4096 else (False,)
    reductions = ("sum", "none") if num_tokens <= 4096 else ("sum",)
    checks, failures = check_case(x, labels, tp, reductions, lses)
    del x
    torch.cuda.empty_cache()
    assert checks > 0 and not failures, failures


def test_row_sum_layout():
    dev = torch.device("cuda")
    for rows in (16, 609, 2048, 4096, 16384):
        for row_len in (QWEN_VOCAB // 2, QWEN_VOCAB // 8, MUSE_VOCAB // 4):
            assert kernels.row_sum_layout(rows, row_len, dev) == (512, 16)
    assert kernels.row_sum_layout(609, MUSE_VOCAB, dev) == (512, 16)
    assert kernels.row_sum_layout(608, MUSE_VOCAB, dev) is None  # split across CTAs
    assert (
        kernels.row_sum_layout(15, QWEN_VOCAB // 2, dev) is None
    )  # wider rows of threads
    assert (
        kernels.row_sum_layout(4096, QWEN_VOCAB // 2 + 2, dev) is None
    )  # unaligned rows
    assert kernels.row_sum_layout(16, 2048, dev) is None  # one warp per row
    assert kernels.row_sum_layout(64, 262144, dev) is None  # a row split across CTAs


def test_covers():
    x = torch.zeros(64, QWEN_VOCAB // 2, device="cuda", dtype=torch.bfloat16)
    labels = torch.zeros(64, device="cuda", dtype=torch.int64)
    assert vpce.covers(x, labels)
    assert vpce.covers(x.float(), labels)
    assert not vpce.covers(x.half(), labels)
    assert not vpce.covers(x[:, :-2], labels)
    assert not vpce.covers(x[:8], labels[:8])
    assert not vpce.covers(x, labels.int())
    with pytest.raises(ValueError):
        vpce.local_target_and_sumexp(
            x.half(), labels, torch.zeros(64, 1, device="cuda"), 0
        )


@triton.jit
def _division_check(D, BAD, num, NUM_D: tl.constexpr, BLOCK: tl.constexpr):
    """Counts ``div_by_row_sum(e, s) != div.rn(e, s)`` over the fp32 ``e``
    with bits 0 to ``num - 1`` and the sums at ``D``."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < num
    e = tl.where(m, offs.to(tl.int32).to(tl.float32, bitcast=True), 0.0)
    bad = tl.zeros([BLOCK], tl.int32)
    for j in range(NUM_D):
        s = tl.load(D + j)
        got = kernels.div_by_row_sum(e, s)
        want = tl.div_rn(e, s)
        bad += got.to(tl.int32, bitcast=True) != want.to(tl.int32, bitcast=True)
    tl.atomic_add(BAD, tl.sum(tl.where(m, bad, 0)))


def test_division():
    """The backward's division equals div.rn for every fp32 e in [0, 1]
    against 64 row sums in [1, 2**24)."""
    g = torch.Generator(device="cuda").manual_seed(0)
    d = torch.exp2(
        torch.rand(58, generator=g, device="cuda", dtype=torch.float64) * 24
    ).float()
    top = torch.nextafter(torch.tensor(2.0**24), torch.tensor(0.0)).item()
    edges = [1.0, 1.0000001, 1.9999999, 124160.0, 248320.0, top]
    d = torch.cat([d.clamp(1.0, top), torch.tensor(edges, device="cuda")])
    num = (127 << 23) + 1  # bits of 0 to 1.0
    bad = torch.zeros(1, device="cuda", dtype=torch.int32)
    _division_check[(triton.cdiv(num, 4096),)](
        d, bad, num, NUM_D=d.numel(), BLOCK=4096, num_warps=4, **kernels._OPTIONS
    )
    assert bad.item() == 0


def test_reference_matches_torchtitan():
    """``reference.py`` is torchtitan's class, bit for bit (a TP group of 1),
    on bf16 and fp32 logits."""
    loss_mod = pytest.importorskip("torchtitan.components.loss")
    import torch.distributed as dist

    initialized = dist.is_initialized()
    if not initialized:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        cases = [(k, QWEN_VOCAB // 2, BF16) for k in ("randn", "peaked", "inf")]
        cases += [(k, MUSE_VOCAB // 4, FP32) for k in ("randn", "peaked", "inf")]
        for kind, V, dtype in cases:
            x, labels = make_case(kind, 64, V, 3, dtype)
            for reduction in ("sum", "none"):
                for return_lse in (False, True):
                    leaf = x.clone().requires_grad_(True)
                    out = loss_mod._LossParallelCrossEntropy.apply(
                        leaf, labels, dist.group.WORLD, V, reduction, return_lse
                    )
                    loss, lse = out if return_lse else (out, None)
                    want = ref.forward_tp([x], labels, [0], reduction, return_lse)
                    assert bits_equal(loss.detach(), want["loss"])
                    assert bits_equal(
                        None if lse is None else lse.detach(), want["lse"]
                    )
                    grad_output = (
                        torch.tensor(0.37, device="cuda")
                        if reduction == "sum"
                        else torch.randn(64, device="cuda")
                    )
                    grad_lse = torch.randn(64, device="cuda") if return_lse else None
                    if return_lse:
                        torch.autograd.backward([loss, lse], [grad_output, grad_lse])
                    else:
                        torch.autograd.backward([loss], [grad_output])
                    want_g = ref.backward_tp(
                        [x], labels, want, grad_output, grad_lse, reduction, return_lse
                    )
                    assert bits_equal(leaf.grad, want_g[0])
    finally:
        if not initialized:
            dist.destroy_process_group()

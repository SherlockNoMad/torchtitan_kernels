# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Benchmark of the vocab-parallel cross-entropy prototype
(``kernels/triton/vocab_parallel_cross_entropy``) against the eager local math
it replaces (``reference.py``), per rank with an identity all-reduce:

- Qwen3.5/3.6's per-rank vocab, bf16 logits: 124160 (TP2) and 31040 (TP8);
- Muse Spark's, fp32 logits: 3072 tokens of 50512 (TP4);
- the backward at Qwen's TP2 calls (8192 and 16384 tokens) on logits of
  growing spread, with more denormal quotients ``exp(x - max) / sum``.

GPU time is the sum of the kernels' durations per call (torch.profiler); the
eager reference runs before and after the prototype (A/B/A). The roofline is
the bytes the prototype must move (forward: the logits read twice; backward:
read once and the gradient written) over its time, against 7928 GB/s.

Usage, on an idle GPU::

    python benchmarks/proto_vocab_parallel_ce.py [--tokens 4096 16384] [--json out.json]
"""

import argparse
import json

import torch
from torch.profiler import profile, ProfilerActivity

import torchtitan_kernels.kernels.triton.vocab_parallel_cross_entropy as vpce
from torchtitan_kernels.kernels.triton.vocab_parallel_cross_entropy import (
    reference as ref,
)

ROOFLINE = 7928e9  # bytes/s, GB300 DRAM
# (name, tokens, per-rank vocab, logits dtype); None tokens: --tokens
SHAPES = [
    ("Qwen TP2", None, 124160, torch.bfloat16),
    ("Qwen TP8", None, 31040, torch.bfloat16),
    ("Muse Spark TP4", 3072, 50512, torch.float32),
]
# Logit spreads: (scale, shift) of the bulk, and 1% of values N(mean, 5).
SPREADS = {"narrow": None, "tail4": (10, -20, 15), "tail40": (12, -30, 20)}


def make_logits(num_tokens, vocab_size, dtype, spread="narrow"):
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(num_tokens, vocab_size, generator=g, device="cuda")
    if SPREADS[spread] is None:
        x *= 2
    else:
        scale, shift, mean = SPREADS[spread]
        x = x * scale + shift
        big = torch.rand(num_tokens, vocab_size, generator=g, device="cuda") < 0.01
        x[big] = torch.randn(int(big.sum()), generator=g, device="cuda") * 5 + mean
    return x.to(dtype)


def gpu_us(fn, iters, warmup=2):
    """Kernel time per call, us (the sum of the kernels' durations)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    total = sum(
        e.device_time
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
    )
    return total / iters


def bits_equal(a, b):
    if a.dtype.is_floating_point:
        int_dtype = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[a.dtype]
        return torch.equal(
            a.contiguous().view(int_dtype), b.contiguous().view(int_dtype)
        )
    return torch.equal(a, b)


def bench(
    num_tokens,
    vocab_size,
    dtype,
    reduction="sum",
    return_lse=False,
    spread="narrow",
    backward_only=False,
):
    x = make_logits(num_tokens, vocab_size, dtype, spread)
    torch.manual_seed(0)
    labels = torch.randint(0, vocab_size, (num_tokens,), device="cuda")
    labels[::9] = ref.IGNORE_INDEX
    grad_output = torch.tensor(0.37, device="cuda")
    grad_lse = torch.randn(num_tokens, device="cuda") * 0.1 if return_lse else None

    def eager_fwd():
        return ref.forward_tp([x], labels, [0], reduction, return_lse)

    def fused_fwd():
        max_T1 = vpce.local_max(x)
        target_shifted, non_target_sumexp, lane = vpce.local_target_and_sumexp(
            x, labels, max_T1, 0
        )
        out = vpce.finalize(
            labels, target_shifted, non_target_sumexp, max_T1, reduction, return_lse
        )
        return max_T1, lane, out

    want = eager_fwd()
    max_T1, lane, (loss, lse, sum_exp, target_grad) = fused_fwd()

    def eager_bwd():
        return ref.backward_tp(
            [x], labels, want, grad_output, grad_lse, reduction, return_lse
        )[0]

    def fused_bwd():
        return vpce.backward(
            x,
            labels,
            lane,
            max_T1,
            sum_exp,
            target_grad,
            grad_output,
            grad_lse,
            reduction,
        )

    want_grad = eager_bwd()
    bitwise = (
        bits_equal(loss, want["loss"])
        and bits_equal(sum_exp, want["sum_exp"])
        and bits_equal(target_grad, want["target_grad"])
        and bits_equal(fused_bwd(), want_grad)
    )
    del want_grad
    n_e, n_f = 5, 20
    r = {
        "T": num_tokens,
        "V": vocab_size,
        "dtype": str(dtype).replace("torch.", ""),
        "return_lse": return_lse,
        "spread": spread,
        "bitwise": bitwise,
    }
    if backward_only:
        denormal = 0
        for r0 in range(0, num_tokens, 1024):
            rows = slice(r0, r0 + 1024)
            q = torch.exp(x[rows].float() - max_T1[rows]) / sum_exp[rows]
            denormal += ((q > 0) & (q < 2.0**-126)).sum().item()
        r["denormal_quotient_pct"] = 100 * denormal / (num_tokens * vocab_size)
        r["eager_bwd_us"] = gpu_us(eager_bwd, n_e)
        r["fused_bwd_us"] = gpu_us(fused_bwd, n_f)
        r["eager_bwd_us_after"] = gpu_us(eager_bwd, n_e)
        return r
    r["eager_fwd_us"] = gpu_us(eager_fwd, n_e)
    r["eager_bwd_us"] = gpu_us(eager_bwd, n_e)
    r["max_us"] = gpu_us(lambda: vpce.local_max(x), n_f)
    r["target_sumexp_us"] = gpu_us(
        lambda: vpce.local_target_and_sumexp(x, labels, max_T1, 0), n_f
    )
    r["fused_fwd_us"] = gpu_us(fused_fwd, n_f)
    r["fused_bwd_us"] = gpu_us(fused_bwd, n_f)
    r["eager_fwd_us_after"] = gpu_us(eager_fwd, n_e)
    r["eager_bwd_us_after"] = gpu_us(eager_bwd, n_e)
    logits_bytes = num_tokens * vocab_size * x.element_size()
    r["max_pct_roofline"] = 100 * logits_bytes / (r["max_us"] * 1e-6) / ROOFLINE
    r["target_sumexp_pct_roofline"] = (
        100 * logits_bytes / (r["target_sumexp_us"] * 1e-6) / ROOFLINE
    )
    r["bwd_pct_roofline"] = (
        100 * 2 * logits_bytes / (r["fused_bwd_us"] * 1e-6) / ROOFLINE
    )
    kernel_us = r["max_us"] + r["target_sumexp_us"] + r["fused_bwd_us"]
    r["bytes_weighted_pct_roofline"] = (
        100 * 4 * logits_bytes / (kernel_us * 1e-6) / ROOFLINE
    )
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument("--json", help="write the rows to this file")
    args = parser.parse_args()
    print(
        f"{torch.cuda.get_device_name()}, torch {torch.__version__}; DRAM roofline {ROOFLINE / 1e9:.0f} GB/s"
    )
    print(
        "reduction='sum'; us per call, GPU kernel time; eager before / after the prototype\n"
    )
    rows = []
    for name, tokens, vocab_size, dtype in SHAPES:
        for num_tokens in [tokens] if tokens else args.tokens:
            rows.append({"shape": name, **bench(num_tokens, vocab_size, dtype)})
            torch.cuda.empty_cache()
    rows.append(
        {"shape": "Qwen TP2", **bench(4096, 124160, torch.bfloat16, return_lse=True)}
    )
    head = (
        f"{'shape':16} {'T':>5} {'V':>6} {'dtype':>8} {'lse':>5} {'eager fwd':>17} {'fused fwd':>9} "
        f"{'(max + target_sumexp)':>22} {'eager bwd':>17} {'fused bwd':>9} "
        f"{'%roofline max/sumexp/bwd':>25} {'bytes-wtd':>9} bitwise"
    )
    print(head)
    for r in rows:
        print(
            f"{r['shape']:16} {r['T']:5} {r['V']:6} {r['dtype']:>8} {str(r['return_lse']):>5} "
            f"{r['eager_fwd_us']:8.1f}/{r['eager_fwd_us_after']:8.1f} {r['fused_fwd_us']:9.1f} "
            f"{'(%.1f + %.1f)' % (r['max_us'], r['target_sumexp_us']):>22} "
            f"{r['eager_bwd_us']:8.1f}/{r['eager_bwd_us_after']:8.1f} {r['fused_bwd_us']:9.1f} "
            f"{'%.0f/%.0f/%.0f' % (r['max_pct_roofline'], r['target_sumexp_pct_roofline'], r['bwd_pct_roofline']):>25} "
            f"{r['bytes_weighted_pct_roofline']:8.0f}% {r['bitwise']}"
        )
    print("\nbackward vs logit spread (Qwen TP2, bf16)")
    print(
        f"{'T':>5} {'spread':>7} {'denormal q %':>12} {'eager bwd':>17} {'fused bwd':>9} bitwise"
    )
    for num_tokens in (8192, 16384):
        for spread in SPREADS:
            r = bench(
                num_tokens, 124160, torch.bfloat16, spread=spread, backward_only=True
            )
            rows.append({"shape": "Qwen TP2 bwd", **r})
            torch.cuda.empty_cache()
            print(
                f"{num_tokens:5} {spread:>7} {r['denormal_quotient_pct']:12.2f} "
                f"{r['eager_bwd_us']:8.1f}/{r['eager_bwd_us_after']:8.1f} "
                f"{r['fused_bwd_us']:9.1f} {r['bitwise']}"
            )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()

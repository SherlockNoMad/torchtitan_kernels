# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How to read the PR tables that ``collect_history.py`` can't map on its own.

``collect_history`` maps the tables ``benchmarks/bench.py`` output is usually
pasted as (``native fwd / bwd | torch.compile fwd / bwd | ...``, ``native fwd |
compile fwd | ...``, ``tokens | fwd vs native | ...``) by their headers. Every
other perf table gets a spec here, keyed by table id ``pr<N>.t<k>`` (the k-th
markdown table in PR N's description).

A spec is a dict:

- ``kind``: ``"data"`` (GPU or host times; the default), ``"ratio"`` (speedups
  or time multiples over all cases), ``"excerpt"`` (shown verbatim under
  ``ops``: experiments that aren't a backend comparison at a model case), or
  ``"skip"`` (not perf data, or a copy of another table).
- ``op``: the interface the numbers are for, or ``op_col`` plus ``op_from`` (a
  regex whose group 1 is the op) to read it per row.
- ``case``: a fixed case label, or ``case_cols`` (columns joined into the
  label; blank cells repeat the row above), or ``case_from`` (a regex on the
  first case column whose group 1 is the label).
- ``tokens``: a fixed token count, or ``tokens_col``, or ``tokens_from`` (a
  regex on the case label whose group 1 is the count).
- ``cols``: column index -> list of entries, one per ``/``-, ``->``- or
  ``,``-separated part of the cell. A data entry is ``(series, rev, pass)``
  or ``(series, rev, pass, tokens)``; ``series`` None takes the row's series
  from ``row_series_col`` (cell text matched against ``row_series``). A ratio
  entry is ``(baseline, rev, pass)`` or with tokens; ``ratio`` says whether
  cells are speedups (``"speedup"``) or the kernel's time as a multiple of the
  baseline's (``"time_multiple"``).
- ``rev``: None is the kernel as of the PR; a string names an earlier
  revision (``"before #57"``, ``"v2"``) that the PR compares against.
- ``pass``: ``fwd``, ``bwd``, ``fwd+bwd``, or ``host`` (host time per forward
  call).
"""

NATIVE, COMPILE, KERNEL, CUTE = "native", "torch.compile", "inductor_triton", "cute"


def fb(series, rev=None, tokens=None):
    """A ``fwd / bwd`` cell."""
    if tokens is None:
        return [(series, rev, "fwd"), (series, rev, "bwd")]
    return [(series, rev, "fwd", tokens), (series, rev, "bwd", tokens)]


def ff(series, rev=None):
    """A ``fwd / fwd+bwd`` cell."""
    return [(series, rev, "fwd"), (series, rev, "fwd+bwd")]


_BACKEND_ROWS = {
    r"^native": (NATIVE, None),
    r"^torch\.compile": (COMPILE, None),
    r"^inductor_triton": (KERNEL, None),
}

# PRs whose title doesn't name their op the usual way.
PR_OPS = {
    1: "attn_output_gate",
    2: "attn_output_gate_flat",
    3: "mask_padded_routes",
    4: "attn_output_gate",
    5: "gated_residual_mix_activation",
    6: "gated_residual_write_gates",
    16: "attn_output_gate",
    17: "attn_output_gate_flat",
    18: "mask_padded_routes",
    19: "gated_residual_mix_activation",
    20: "gated_residual_write_gates",
    21: "attn_output_gate",
    29: "clamped_swiglu",
    32: "cos_sin_rope",
    34: "qsa_block_kl",
}

SPECS = {
    # -- early backends, removed by #14 and re-added by later PRs ----------
    "pr2.t0": dict(
        op="attn_output_gate_flat",
        case_cols=[0],
        tokens_from=r"^(\d+) x",
        cols={1: ff(NATIVE), 2: ff(KERNEL)},
    ),
    "pr3.t0": dict(
        op="mask_padded_routes",
        case_cols=[0],
        case_prefix="K=8, scores ",
        tokens=16384,  # in the section heading: "GB300, T = 16384, K = 8"
        cols={1: ff(NATIVE), 2: ff(KERNEL)},
        note="host us/call column (48 / 119) left out: it doesn't say which "
        "backend and pass it is.",
    ),
    "pr4.t0": dict(kind="excerpt", ops=["attn_output_gate"]),
    "pr5.t1": dict(
        op="gated_residual_mix_activation",
        case_cols=[0],
        tokens_from=r"^(\d+) x",
        cols={
            1: ff(NATIVE),
            2: ff(KERNEL),
            3: [(NATIVE, None, "host"), (KERNEL, None, "host")],
        },
    ),
    "pr6.t0": dict(
        op="gated_residual_write_gates",
        case="bf16",
        tokens_col=0,
        cols={
            1: ff(NATIVE),
            2: ff(KERNEL),
            3: [(NATIVE, None, "host"), (KERNEL, None, "host")],
        },
    ),
    # -- attn_output_gate --------------------------------------------------
    "pr1.t0": dict(kind="excerpt", ops=["attn_output_gate"]),
    "pr16.t2": dict(
        op="attn_output_gate",
        tokens=16384,
        case_cols=[0],
        cols={1: fb(NATIVE), 2: fb(COMPILE), 3: fb(KERNEL)},
    ),
    "pr22.t0": dict(
        op_col=0,
        op_from=r"`(\w+)`",
        case_from=r"`\w+`,\s*(.*)",
        case_cols=[0],
        tokens=16384,
        cols={1: fb(NATIVE), 2: fb(COMPILE), 3: fb(KERNEL)},
        note="Ranges (H=8, 24, 32, 64) and the rejected/-- cells are left out.",
    ),
    "pr23.t0": dict(kind="excerpt", ops=["attn_output_gate"]),
    "pr25.t0": dict(kind="excerpt", ops=["attn_output_gate"]),
    "pr33.t1": dict(kind="excerpt", ops=["attn_output_gate"]),
    "pr40.t1": dict(
        op="attn_output_gate",
        case_cols=[0],
        tokens_col=1,
        cols={
            2: fb(NATIVE),
            3: fb(COMPILE),
            4: fb(KERNEL, "before #40"),
            5: fb(KERNEL),
        },
    ),
    "pr99.t0": dict(
        op_col=0,
        op_from=r"^(\w+)",
        case_from=r"\(([^)]*)\)\s*$",
        case_cols=[0],
        tokens=4096,
        cols={
            1: [(NATIVE, None, "host")],
            2: [(COMPILE, None, "host")],
            3: [(KERNEL, "before #99", "host")],
            4: [(KERNEL, "before #99", "fwd")],
        },
    ),
    "pr99.t1": dict(
        kind="excerpt", ops=["attn_output_gate", "gated_residual_mix_activation"]
    ),
    "pr99.t2": dict(kind="excerpt", ops=["attn_output_gate"]),
    "pr99.t3": dict(kind="excerpt", ops=["gated_residual_mix_activation"]),
    "pr99.t4": dict(
        op_col=0,
        op_from=r"^(\w+)$",
        case_cols=[1],
        tokens=16384,
        cols={
            2: [(NATIVE, None, "host")],
            3: [(COMPILE, None, "host")],
            4: [(KERNEL, "before #99", "host"), (KERNEL, None, "host")],
            5: [(KERNEL, "before #99", "fwd"), (KERNEL, None, "fwd")],
            6: [(KERNEL, "before #99", "bwd"), (KERNEL, None, "bwd")],
        },
    ),
    "pr100.t0": dict(kind="excerpt", ops=["attn_output_gate", "ple_conv"]),
    "pr100.t1": dict(kind="excerpt", ops=["attn_output_gate"]),
    "pr107.t0": dict(kind="excerpt", ops=["attn_output_gate", "complex_rope"]),
    # -- attn_output_gate_flat ---------------------------------------------
    "pr111.t1": dict(kind="excerpt", ops=["attn_output_gate_flat"]),
    # -- clamped_swiglu ----------------------------------------------------
    "pr29.t1": dict(
        op="clamped_swiglu",
        case="gpt-oss (F=2880)",
        tokens=16384,
        row_series_col=0,
        row_series=_BACKEND_ROWS,
        cols={1: [(None, None, "fwd")], 2: [(None, None, "bwd")]},
    ),
    # -- cos_sin_rope ------------------------------------------------------
    "pr31.t1": dict(kind="excerpt", ops=["cos_sin_rope"]),
    # -- fp32_to_bf16_split ------------------------------------------------
    "pr27.t1": dict(
        op="fp32_to_bf16_split",
        case_cols=[0],
        case_prefix="router O=",
        tokens=16384,
        cols={
            1: [(NATIVE, None, "fwd")],
            2: [(COMPILE, None, "fwd")],
            3: [(KERNEL, "draft (#27)", "fwd")],
        },
    ),
    # -- qsa_block_kl ------------------------------------------------------
    "pr34.t1": dict(
        op="qsa_block_kl",
        case="B=512 (Qwen3.8 Flash Next, Qwen4)",
        tokens=16384,
        row_series_col=0,
        row_series=_BACKEND_ROWS,
        cols={1: [(None, None, "fwd")], 2: [(None, None, "bwd")]},
    ),
    "pr37.t1": dict(
        op="qsa_block_kl",
        case="B=512 (Qwen3.8 Flash Next, Qwen4)",
        tokens_col=0,
        cols={
            1: [(KERNEL, "before #37", "fwd")],
            2: [(KERNEL, "with #37", "fwd")],
            3: [(KERNEL, "before #37", "bwd")],
            4: [(KERNEL, "with #37", "bwd")],
        },
        split=None,
    ),
    "pr39.t0": dict(kind="excerpt", ops=["qsa_block_kl"]),
    "pr39.t2": dict(
        op="qsa_block_kl",
        case="B=512 (Qwen3.8 Flash Next, Qwen4)",
        tokens_col=0,
        cols={
            1: [
                (KERNEL, "#34", "fwd"),
                (KERNEL, "#34 + #37", "fwd"),
                (KERNEL, "#34 + #37 + #39", "fwd"),
            ],
            2: [
                (KERNEL, "#34", "bwd"),
                (KERNEL, "#34 + #37", "bwd"),
                (KERNEL, "#34 + #37 + #39", "bwd"),
            ],
            3: fb(COMPILE),
        },
    ),
    "pr89.t0": dict(
        kind="excerpt",
        ops=["microbatch_load_balance_local_stats", "offset_rmsnorm", "qsa_block_kl"],
    ),
    # -- ple_hash_ids ------------------------------------------------------
    "pr41.t0": dict(kind="excerpt", ops=["ple_hash_ids"]),
    "pr41.t2": dict(
        op="ple_hash_ids",
        case="G=3 N=16 (Qwen3.8 Flash Next, Qwen4)",
        tokens_col=0,
        cols={
            1: [(NATIVE, None, "fwd")],
            2: [(COMPILE, None, "fwd")],
            3: [(KERNEL, "draft (#41)", "fwd")],
        },
    ),
    "pr43.t1": dict(auto=True, case="G=3 N=16 (Qwen3.8 Flash Next, Qwen4)"),
    # -- offset_rmsnorm ----------------------------------------------------
    "pr54.t2": dict(
        kind="ratio",
        op="offset_rmsnorm",
        case_cols=[0, 1],
        case_format="{0}, D={1}",
        tokens_col=2,
        ratio="time_multiple",
        # The header has a "groups" column the rows leave out: each row's
        # cells after tokens are fwd v2, fwd now, bwd v2, bwd now, vs native
        # (#102 reprints "fwd #54" = this table's fwd v2, 1.67 at flat 128).
        cols={
            3: [(COMPILE, "v2", "fwd")],
            4: [(COMPILE, None, "fwd")],
            5: [(COMPILE, "v2", "bwd")],
            6: [(COMPILE, None, "bwd")],
            7: [
                (NATIVE, None, "fwd", None, "speedup"),
                (NATIVE, None, "bwd", None, "speedup"),
            ],
        },
        ragged_ok=True,
        note="Geomean over each layout's model groups. The PR's header has a "
        "groups column its rows leave out; read as fwd v2, fwd now, bwd v2, "
        "bwd now.",
    ),
    "pr54.t3": dict(
        kind="ratio",
        op="offset_rmsnorm",
        case="all 52 model groups",
        tokens_col=0,
        ratio="time_multiple",
        cols={
            1: [(COMPILE, "v1", "fwd")],
            2: [(COMPILE, "v2", "fwd")],
            3: [(COMPILE, None, "fwd")],
            4: [(COMPILE, "v1", "bwd")],
            5: [(COMPILE, "v2", "bwd")],
            6: [(COMPILE, None, "bwd")],
        },
    ),
    "pr101.t2": dict(kind="excerpt", ops=["offset_rmsnorm"]),
    "pr102.t0": dict(
        op="offset_rmsnorm",
        case="Qwen3.5 2B norms (bf16_flat_2048, D=2048)",
        tokens_col=0,
        cols={
            1: [(COMPILE, None, "fwd")],
            2: [(KERNEL, "#54", "fwd")],
            3: [(KERNEL, "#54 + #102", "fwd")],
            4: [(COMPILE, None, "bwd")],
            5: [(KERNEL, "#54", "bwd")],
            6: [(KERNEL, "#54 + #102", "bwd")],
        },
    ),
    "pr102.t1": dict(
        kind="ratio",
        op="offset_rmsnorm",
        case_cols=[0, 1],
        case_format="{0}, D={1}",
        tokens_col=2,
        ratio="time_multiple",
        cols={
            3: [(COMPILE, "#54", "fwd")],
            4: [(COMPILE, "#54 + #102", "fwd")],
            5: [(COMPILE, "#54", "bwd")],
            6: [(COMPILE, "#54 + #102", "bwd")],
        },
    ),
    "pr102.t2": dict(
        kind="ratio",
        op="offset_rmsnorm",
        case="all 52 model groups",
        tokens_col=0,
        ratio="time_multiple",
        cols={
            1: [(COMPILE, "#54", "fwd")],
            2: [(COMPILE, "#54 + #102", "fwd")],
            3: [(COMPILE, "#54", "bwd")],
            4: [(COMPILE, "#54 + #102", "bwd")],
        },
    ),
    "pr108.t0": dict(
        kind="ratio",
        op="offset_rmsnorm",
        case_cols=[0],
        tokens=None,
        ratio="time_multiple",
        cols={
            2: [(COMPILE, "before #108", "bwd", 16384)],
            3: [(COMPILE, None, "bwd", 16384)],
            4: [(COMPILE, "before #108", "bwd", 65536)],
            5: [(COMPILE, None, "bwd", 65536)],
            6: [(COMPILE, "before #108", "bwd", 262144)],
            7: [(COMPILE, None, "bwd", 262144)],
        },
    ),
    # -- sigmoid_gated_rmsnorm ---------------------------------------------
    "pr101.t1": dict(kind="excerpt", ops=["sigmoid_gated_rmsnorm"]),
    "pr102.t3": dict(
        op="sigmoid_gated_rmsnorm",
        case="Kimi K3 [T, 96, 128]",
        tokens_col=0,
        cols={
            1: [(COMPILE, None, "fwd")],
            2: [(KERNEL, "with #102", "fwd")],
            3: [(COMPILE, None, "bwd")],
            4: [(KERNEL, "unfused (before #102)", "bwd")],
            5: [(KERNEL, "with #102", "bwd")],
        },
    ),
    "pr92.t2": dict(auto=True, case="Kimi K3 [T, 96, 128]"),
    # -- gdn_gate ----------------------------------------------------------
    "pr58.t0": dict(
        op="gdn_gate",
        case_cols=[0, 1],
        tokens_col=2,
        cols={
            3: [(NATIVE, None, "bwd")],
            4: [(COMPILE, None, "bwd")],
            5: [(KERNEL, "earlier revision of #58", "bwd")],
            6: [(KERNEL, None, "bwd")],
        },
    ),
    "pr103.t0": dict(kind="excerpt", ops=["gdn_gate"]),
    "pr103.t2": dict(
        op="gdn_gate",
        case_cols=[0, 1],
        case_format="{0}, H={1}",
        cols={
            2: [
                (COMPILE, None, "bwd", 16384),
                (KERNEL, "before #103", "bwd", 16384),
                (KERNEL, None, "bwd", 16384),
            ],
            3: [
                (COMPILE, None, "bwd", 65536),
                (KERNEL, "before #103", "bwd", 65536),
                (KERNEL, None, "bwd", 65536),
            ],
            4: [
                (COMPILE, None, "bwd", 262144),
                (KERNEL, "before #103", "bwd", 262144),
                (KERNEL, None, "bwd", 262144),
            ],
        },
    ),
    # -- input_dtype_sigmoid_gated_rmsnorm ---------------------------------
    "pr77.t1": dict(
        op="input_dtype_sigmoid_gated_rmsnorm",
        case_cols=[0],
        tokens=262144,
        cols={
            1: [(COMPILE, None, "fwd")],
            2: [(COMPILE, "option (not bitwise)", "fwd")],
            3: [(KERNEL, None, "fwd")],
            4: [(COMPILE, None, "bwd")],
            5: [(COMPILE, "option (not bitwise)", "bwd")],
            6: [(KERNEL, None, "bwd")],
        },
        note="Own CUDA-event timing script, not bench.py.",
    ),
    # -- muse_glimmer_logit_postprocess ------------------------------------
    "pr56.t2": dict(kind="excerpt", ops=["muse_glimmer_logit_postprocess"]),
    # -- situ_glu ----------------------------------------------------------
    "pr61.t1": dict(kind="excerpt", ops=["situ_glu"]),
    # -- ple_conv ----------------------------------------------------------
    "pr100.t2": dict(
        op="ple_conv",
        case_cols=[0],
        tokens=262144,
        row_series_col=1,
        row_series={
            r"^native": (NATIVE, None),
            r"^torch\.compile": (COMPILE, None),
            r"#47": (KERNEL, "#47 (Inductor's configs)"),
            r"retuned": (KERNEL, None),
        },
        cols={2: [(None, None, "fwd")], 3: [(None, None, "bwd")]},
    ),
    # -- mla_kv ------------------------------------------------------------
    "pr90.t0": dict(kind="skip", note="Same table as pr91.t1."),
    "pr91.t1": dict(
        op="mla_kv",
        case_cols=[0, 1],
        case_format="{0}, H={1}",
        tokens_col=2,
        cols={
            3: [
                (NATIVE, None, "fwd"),
                (COMPILE, None, "fwd"),
                (KERNEL, "before #90", "fwd"),
                (KERNEL, None, "fwd"),
            ],
            4: [
                (NATIVE, None, "bwd"),
                (COMPILE, None, "bwd"),
                (KERNEL, "before #90", "bwd"),
                (KERNEL, None, "bwd"),
            ],
            6: [(KERNEL, "before #90", "host"), (KERNEL, None, "host")],
        },
    ),
    # -- gdn_split_projections ---------------------------------------------
    "pr110.t1": dict(
        op="gdn_split_projections",
        case_cols=[0],
        tokens_col=1,
        cols={
            2: [
                (NATIVE, None, "fwd"),
                (COMPILE, None, "fwd"),
                (KERNEL, "symbolic G (earlier revision)", "fwd"),
                (KERNEL, None, "fwd"),
            ],
            3: [
                (NATIVE, None, "bwd"),
                (COMPILE, None, "bwd"),
                (KERNEL, "symbolic G (earlier revision)", "bwd"),
                (KERNEL, None, "bwd"),
            ],
            5: [
                (KERNEL, "symbolic G (earlier revision)", "host"),
                (KERNEL, None, "host"),
            ],
        },
    ),
    # -- complex_rope ------------------------------------------------------
    "pr38.t2": dict(auto=True, op="complex_rope", tokens=16384),
    # -- sparse_indexer_teacher --------------------------------------------
    # model_case caps the tokens at one 128-query chunk; the PR shows 4k.
    "pr71.t1": dict(auto=True, tokens=4096),
    # -- single-case tables bench.py printed without a case column ---------
    "pr49.t0": dict(auto=True, case="S=4 (Qwen3.8 Flash Next, Qwen4)"),
    "pr63.t1": dict(auto=True, case="Flux C=64"),
    "pr80.t1": dict(auto=True, case="Muse Spark"),
    "pr65.t1": dict(auto=True, tokens=16384),
    "pr68.t0": dict(auto=True, tokens=16384),
    # -- grouped_offset_rmsnorm, cross_entropy_and_logsumexp, muse_spark_rmsnorm
    "pr104.t0": dict(kind="excerpt", ops=["grouped_offset_rmsnorm"]),
    "pr104.t1": dict(kind="excerpt", ops=["grouped_offset_rmsnorm"]),
    "pr105.t0": dict(kind="excerpt", ops=["cross_entropy_and_logsumexp"]),
    "pr105.t1": dict(kind="excerpt", ops=["muse_spark_rmsnorm"]),
    # -- not perf data -----------------------------------------------------
    "pr8.t0": dict(kind="skip"),
    "pr9.t0": dict(kind="skip"),
    "pr11.t0": dict(kind="skip"),
    "pr12.t0": dict(kind="skip"),
    "pr16.t1": dict(kind="skip"),
    "pr32.t0": dict(kind="skip"),
    "pr38.t1": dict(kind="skip"),
    "pr54.t0": dict(kind="skip"),
    "pr56.t0": dict(kind="skip"),
    "pr56.t1": dict(kind="skip"),
    "pr80.t0": dict(kind="skip"),
    "pr86.t0": dict(kind="skip"),
    "pr87.t0": dict(kind="skip"),
    "pr89.t1": dict(kind="skip"),
    "pr92.t0": dict(kind="skip"),
    "pr98.t1": dict(kind="skip"),
    "pr103.t1": dict(kind="skip"),
    "pr111.t0": dict(kind="skip"),
}

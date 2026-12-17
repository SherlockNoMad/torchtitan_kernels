# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""What the repo says about each op, for the dashboard.

The interface's summary, region and ``MODEL_DIMS``, whether its kernel is on
main, the model family and model of every ``MODEL_DIMS`` key, and which keys
a measured case covers. Standard library only, except ``model_groups``, which
uses ``bench.py`` (torch) when it imports.
"""

import ast
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = REPO_ROOT / "torchtitan_kernels"


# -- ops --------------------------------------------------------------------


def interface_ops() -> dict[str, dict]:
    """Each interface in ``interfaces/README.md``'s table: its torchtitan
    region, models, one-line summary and ``MODEL_DIMS``, and whether its
    ``inductor_triton`` kernel is in this checkout."""
    ops = {}
    readme = (PACKAGE / "interfaces" / "README.md").read_text()
    for m in re.finditer(
        r"^\| \[`(\w+)`\]\(\w+\.py\) \| (.*?) \| (.*?) \| (.*?) \| (.*?) \|$",
        readme,
        re.M,
    ):
        name = m.group(1)
        tree = ast.parse((PACKAGE / "interfaces" / f"{name}.py").read_text())
        doc = (ast.get_docstring(tree) or "").strip().split("\n\n")[0]
        model_dims = None
        for node in tree.body:
            target = getattr(node, "target", None) or (
                node.targets[0] if isinstance(node, ast.Assign) else None
            )
            if isinstance(target, ast.Name) and target.id == "MODEL_DIMS":
                try:
                    model_dims = ast.literal_eval(node.value)
                except ValueError:
                    pass
        ops[name] = dict(
            region=re.sub(r"[`*]", "", m.group(2)),
            models=m.group(3),
            doc=" ".join(doc.split()),
            model_dims=model_dims or {},
            merged=(PACKAGE / "kernels" / "inductor_triton" / name).is_dir(),
        )
    return ops


def perf_section(readme: str) -> str | None:
    """A kernel README's ``## Performance`` section."""
    m = re.search(r"(?ms)^## Performance\n(.*?)(?=^## |\Z)", readme)
    return m.group(1).strip() if m else None


def kernel_readme(op: str) -> str | None:
    """The Performance section of the op's kernel README in this checkout."""
    path = PACKAGE / "kernels" / "inductor_triton" / op / "README.md"
    return perf_section(path.read_text()) if path.exists() else None


# -- models -----------------------------------------------------------------
#
# A MODEL_DIMS key reads "<family> <size>[ (TPn)][ <role>]", e.g. "Qwen3.6 27B
# (TP4) k_norm": one shape a model runs the op at. Families are spelled
# several ways across interfaces and PRs; _canon maps the spellings to one.

_FAMILY_SPELLINGS = [  # canonical family, spellings (most specific first)
    ("Qwen3.8 Flash Next", ["qwen3.8 flash next", "qwen3.8-flash-next"]),
    ("Qwen4", ["qwen4-moe", "qwen4 moe", "qwen4"]),
    ("Qwen3.8", ["qwen3.8"]),
    ("Qwen3.6", ["qwen3.6"]),
    ("Qwen3.5", ["qwen3.5"]),
    ("Qwen3", ["qwen3"]),
    ("DeepSeek V3", ["deepseek-v3", "deepseek v3"]),
    ("DeepSeek V4", ["deepseek-v4", "deepseek v4"]),
    ("Kimi K3.1", ["kimi k3.1"]),
    ("Kimi K3", ["kimi k3"]),
    ("Kimi K2.7", ["kimi k2.7"]),
    ("Llama 3", ["llama 3"]),
    ("Muse Glimmer", ["muse glimmer"]),
    ("Muse Spark", ["muse spark"]),
    ("gpt-oss", ["gpt-oss"]),
    ("Inkling 2", ["inkling 2", "inkling2"]),
    ("Flux", ["flux"]),
]


def _canon(text: str) -> str:
    """Lowercase, one spelling per family, punctuation as spaces: a key and
    a case label compare as substrings of each other's ``_canon``."""
    s = " " + text.lower() + " "
    for family, spellings in _FAMILY_SPELLINGS:
        for sp in spellings:
            s = re.sub(
                rf"(?<![\w.]){re.escape(sp)}(?![\w.])", " " + family.lower() + " ", s
            )
    s = s.replace("-text", " ")
    s = re.sub(r"[()\[\],·:;*`]", " ", s)
    return " " + " ".join(s.split()) + " "


def model_of_key(key: str) -> tuple[str, str] | None:
    """``(family, model)`` of a MODEL_DIMS key: "Qwen3.6 27B (TP4) k_norm"
    is ``("Qwen3.6", "Qwen3.6 27B")``. None for an unknown family (add its
    spellings to ``_FAMILY_SPELLINGS``)."""
    c = _canon(key).strip()
    for family, _ in _FAMILY_SPELLINGS:
        f = family.lower()
        if c == f or c.startswith(f + " "):
            rest = c[len(f) :].split()
            size = rest[0] if rest and not rest[0].startswith("tp") else ""
            # The size as the key writes it ("4B", "deepseek_v4_flash").
            m = re.search(rf"\b({re.escape(size)})\b", key, re.I) if size else None
            return family, f"{family} {m.group(1) if m else size}".strip()
    return None


def model_groups(ops: dict) -> dict[str, list[list[str]]]:
    """Per op, the MODEL_DIMS keys that run the same case: one row of
    ``bench.py``'s output, "first model (+N)". From the op's test
    (``model_case``) when torch imports, else the keys with equal dims."""
    groups = {}
    try:
        import importlib

        sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
        sys.path.insert(0, str(REPO_ROOT / "tests"))
        import bench

        for op in ops:
            try:
                module = importlib.import_module(f"torchtitan_kernels.interfaces.{op}")
                test = bench._test_case(op)
                groups[op] = [m for _, m in bench._model_cases(test, module, 16384)]
            except Exception:  # no contract test to ask
                pass
    except ImportError:
        pass
    for op, info in ops.items():
        if op not in groups:
            by_dims: dict[str, list[str]] = {}
            for key, dims in info["model_dims"].items():
                by_dims.setdefault(json.dumps(dims, sort_keys=True), []).append(key)
            groups[op] = list(by_dims.values())
    return groups


def case_coverage(
    label: str,
    info: dict,
    groups: list[list[str]],
    models: list[str] | None = None,
) -> dict:
    """The MODEL_DIMS keys a measured case covers, and how sure that is.

    ``models``, when the source lists them (``bench.py --json`` does), is
    exact. Otherwise the case's label is read: ``"shape"`` (it names a key or
    a key's role; the keys bench groups with it are added), ``"model"`` (it
    names a model: every shape of it), ``"family"``, ``"dims"`` (it names no
    model; the keys with its ``X=n`` dims), or ``"none"``.
    """
    keys = list(info["model_dims"])
    if models is not None:
        return dict(keys=sorted(set(models) & set(keys)), level="exact")
    c = _canon(label)
    named = [k for k in keys if _canon(k) in c]
    named = [
        k for k in named if not any(k != o and _canon(k) in _canon(o) for o in named)
    ]
    if named:
        out = set(named)
        for g in groups:
            if out & set(g):
                out |= set(g)
        return dict(keys=sorted(out), level="shape")
    key_models = {k: model_of_key(k) for k in keys}
    hit = {fm[1] for fm in key_models.values() if fm and _canon(fm[1]) in c}
    if hit:
        return dict(
            keys=sorted(k for k, fm in key_models.items() if fm and fm[1] in hit),
            level="model",
        )
    fams = {f for f, _ in _FAMILY_SPELLINGS if f" {f.lower()} " in c}
    if fams:
        return dict(
            keys=sorted(k for k, fm in key_models.items() if fm and fm[0] in fams),
            level="family",
        )

    # No family named: a key's role ("pre_expert_norm") or a model's size
    # ("deepseek_v4_flash") that this op's keys have.
    def role(k):
        fm = key_models[k]
        return _canon(k)[len(_canon(fm[1])) - 1 :] if fm else ""

    by_role = [k for k in keys if role(k).strip() and role(k) in c]
    by_role = [
        k for k in by_role if not any(k != o and role(k) in role(o) for o in by_role)
    ]
    sizes: dict[str, set[str]] = {}
    for k, fm in key_models.items():
        if fm:
            sizes.setdefault(_canon(fm[1][len(fm[0]) :]), set()).add(k)
    by_size = set()
    for size, ks in sizes.items():
        if len(size.strip()) >= 5 and size in c:
            by_size |= ks
    if by_role or by_size:
        hit = set(by_role) & by_size if by_role and by_size else set(by_role) | by_size
        return dict(keys=sorted(hit), level="shape" if by_role else "model")
    # Dims only ("router O=64", "F=2048").
    pairs = {d: int(v) for d, v in re.findall(r"\b([A-Z])=(\d+)\b", label)}
    if pairs:
        hit = [
            k
            for k, dims in info["model_dims"].items()
            if all(dims.get(d) == v for d, v in pairs.items())
        ]
        if hit:
            return dict(keys=sorted(hit), level="dims")
    return dict(keys=[], level="none")

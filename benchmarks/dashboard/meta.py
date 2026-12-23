# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""What the repo says about each op, for the dashboard: its interface's
summary, torchtitan region and ``MODEL_DIMS``, whether its torchtitan function
is in upstream torchtitan, whether its kernel is in this checkout, and the model
family and model of every ``MODEL_DIMS`` key.
"""

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = REPO_ROOT / "torchtitan_kernels"


# -- ops --------------------------------------------------------------------


# The properties every backend declares (interfaces/numerics.py), as the
# dashboard names them.
NUMERICS = {
    "is_deterministic": "deterministic",
    "is_bitwise": "bitwise",
    "is_batch_invariant": "batch-invariant",
}


def _numerics(tree: ast.Module) -> dict[str, dict[str, bool]]:
    """An interface's ``_NUMERICS``: backend name -> property -> declared."""
    names, numerics = {}, {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Backend":
            for item in node.body:
                if isinstance(item, ast.Assign) and isinstance(item.value, ast.Constant):
                    names[item.targets[0].id] = item.value.value
    for node in tree.body:
        target = getattr(node, "target", None) or (
            node.targets[0] if isinstance(node, ast.Assign) else None
        )
        if not (isinstance(target, ast.Name) and target.id == "_NUMERICS"):
            continue
        for key, value in zip(node.value.keys, node.value.values):
            # Backend.<MEMBER>.value: Numerics(is_...=True, ...)
            backend = names.get(getattr(getattr(key, "value", None), "attr", None))
            if backend is None or not isinstance(value, ast.Call):
                continue
            numerics[backend] = {
                kw.arg: kw.value.value
                for kw in value.keywords
                if kw.arg in NUMERICS and isinstance(kw.value, ast.Constant)
            }
    return numerics


def _module_bool(tree: ast.Module, name: str) -> bool | None:
    """A module-level ``name = True`` / ``name: bool = False``; None if the
    module doesn't set it to a bool literal."""
    for node in tree.body:
        target = getattr(node, "target", None) or (
            node.targets[0] if isinstance(node, ast.Assign) else None
        )
        if isinstance(target, ast.Name) and target.id == name:
            value = getattr(node, "value", None)
            if isinstance(value, ast.Constant) and isinstance(value.value, bool):
                return value.value
    return None


# Calls that multiply matrices. An op whose reference makes one does real
# compute, so the memory roofline can sit far above what bounds it.
_GEMM_CALLS = {
    "einsum",
    "matmul",
    "mm",
    "bmm",
    "baddbmm",
    "addmm",
    "addbmm",
    "linear",
    "tensordot",
    "conv1d",
    "conv2d",
    "conv3d",
    "scaled_dot_product_attention",
}


def _calls_gemm(tree: ast.Module) -> bool:
    """Whether the interface module multiplies matrices (``torch.einsum``,
    ``matmul``, ``@``, ...)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            return True
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name in _GEMM_CALLS:
                return True
    return False


def interface_ops() -> dict[str, dict]:
    """Each interface in ``interfaces/README.md``'s table: its torchtitan
    region, models, one-line summary, ``MODEL_DIMS`` and each backend's
    declared numerics, whether its torchtitan function is in upstream
    torchtitan (``IN_UPSTREAM_TORCHTITAN``; None for an interface that doesn't
    say), whether its reference multiplies matrices (``gemm``), and whether
    its kernels are in this checkout."""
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
        # The op's generated or hand-written kernel packages.
        kernel_dirs = [
            backend
            for backend in ("inductor_triton", "triton")
            if (PACKAGE / "kernels" / backend / name).is_dir()
        ]
        ops[name] = dict(
            region=re.sub(r"[`*]", "", m.group(2)),
            models=m.group(3),
            doc=" ".join(doc.split()),
            model_dims=model_dims or {},
            numerics=_numerics(tree),
            in_upstream=_module_bool(tree, "IN_UPSTREAM_TORCHTITAN"),
            gemm=_calls_gemm(tree),
            merged=bool(kernel_dirs),
            kernel_dirs=kernel_dirs,
        )
    return ops


# -- models -----------------------------------------------------------------
#
# A MODEL_DIMS key reads "<family> <size>[ (TPn)][ <role>]", e.g. "Qwen3.6 27B
# (TP4) k_norm": one shape a model runs the op at. Interfaces spell some
# families several ways ("DeepSeek-V3"/"DeepSeek V3", "Qwen4-MoE"/"Qwen4");
# _canon maps the spellings to one.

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
    """Lowercase, one spelling per family, punctuation as spaces."""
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

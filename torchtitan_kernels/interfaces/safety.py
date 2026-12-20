# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How a backend's kernels execute: what ptxv checked about them.

Each kernel backend of an op declares a ``Safety``, and the op's ptxv record
(``verification/records/<op>.json``) backs it. ``ptxv check`` explores every
schedule the hardware may pick for a captured launch; ``tests/test_safety.py``
keeps each declaration equal to its record, and fails when the backend's
kernel sources changed since the record was made (rerun
``verification/ptxv_verify.py OP --record``). See
``devlog/ptxv_verification.md``.
"""

from dataclasses import dataclass, fields


@dataclass(frozen=True, kw_only=True)
class Safety:
    """What ptxv showed about every launch of a backend's own kernels, at the
    shapes its record lists (each MODEL_DIMS model's first case: 1, 129 and 2049
    tokens, plus the first token count at which each other kernel variant runs).

    Every claim holds on every schedule the hardware may pick (ptxv's verdict
    is certified or complete), on GB300 (ptxv's GB300 hardware profile), for
    the captured inputs. A launch ptxv can't check, or whose simulation doesn't
    reproduce the GPU's output, makes every claim false, unless a check of the
    backend's launches together covers it. A PyTorch or cuBLAS kernel the
    backend calls is checked too: a finding in it counts.

    The native backend is PyTorch's own code and declares none.
    """

    memory_safe: bool
    """No access outside an allocation: global or shared memory, read or write."""

    race_free: bool
    """No data race between threads or blocks."""

    terminates: bool
    """Every launch finishes: no deadlock, no hang, on every schedule."""

    initialized: bool
    """No output depends on memory nothing wrote (ptxv's S-INIT)."""

    schedule_deterministic: bool
    """Every schedule writes the same outputs: no order-dependent atomics or
    races decide a value."""

    def includes(self, other: "Safety") -> bool:
        """Whether this makes every claim ``other`` makes."""
        return all(
            getattr(self, f.name) or not getattr(other, f.name) for f in fields(self)
        )


ALL = Safety(
    memory_safe=True,
    race_free=True,
    terminates=True,
    initialized=True,
    schedule_deterministic=True,
)
"""Every claim: what a backend declares when ptxv found nothing."""

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""PLE n-gram hash ids: each token's document-local n-grams hashed into table rows.

For token t and n-gram length n = 2 .. G, ``mixed = XOR over s < n of
id[t - s] * multipliers_G[s]``, where an id before the token's history start
(its document's start, or the token after the last EOS before t) is replaced
by ``eos_token_id``. Each of the M hash heads of length n maps it to
``mixed % head_vocab_sizes_N[h] + head_offsets_N[h]``. A token's ids depend
only on its own document's tokens. Integer arithmetic, int64; no gradient.

Copies torchtitan's ``ple_hash_ids`` local_compile region
(``torchtitan.models.qwen3_8_flash_next.embedding.NGramEmbedding.hash_ids``
and ``mix_hashes``, with ``document_starts``): the per-layer embedding's
lexical table lookup ids. The module's buffers ``layer_multipliers``,
``ngram_heads_vocab_sizes`` and ``ngram_heads_offsets`` are
``multipliers_G``, ``head_vocab_sizes_N`` and ``head_offsets_N``. Both
flavors that run it use ``eos_token_id = 248044`` (vocab 248320).

Dims: T tokens (dynamic), G n-gram size (the token itself included), N hash
heads. Derived: M = N / (G - 1) hash heads per n-gram length. ``MODEL_DIMS``
lists the fixed dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/ple_hash_ids``). Needs T >= 2.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.ple_hash_ids import (
    REGION as _INDUCTOR_TRITON_REGION,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.8-Flash-Next 125B-A6B-text": {"G": 3, "N": 16},
    "Qwen4 35B-A3B": {"G": 3, "N": 16},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

# Integer arithmetic, each token's ids computed alone; the document-start
# scans are max scans, exact in any order.
_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/ple_hash_ids.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First:
    # triton_spl_fused_bitwise_and_bitwise_or_bitwise_xor_clamp_min_cummax_eq_ge_gt_index_mul_scalar_tensor_select_sub_where_0
    # (forward at Qwen3.8-Flash-Next 125B-A6B-text @ 2049 tokens): not every schedule
    # explored
    Backend.INDUCTOR_TRITON.value: Safety(
        memory_safe=False,
        race_free=False,
        terminates=False,
        initialized=False,
        schedule_deterministic=False,
    ),
}


def get_safety(backend: str) -> Safety | None:
    """What ``backend``'s kernels guarantee about how they execute, as ptxv
    checked them; None for native, which is PyTorch's own code."""
    return _SAFETY.get(backend)


def native_ple_hash_ids(
    input_ids_T: torch.Tensor,
    document_positions_T: torch.Tensor,
    multipliers_G: torch.Tensor,
    head_vocab_sizes_N: torch.Tensor,
    head_offsets_N: torch.Tensor,
    *,
    eos_token_id: int,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    ngram_size = multipliers_G.shape[0]
    heads_per_ngram = head_vocab_sizes_N.shape[0] // (ngram_size - 1)
    input_ids_T = input_ids_T.long()
    indices_T = torch.arange(input_ids_T.numel(), device=input_ids_T.device)
    position_indices_T = torch.arange(
        document_positions_T.numel(), device=document_positions_T.device
    )
    starts_T = (
        torch.where(document_positions_T == 0, position_indices_T, 0).cummax(0).values
    )
    eos_T = torch.where(input_ids_T == eos_token_id, indices_T + 1, 0).cummax(0).values
    previous_eos_T = torch.nn.functional.pad(eos_T[:-1], (1, 0))
    starts_T = torch.maximum(starts_T, previous_eos_T)
    shifted_T: list[torch.Tensor] = []
    for shift in range(ngram_size):
        source_T = indices_T - shift
        shifted_T.append(
            torch.where(
                source_T >= starts_T,
                input_ids_T[source_T.clamp_min(0)],
                eos_token_id,
            )
        )
    hashes_TM = []
    mixed_T = shifted_T[0] * multipliers_G[0]
    for position in range(1, ngram_size):
        mixed_T = torch.bitwise_xor(
            mixed_T, shifted_T[position] * multipliers_G[position]
        )
        begin = (position - 1) * heads_per_ngram
        end = begin + heads_per_ngram
        hashes_TM.append(
            mixed_T.unsqueeze(-1).remainder(head_vocab_sizes_N[begin:end])
            + head_offsets_N[begin:end]
        )
    return torch.cat(hashes_TM, -1)


def ple_hash_ids(
    input_ids_T: torch.Tensor,
    document_positions_T: torch.Tensor,
    multipliers_G: torch.Tensor,
    head_vocab_sizes_N: torch.Tensor,
    head_offsets_N: torch.Tensor,
    *,
    eos_token_id: int,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Hash each token's document-local n-grams into PLE table rows.

    Args:
        input_ids_T: The packed token ids, ``[T]``.
        document_positions_T: Each token's position in its document, ``[T]``;
            0 starts a document.
        multipliers_G: The odd hash multiplier of each n-gram position,
            ``[G]``, int64.
        head_vocab_sizes_N: Each hash head's table rows, ``[N]``, int64,
            grouped by n-gram length.
        head_offsets_N: Each hash head's first table row, ``[N]``, int64.
        eos_token_id: The EOS id; history never reaches back past an EOS.
        backend: ``"native"`` or ``"inductor_triton"``.

    Returns:
        The table row of every token and hash head, ``[T, N]``, int64, with
        the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support
            (``inductor_triton``: fewer than 2 tokens).
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    args = (
        input_ids_T,
        document_positions_T,
        multipliers_G,
        head_vocab_sizes_N,
        head_offsets_N,
    )
    if backend == Backend.NATIVE.value:
        return native_ple_hash_ids(*args, eos_token_id=eos_token_id)
    _NUMERICS[backend].check()
    (hashes_TN,) = _INDUCTOR_TRITON_REGION(*args, eos_token_id=eos_token_id)
    return hashes_TN

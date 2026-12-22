# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Complex RoPE: rotate adjacent ``(x[2i], x[2i + 1])`` pairs by complex multiply.

Copies torchtitan's ``rope`` local_compile region for ``ComplexRoPE``
(``torchtitan.models.common.rope.ComplexRoPE.forward``), in eager: gather each
token's row of the complex cache (``cache_PF[positions_T]``, or its first
``T`` rows without positions), view each query/key pair as a complex number in
fp32, multiply it by the row (its conjugate with ``inverse``), and cast back::

    out_TNR = view_as_real(view_as_complex(query_TNR.float()) * cache_T1F).type_as(query_TNR)

``key_TKR`` may be ``None``: only the query is rotated and returned. The cache
takes no gradient (it is a buffer). torchtitan's async bounds check on
``positions_T`` is left out; it does not change any output.

Dims: T tokens (dynamic; compressed entries for DeepSeek-V4's compressor),
N query heads, K key heads (absent where the caller rotates only the query),
R rotary width, F = R / 2 frequency pairs, P cache positions (the run's max
context length). ``MODEL_DIMS`` lists the fixed dims of each model that runs
the op, by call site where one model calls it with different dims.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/complex_rope``). Needs
      ``positions_T``, which torchtitan's models pass.
    - TRITON: a hand-written Triton kernel (``kernels/triton/complex_rope``)
      with eager's FMAs, one launch forward and one backward for the query
      and key, loading and storing whole bf16 pairs. Bitwise with native.
      About 2x INDUCTOR_TRITON's speed from 16k tokens, and no slower at
      any model's dims (both at the launch floor for DeepSeek-V4's
      compressor backward at 4k and 16k tokens). Needs ``positions_T`` too;
      takes any T, N and K (1 included), any even R and any strides; other
      inputs raise ``ValueError``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.complex_rope import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.complex_rope import (
    complex_rope as _triton_complex_rope,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, call site, and observed tensor parallelism.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Llama 3 1B": {"N": 32, "K": 8, "R": 64},
    "Llama 3 3B": {"N": 24, "K": 8, "R": 128},
    "Llama 3 8B": {"N": 32, "K": 8, "R": 128},
    "Llama 3 70B": {"N": 64, "K": 8, "R": 128},
    "Llama 3 70B (TP8)": {"N": 8, "K": 1, "R": 128},
    "Llama 3 405B": {"N": 128, "K": 8, "R": 128},
    # Inside mla_qk: the query's rope columns and the shared key.
    "DeepSeek-V3 16B": {"N": 16, "K": 1, "R": 64},
    "DeepSeek-V3 236B": {"N": 128, "K": 1, "R": 64},
    "DeepSeek-V3 671B": {"N": 128, "K": 1, "R": 64},
    "Kimi K2.7 moonlight-16B-A3B": {"N": 16, "K": 1, "R": 64},
    "Kimi K2.7 Kimi-VL-A3B": {"N": 16, "K": 1, "R": 64},
    "Kimi K2.7 Kimi-K2.5": {"N": 64, "K": 1, "R": 64},
    # DeepSeek-V4 rotates the query and shared key, the attention output
    # (inverse), the indexer query, and each compressor's compressed keys.
    "DeepSeek-V4 deepseek_v4_flash attention": {"N": 64, "K": 1, "R": 64},
    "DeepSeek-V4 deepseek_v4_flash attention output": {"N": 64, "R": 64},
    "DeepSeek-V4 deepseek_v4_flash indexer": {"N": 64, "R": 64},
    "DeepSeek-V4 deepseek_v4_flash compressor": {"N": 1, "R": 64},
    "DeepSeek-V4 deepseek_v4_pro attention": {"N": 128, "K": 1, "R": 64},
    "DeepSeek-V4 deepseek_v4_pro attention output": {"N": 128, "R": 64},
    "DeepSeek-V4 deepseek_v4_pro indexer": {"N": 64, "R": 64},
    "DeepSeek-V4 deepseek_v4_pro compressor": {"N": 1, "R": 64},
    "Muse Glimmer 30B": {"N": 32, "K": 2, "R": 128},
    # Inside muse_spark_attention_qk, on the sliding-window layers.
    "Muse Spark 816B-A42B": {"N": 128, "K": 16, "R": 64},
    "Muse Spark 816B-A42B (TP4)": {"N": 32, "K": 4, "R": 64},
    "Muse Spark 816B-A42B (TP8)": {"N": 16, "K": 2, "R": 64},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_complex_rope(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's eager region."""
    num_tokens = query_TNR.shape[0]
    if positions_T is None:
        cache_TF = cache_PF[:num_tokens]
    else:
        cache_TF = cache_PF[positions_T]
    cache_T1F = cache_TF.view(num_tokens, 1, cache_PF.shape[-1])
    if inverse:
        cache_T1F = cache_T1F.conj()

    query_TNF = torch.view_as_complex(
        query_TNR.float().reshape(*query_TNR.shape[:-1], -1, 2)
    )
    query_out_TNR = (
        torch.view_as_real(query_TNF * cache_T1F).flatten(-2).type_as(query_TNR)
    )
    if key_TKR is None:
        return query_out_TNR

    key_TKF = torch.view_as_complex(key_TKR.float().reshape(*key_TKR.shape[:-1], -1, 2))
    key_out_TKR = torch.view_as_real(key_TKF * cache_T1F).flatten(-2).type_as(key_TKR)
    return query_out_TNR, key_out_TKR


def complex_rope(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor,
    *,
    inverse: bool = False,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Rotate the query (and key) by each token's row of a complex RoPE cache.

    Args:
        query_TNR: The query, ``[T, N, R]``.
        key_TKR: The key, ``[T, K, R]``, or ``None`` to rotate only the query.
        positions_T: Each token's position, ``[T]`` int64, or ``None`` for
            ``0..T-1``.
        cache_PF: The complex64 RoPE cache, ``[P, R / 2]``: ``cis`` of each
            position's angles.
        inverse: Rotate by the opposite angles (the conjugate cache).
        backend: ``"native"``, ``"inductor_triton"`` or ``"triton"``.

    Returns:
        The rotated query ``[T, N, R]`` if ``key_TKR`` is ``None``, else the
        rotated query and key, each in its input's dtype, forward and backward
        (the cache and positions take no gradient), with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_complex_rope(
            query_TNR, key_TKR, positions_T, cache_PF, inverse=inverse
        )
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        outputs = _triton_complex_rope(
            query_TNR, key_TKR, positions_T, cache_PF, inverse=inverse
        )
        return outputs[0] if key_TKR is None else outputs
    outputs = _INDUCTOR_TRITON_REGION(
        query_TNR, key_TKR, positions_T, cache_PF, inverse=inverse
    )
    return outputs[0] if key_TKR is None else outputs

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``mask_padded_routes``, bitwise with its native
reference.

Dims: T tokens, K routes per token (top-k). Route ``(t, k)`` is element
``t * K + k`` of the contiguous ``[T, K]`` tensors.

- Forward: one pass writes both outputs. A padding token's routes get
  expert id -1 and score +0; every other route's id and score are copied
  bit for bit. Native's two ``masked_fill`` calls do the same.
- Backward: the scores' gradient is the tangent with padding tokens' routes
  set to +0, as native's ``masked_fill`` backward does.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl
from triton import knobs
from triton.runtime import driver

# Launch shape: routes per program and warps (the best of a sweep over the
# models' top-k at 16 to 256k tokens). The forward's 512-route blocks give
# 4x the programs of 2048 (320 at 16k tokens and K = 10, where 2048 left 80
# of 152 SMs busy); up to _FORWARD_SMALL_ROUTES routes (128 tokens at K =
# 16, 256 at K = 8) it takes 128-route blocks, one route a lane: 0.07 to
# 0.23 us less than 512 at 16 and 64 tokens, of 1.6 to 1.9. The backward
# keeps 2048 past _BACKWARD_SMALL_ROUTES routes, where 512 is up to 6%
# slower. The bits don't depend on it.
_FORWARD_BLOCK = 512
_FORWARD_SMALL_BLOCK = 128
_FORWARD_SMALL_ROUTES = 2048
_BACKWARD_BLOCK = 2048
_BACKWARD_SMALL_BLOCK = 512
_BACKWARD_SMALL_ROUTES = 2**17
_NUM_WARPS = 4
_OPTIONS = dict(num_warps=_NUM_WARPS, enable_fp_fusion=False, enable_reflect_ftz=False)


@triton.jit
def _forward_block(
    ids_ptr,
    scores_ptr,
    padding_ptr,
    ids_out_ptr,
    scores_out_ptr,
    routes,
    in_range,
    K: tl.constexpr,
):
    is_padding = tl.load(padding_ptr + routes // K, mask=in_range) != 0
    ids = tl.load(ids_ptr + routes, mask=in_range)
    scores = tl.load(scores_ptr + routes, mask=in_range)
    tl.store(ids_out_ptr + routes, tl.where(is_padding, -1, ids), mask=in_range)
    tl.store(
        scores_out_ptr + routes,
        tl.where(is_padding, tl.zeros_like(scores), scores),
        mask=in_range,
    )


@triton.jit
def _backward_block(
    grad_ptr, padding_ptr, grad_out_ptr, routes, in_range, K: tl.constexpr
):
    is_padding = tl.load(padding_ptr + routes // K, mask=in_range) != 0
    grad = tl.load(grad_ptr + routes, mask=in_range)
    tl.store(
        grad_out_ptr + routes,
        tl.where(is_padding, tl.zeros_like(grad), grad),
        mask=in_range,
    )


# The route count isn't specialized (on its divisibility by 16, as Triton
# does by default), so a compiled kernel runs every count of its index width:
# full blocks are unmasked, and only the last block masks its routes. Nor is
# the mask's alignment: it's read one byte per token.
@triton.jit(
    do_not_specialize=["num_routes"], do_not_specialize_on_alignment=["padding_ptr"]
)
def _forward_kernel(
    ids_ptr,
    scores_ptr,
    padding_ptr,
    ids_out_ptr,
    scores_out_ptr,
    num_routes,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    routes = block * BLOCK + tl.arange(0, BLOCK)
    pointers = (ids_ptr, scores_ptr, padding_ptr, ids_out_ptr, scores_out_ptr)
    if (block + 1) * BLOCK <= num_routes:
        _forward_block(*pointers, routes, None, K)
    else:
        _forward_block(*pointers, routes, routes < num_routes, K)


@triton.jit(
    do_not_specialize=["num_routes"], do_not_specialize_on_alignment=["padding_ptr"]
)
def _backward_kernel(
    grad_ptr,
    padding_ptr,
    grad_out_ptr,
    num_routes,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    routes = block * BLOCK + tl.arange(0, BLOCK)
    if (block + 1) * BLOCK <= num_routes:
        _backward_block(grad_ptr, padding_ptr, grad_out_ptr, routes, None, K)
    else:
        _backward_block(
            grad_ptr, padding_ptr, grad_out_ptr, routes, routes < num_routes, K
        )


# Kernels compiled for 16-byte aligned tensors, by kernel, device, top-k,
# block, score dtype and index width: everything else Triton specializes them
# on is fixed (the other dtypes, the alignment of the fresh outputs).
_COMPILED: dict[tuple, triton.compiler.CompiledKernel] = {}


def _launch(
    kernel: triton.runtime.JITFunction,
    tensors: tuple[torch.Tensor, ...],
    num_routes: int,
    top_k: int,
    block: int,
    aligned: bool,
) -> None:
    """Launch ``kernel`` on ``tensors`` (the pointers, inputs first; the last
    one's dtype is the scores') on the current stream.

    A ``JITFunction`` launch specializes its arguments on every call: about
    10 us more host time than launching the compiled kernel, as long as the
    kernel takes on the GPU at 16k tokens. Aligned tensors launch the kernel
    compiled for them directly, as ``JITFunction.run`` does after its lookup.
    """
    num_blocks = (num_routes + block - 1) // block
    args = (*tensors, num_routes, top_k, block)
    device = torch.cuda.current_device()
    key = (kernel, device, top_k, block, tensors[-1].dtype, num_routes > 2**31 - 1)
    compiled = _COMPILED.get(key) if aligned else None
    # With a launch hook (a profiler's), JITFunction.run's path, which builds
    # the launch metadata the hook reads.
    hooked = (
        knobs.runtime.launch_enter_hook.calls or knobs.runtime.launch_exit_hook.calls
    )
    if compiled is None or hooked:
        launched = kernel[(num_blocks,)](*args, **_OPTIONS)
        if aligned:
            _COMPILED[key] = launched
        return
    # TODO: CompiledKernel's launcher signature and HookChain.calls are
    # Triton-internal; a public low-overhead launch API in Triton would
    # replace them.
    compiled.run(
        num_blocks,
        1,
        1,
        driver.active.get_current_stream(device),
        compiled.function,
        compiled.packed_metadata,
        None,  # no launch metadata or hooks
        None,
        None,
        *args,
    )


def covers(
    topk_expert_ids_TK: torch.Tensor,
    topk_scores_TK: torch.Tensor,
    padding_mask_T: torch.Tensor,
) -> bool:
    """Contiguous CUDA tensors on one device: int64 ids ``[T, K]``, bf16 or
    fp32 scores of the same shape, and a bool mask ``[T]``."""
    return (
        topk_expert_ids_TK.dtype == torch.int64
        and topk_scores_TK.dtype in (torch.float32, torch.bfloat16)
        and padding_mask_T.dtype == torch.bool
        and topk_expert_ids_TK.dim() == 2
        and topk_scores_TK.shape == topk_expert_ids_TK.shape
        and padding_mask_T.shape == topk_expert_ids_TK.shape[:1]
        and topk_expert_ids_TK.is_cuda
        and topk_scores_TK.device == topk_expert_ids_TK.device
        and padding_mask_T.device == topk_expert_ids_TK.device
        and topk_expert_ids_TK.is_contiguous()
        and topk_scores_TK.is_contiguous()
        and padding_mask_T.is_contiguous()
    )


def forward(
    topk_expert_ids_TK: torch.Tensor,
    topk_scores_TK: torch.Tensor,
    padding_mask_T: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The masked ids and scores."""
    ids_out_TK = torch.empty_like(topk_expert_ids_TK)
    scores_out_TK = torch.empty_like(topk_scores_TK)
    num_routes = topk_expert_ids_TK.numel()
    if num_routes:
        _launch(
            _forward_kernel,
            (
                topk_expert_ids_TK,
                topk_scores_TK,
                padding_mask_T,
                ids_out_TK,
                scores_out_TK,
            ),
            num_routes,
            topk_expert_ids_TK.shape[1],
            (
                _FORWARD_SMALL_BLOCK
                if num_routes <= _FORWARD_SMALL_ROUTES
                else _FORWARD_BLOCK
            ),
            (topk_expert_ids_TK.data_ptr() | topk_scores_TK.data_ptr()) % 16 == 0,
        )
    return ids_out_TK, scores_out_TK


def backward(grad_TK: torch.Tensor, padding_mask_T: torch.Tensor) -> torch.Tensor:
    """The scores' gradient: a contiguous ``grad_TK`` with padding tokens'
    routes set to +0."""
    grad_out_TK = torch.empty_like(grad_TK)
    num_routes = grad_TK.numel()
    if num_routes:
        _launch(
            _backward_kernel,
            (grad_TK, padding_mask_T, grad_out_TK),
            num_routes,
            grad_TK.shape[1],
            (
                _BACKWARD_SMALL_BLOCK
                if num_routes <= _BACKWARD_SMALL_ROUTES
                else _BACKWARD_BLOCK
            ),
            grad_TK.data_ptr() % 16 == 0,
        )
    return grad_out_TK

# kernels/triton/moe_unpermute_and_unpad

The `triton` backend of
[`interfaces.moe_unpermute_and_unpad`](../../../interfaces/moe_unpermute_and_unpad.py):
`moe_permute_and_pad`'s kernels run in the other direction, as a custom op by
a `TritonOp` (`__init__.py`). The forward is `_scatter_kernel` (each real
padded row copied to its output row, padding rows skipped) and the backward
`_gather_kernel` (the output gradient's rows, zero rows for padding).

The kernels, their inputs, numerics, bitwise evidence and performance are in
[`../moe_permute_and_pad/README.md`](../moe_permute_and_pad/README.md).

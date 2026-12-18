# AGENTS.md

Rules for agents (and people) changing this repo.

## Index width (inductor_triton kernels)

- Compile every specialization with int64 indexing: put
  `"avoid_32bit_indexing_guards": True` in the recipe's `INDUCTOR_CONFIG`.
- One specialization per layout. Don't add `*_int64_indexing` copies.
- If int64 is slow because the index math divides by a runtime size, make
  those dims static (`SPECIALIZATION_STATIC_DIMS`) or tile in 2D
  (`triton.prefer_nd_tiling`).
- Keep an int32 path only if it measurably moves a model step, and put the
  numbers in the recipe.

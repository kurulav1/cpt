# cpt_linalg

`cpt_linalg` is the training engine's linear algebra boundary. The trainer should call this layer for dense kernels and memory movement instead of reaching directly into CUDA, cuBLAS, NCCL, sockets, or future distributed runtimes.

## Current surface

- CUDA device allocation and host/device copies.
- Device context, topology, workspace, and execution-plan data types for the single-node execution layer.
- cuBLAS-backed matrix multiply variants used by output heads, FFNs, Q/K/V projections, and attention output projections:
  - `lhs * rhs`
  - `lhs^T * rhs`
  - `lhs * rhs^T`
- Exact CUDA causal attention forward/backward for the current GPT block layout.
- CUDA cross-entropy loss and logits-gradient generation for large-vocabulary output heads.
- CUDA GELU forward/backward and column reductions used by transformer FFN training.
- Small elementwise kernels retained from the earlier CUDA utility layer.

## Direction

The public API is intentionally small while the trainer is still maturing. The next production steps are:

1. Introduce explicit streams and workspace ownership so callers can reuse allocations and overlap transfers.
2. Add a configurable math policy for FP32, TF32, BF16, and FP16 Tensor Core paths.
3. Add a planner that can tile large GEMMs across local devices.
4. Add NCCL collectives for NVLink and multi-GPU nodes.
5. Add a network transport layer only after local multi-GPU scheduling is stable.

The important rule is that model code should express operations, not topology. Device selection, tiling, collectives, retries, and transport belong here.

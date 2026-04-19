# cpt_linalg

`cpt_linalg` is the training engine's linear algebra boundary. The trainer should call this layer for dense kernels and memory movement instead of reaching directly into CUDA, cuBLAS, NCCL, sockets, or future distributed runtimes.

## Current surface

- Execution planning with host, CUDA-device, and data-parallel rank worker descriptors.
- `LinalgRuntime` ownership for the selected execution plan and per-CUDA-device workspace arenas.
- `LinalgRuntime` ownership for one non-blocking CUDA stream per planned CUDA worker.
- Runtime-owned CUDA scratch allocation for output-head, FFN, QKV, and attention-output backward intermediates, with persistent buffers as fallback.
- Stream-dispatched cuBLAS GEMMs for output-head, FFN, QKV, and attention-output CUDA paths.
- Built-in plugin descriptors for CUDA runtime, cuBLAS GEMM, CUDA transformer kernels, and filesystem collectives.
- CUDA device allocation and host/device copies.
- Device context, topology, workspace, and execution-plan data types for the single-node execution layer.
- cuBLAS-backed matrix multiply variants used by output heads, FFNs, Q/K/V projections, and attention output projections:
  - `lhs * rhs`
  - `lhs^T * rhs`
  - `lhs * rhs^T`
- Exact CUDA causal attention forward/backward for the current GPT block layout.
- CUDA cross-entropy loss and logits-gradient generation for large-vocabulary output heads.
- CUDA GELU forward/backward and column reductions used by transformer FFN training.
- Filesystem-backed data-parallel all-reduce averaging for early distributed training runs.
- Small elementwise kernels retained from the earlier CUDA utility layer.

## Direction

The public API is intentionally small while the trainer is still maturing, but `cpt_linalg` is the intended plug-in runtime boundary for worker management, scheduling, kernels, and distributed transports. The next production steps are:

1. Move the remaining CUDA kernels and copies onto explicit runtime streams.
2. Turn worker descriptors into persistent worker pools with queues, health checks, and richer per-worker memory pools.
3. Add a configurable math policy for FP32, TF32, BF16, and FP16 Tensor Core paths.
4. Add a planner that can tile large GEMMs across local devices.
5. Add NCCL as a second collective backend for NVLink and multi-GPU nodes.
6. Add a network transport layer only after local multi-GPU scheduling is stable.

The important rule is that model code should express operations, not topology. Device selection, tiling, collectives, retries, and transport belong here.

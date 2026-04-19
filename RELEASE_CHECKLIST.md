# Release Checklist

Use this checklist before cutting a git release. It is intentionally strict about generated data and experimental outputs so the repository stays small and reproducible.

## Required Local Checks

```powershell
cmake -S . -B build -DCPT_CUDA_ARCHITECTURES=120-real
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Run the tiny deterministic training fixture with the currently implemented CUDA training path:

```powershell
.\build\Release\cpt_llm.exe --dataset data\tiny_alice.txt --format bytes --steps 2 --seq-len 8 --batch-size 1 --d-model 16 --d-ff 32 --heads 4 --layers 1 --learning-rate 0.001 --prefetch-batches 2 --validate-every 1 --val-steps 1 --cuda-output-head --cuda-ffn --cuda-attn-output --cuda-qkv --cuda-attention-core --cuda-layernorm --cuda-embeddings --cuda-optimizer
```

For distributed checks, use a fresh sync directory and confirm rank checkpoints are byte-identical after a one-step two-rank run.

## Release Hygiene

- Do not commit `build/`, generated corpora, checkpoints, logs, or scratch directories.
- Do not commit distributed sync directories or rank-local checkpoints from manual runs.
- Keep `data/tiny_alice.txt` committed as the tiny deterministic training fixture.
- For RTX 50-series local builds, prefer `-DCPT_CUDA_ARCHITECTURES=120-real` to avoid PTX / driver mismatches.
- Treat `--precision tf32|bf16|fp16` and `--tensor-parallel-size > 1` as reserved interfaces until their kernels and tests land.
- Confirm checkpoint compatibility before publishing a release that changes parameter layout, dtype policy, or tensor-parallel metadata.

## Suggested Git Steps

```powershell
git init
git add .
git commit -m "Initial training engine release"
git tag v0.1.0
```

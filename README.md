# cpt_llm

A minimal from-scratch C++ / CUDA starter project for building an LLM-style transformer training pipeline without PyTorch.

## What is included

- `src/main.cpp` - entry point with command-line dataset configuration
- `src/transformer.h` / `src/transformer.cpp` - public transformer facade and tensor wrappers
- `src/model_runtime.h` / `src/model_runtime.cpp` - pluggable runtime components for embeddings, blocks, and output heads
- `src/data_loader.*` - real corpus loading and contiguous next-token batch sampling
- `src/linalg` - separate linear algebra library boundary for cuBLAS-backed GEMM, CUDA kernels, and future multi-device scheduling
- `CMakeLists.txt` - build configuration for CMake + CUDA

## Build

From the repository root:

```powershell
mkdir build
cd build
cmake ..
cmake --build . --config Release
```

When supported by your CMake version, the build defaults to the native GPU architecture.
If CMake cannot infer your GPU target, or if your driver rejects PTX from a newer CUDA toolkit, pass a real architecture explicitly so the binary contains native SASS for your GPU:

```powershell
cmake .. -DCPT_CUDA_ARCHITECTURES=89
cmake .. -DCPT_CUDA_ARCHITECTURES=120-real
```

## Dataset formats

The executable expects a real dataset file and supports these formats:

- `bytes`: raw text or binary corpus, one byte per token, fixed vocabulary size `256`
- `u16`: packed binary `uint16_t` token ids
- `u32`: packed binary `uint32_t` token ids
- `text_ids`: whitespace-separated integer token ids

`bytes` mode is the easiest way to train on real corpora without an external tokenizer. If you already have GPT-style tokenized data, `u16`, `u32`, or `text_ids` lets you plug it in directly.

## Prepare a dataset

Use `tools/prepare_dataset.py` to convert raw corpus files into packed token files for the trainer.

Byte-level packing from raw text:

```powershell
python tools\prepare_dataset.py --input data\wikipedia.txt --output data\wiki_bytes.bin --mode bytes
```

GPT-style tokenization with a Hugging Face tokenizer:

```powershell
python tools\prepare_dataset.py --input data\wikipedia.txt --output data\wiki_gpt2.bin --mode hf --tokenizer gpt2 --dtype u16 --append-eos
```

Multiple inputs or a whole directory:

```powershell
python tools\prepare_dataset.py --input data\books --input data\papers --pattern *.txt --output data\corpus_gpt2.bin --mode hf --tokenizer gpt2 --dtype u16 --append-eos
```

Sharded dataset manifest for larger corpora:

```powershell
python tools\prepare_dataset.py --input data\books --output data\corpus_bytes.json --mode bytes --shard-size-tokens 50000000
python tools\prepare_dataset.py --input data\books --output data\corpus_gpt2.json --mode hf --tokenizer gpt2 --dtype u16 --append-eos --shard-size-tokens 50000000
```

The prep script writes:

- a packed token file such as `data\wiki_gpt2.bin`
- a metadata file such as `data\wiki_gpt2.bin.json`

With `--shard-size-tokens`, the script instead writes:

- a shard manifest JSON such as `data\corpus_gpt2.json`
- multiple shard files next to it such as `data\corpus_gpt2-000000.bin`

If your tokenizer vocabulary exceeds `65536` entries, use `--dtype u32`.
The metadata file includes the trainer format and vocabulary size so the C++ executable can infer them automatically.

## Run

```powershell
.\build\Release\cpt_llm.exe --dataset path\to\corpus.txt --format bytes
```

## Create a Tiny LLM

For a complete local loop, use the helper script. It trains a byte-level decoder model, writes a checkpoint, samples from that checkpoint, and stores the logs and generated text in one run directory.

```powershell
python tools\create_tiny_llm.py --trainer build\Release\cpt_llm.exe --dataset data\tiny_alice.txt --out-dir runs\tiny_alice --steps 200
```

Outputs:

- `runs\tiny_alice\tiny_llm.ckpt`
- `runs\tiny_alice\train.log`
- `runs\tiny_alice\generate.log`
- `runs\tiny_alice\sample.txt`

For the currently implemented CUDA path:

```powershell
python tools\create_tiny_llm.py --trainer build\Release\cpt_llm.exe --dataset data\tiny_alice.txt --out-dir runs\tiny_alice_cuda --steps 200 --cuda --linalg-workspace-bytes 16777216
```

This is still a tiny byte-level model, so it is a creation sanity loop rather than a useful chatbot. Use a larger corpus, longer context, larger hidden sizes, and many more steps for better text.

Examples:

```powershell
.\build\Release\cpt_llm.exe --dataset data\wikipedia.txt --format bytes --steps 200 --seq-len 128 --batch-size 8
.\build\Release\cpt_llm.exe --dataset data\wikipedia.txt --format bytes --split val --steps 50
.\build\Release\cpt_llm.exe --dataset data\train_tokens_u16.bin --format u16 --steps 200 --seq-len 256 --batch-size 4
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --steps 200 --seq-len 256 --batch-size 4
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --steps 200 --seq-len 256 --batch-size 4 --cuda-output-head
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --steps 200 --seq-len 256 --batch-size 4 --cuda-output-head --cuda-ffn
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --steps 200 --seq-len 256 --batch-size 4 --cuda-output-head --cuda-ffn --cuda-attn-output
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --steps 200 --seq-len 256 --batch-size 4 --cuda-output-head --cuda-ffn --cuda-attn-output --cuda-qkv
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --steps 200 --seq-len 256 --batch-size 4 --cuda-output-head --cuda-ffn --cuda-attn-output --cuda-qkv --cuda-attention-core
.\build\Release\cpt_llm.exe --dataset data\train_ids.txt --format text_ids --vocab-size 50257
```

Tiny end-to-end training check:

```powershell
.\build\Release\cpt_llm.exe --dataset data\tiny_alice.txt --format bytes --steps 5 --seq-len 8 --batch-size 1 --d-model 16 --d-ff 32 --heads 4 --layers 1 --prefetch-batches 2 --validate-every 1 --val-steps 1
```

## Training state

The trainer now uses AdamW in the reference training path and supports saving or resuming trainer checkpoints.

Examples:

```powershell
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --steps 1000 --checkpoint-out checkpoints\run1.ckpt
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --checkpoint-in checkpoints\run1.ckpt --steps 500
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --steps 10000 --checkpoint-out checkpoints\run1.ckpt --checkpoint-every 1000
```

Useful optimizer flags:

- `--learning-rate`
- `--grad-accum`
- `--lr-schedule`
- `--warmup-steps`
- `--lr-decay-steps`
- `--min-learning-rate`
- `--adam-beta1`
- `--adam-beta2`
- `--adam-eps`
- `--weight-decay`
- `--max-grad-norm`

Useful data-loading flags:

- `--prefetch-batches`

Runtime acceleration flags:

- `--cuda-output-head`
- `--cuda-ffn`
- `--cuda-attn-output`
- `--cuda-qkv`
- `--cuda-attention-core`
- `--precision`
- `--tensor-parallel-size`
- `--device-ids`

Validation flags:

- `--validate-every`
- `--val-steps`
- `--best-checkpoint-out`

Example with warmup/cosine decay and best-checkpoint tracking:

```powershell
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --steps 5000 --learning-rate 3e-4 --lr-schedule warmup_cosine --warmup-steps 200 --lr-decay-steps 5000 --min-learning-rate 3e-5 --validate-every 100 --val-steps 8 --checkpoint-out checkpoints\run1_last.ckpt --best-checkpoint-out checkpoints\run1_best.ckpt
```

Example with gradient accumulation:

```powershell
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --steps 2000 --batch-size 2 --grad-accum 8 --learning-rate 3e-4
```

## Distributed data parallel

The first distributed path is a hand-rolled, multi-process data-parallel synchronizer behind the `cpt_linalg` collective interface. Start one process per rank with the same model/training arguments, a unique `--data-parallel-rank`, the same `--data-parallel-size`, and a shared `--dist-sync-dir`. Each rank samples a different data stream by default, passes its flattened gradients to the configured collective backend, averages gradients, then applies the same AdamW update.

Two-rank example on one machine:

```powershell
mkdir tmp_dist_sync
Start-Process -NoNewWindow .\build\Release\cpt_llm.exe -ArgumentList "--dataset data\tiny_alice.txt --format bytes --steps 10 --seq-len 8 --batch-size 1 --d-model 16 --d-ff 32 --heads 4 --layers 1 --data-parallel-size 2 --data-parallel-rank 0 --collective-backend filesystem --dist-sync-dir tmp_dist_sync --checkpoint-out checkpoints\rank0.ckpt"
Start-Process -NoNewWindow .\build\Release\cpt_llm.exe -ArgumentList "--dataset data\tiny_alice.txt --format bytes --steps 10 --seq-len 8 --batch-size 1 --d-model 16 --d-ff 32 --heads 4 --layers 1 --data-parallel-size 2 --data-parallel-rank 1 --collective-backend filesystem --dist-sync-dir tmp_dist_sync --checkpoint-out checkpoints\rank1.ckpt"
```

Use a fresh sync directory for each run. `filesystem` is the only implemented collective backend today; NCCL can now be added at the linalg collective layer without changing trainer gradient plumbing.

`cpt_linalg` now also builds and reports an execution plan with host workers, CUDA-device workers, data-parallel rank workers, built-in plugin descriptors, per-CUDA-device workspace arenas, and one non-blocking CUDA stream per CUDA worker. The model runtime receives the active `LinalgRuntime`, resets arenas at train/eval/generation boundaries, uses the CUDA arena for output-head, FFN, QKV, and attention-output backward scratch, and runs the GEMM-heavy output-head, FFN, QKV, and attention-output CUDA paths through the runtime stream. Use `--linalg-host-workers` to reserve a specific host-worker count, or leave it at `0` for the planner default. Use `--linalg-workspace-bytes` to pre-reserve device workspace memory per CUDA worker.

## Generate from a checkpoint

After training a checkpoint, sample from it with `--generate`. If you omit `--steps`, generation runs without additional training and reads the model shape from the checkpoint header.

Byte-level example:

```powershell
.\build\Release\cpt_llm.exe --checkpoint-in checkpoints\run1.ckpt --format bytes --generate --prompt "Alice" --max-new-tokens 80 --temperature 0.8 --top-k 40
```

Packed token-id example when you do not have a tokenizer decoder wired into the C++ executable:

```powershell
.\build\Release\cpt_llm.exe --checkpoint-in checkpoints\run1.ckpt --format u16 --generate --prompt-ids "464, 3290, 318" --max-new-tokens 40 --temperature 0
```

See all options with:

```powershell
.\build\Release\cpt_llm.exe --help
```

## Architecture configuration

The trainer now carries explicit architecture metadata so the codebase can evolve toward multiple model families cleanly.

Example presets:

```powershell
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --arch gpt2
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --arch llama
.\build\Release\cpt_llm.exe --dataset data\wiki_gpt2.bin.json --family encoder --non-causal
```

Available architecture controls:

- `--arch <gpt|gpt2|llama|bert|t5|mamba>`
- `--family <decoder|encoder|encoder_decoder|state_space|mixer|custom>`
- `--attention <mha|mqa|gqa|none>`
- `--norm <layernorm|rmsnorm|scalenorm|none>`
- `--pos-enc <learned|sinusoidal|rope|alibi|none>`
- `--activation <gelu|silu|swiglu|relu>`
- `--kv-heads <count>`
- `--no-bias`
- `--non-causal`

## Notes

- The loader now samples contiguous next-token windows from a real corpus instead of generating random tokens.
- Fixed-width binary corpora (`bytes`, `u16`, `u32`) now use memory-mapped random access instead of loading the whole dataset into RAM.
- Sharded fixed-width corpora are now first-class datasets via manifest JSON files, so large corpora can span many mapped shard files cleanly.
- `--prefetch-batches` enables a bounded background queue for batch assembly while the trainer consumes the previous batch.
- `--cuda-output-head` moves the output projection, cross-entropy logits gradient, and output-head backward matrix multiplies onto CUDA/cuBLAS while keeping the rest of the trainer on the reference path.
- `--cuda-ffn` moves each transformer block's feed-forward `W1/GELU/W2` path and FFN gradients onto CUDA/cuBLAS. It is most useful once the FFN dimensions are large enough to outweigh host/device transfers.
- `--cuda-attn-output` moves each transformer block's attention output projection `W_o` and its gradients onto CUDA/cuBLAS.
- `--cuda-qkv` moves each transformer block's Q/K/V projections and projection gradients onto CUDA/cuBLAS while preserving the current per-head checkpoint layout.
- `--cuda-attention-core` moves the causal attention scores, mask, softmax, value accumulation, and attention backward core onto CUDA while keeping CPU fallback available.
- `--cuda-layernorm` moves each transformer block's LayerNorm forward/backward and affine parameter gradients onto CUDA while preserving CPU fallback.
- `--cuda-embeddings` moves token/position embedding gather and repeated-token scatter-add gradients onto CUDA while preserving CPU fallback.
- `--cuda-optimizer` moves AdamW parameter updates and optimizer-state updates onto CUDA while copying updated host-owned weights back for checkpoints and CPU fallback.
- `--precision` currently accepts `fp32_pedantic` only; `tf32`, `bf16`, and `fp16` are reserved interfaces for the next precision-policy milestone.
- `--tensor-parallel-size` and `--device-ids` establish the single-node execution interface. Tensor parallel sizes greater than `1` are intentionally rejected until NCCL-backed collectives land.
- `--data-parallel-size`, `--data-parallel-rank`, `--collective-backend`, and `--dist-sync-dir` enable distributed gradient averaging across multiple trainer processes.
- `--linalg-host-workers` controls the host-worker count reserved by the linalg execution planner.
- `--linalg-workspace-bytes` pre-reserves reusable CUDA workspace memory per planned CUDA worker.
- Training logs include per-microbatch milliseconds and tokens/second so CUDA changes can be compared with the same command line.
- `text_ids` still uses the simpler in-memory path for now, since whitespace token files need a different indexing strategy than packed binary tokens.
- `--split train|val` and `--train-fraction` let you keep a held-out portion of the same corpus file.
- `--vocab-size` is optional. If omitted, the executable derives the vocabulary size from the dataset or reads it from prep metadata.
- `tools/prepare_dataset.py` supports either raw bytes or Hugging Face tokenizers, including `gpt2`.
- `tools/create_tiny_llm.py` runs the smallest complete train-checkpoint-generate loop for a byte-level model.
- The GPT-style runtime is now split into embedding, block, and output-head components so new architectures can plug in at the runtime layer instead of rewriting `main`.
- Linear algebra is now isolated behind the `cpt_linalg` sub-project so cuBLAS, CUDA kernels, NCCL, NVLink, and future networked execution can evolve outside the model runtime.
- The current training path is a reference full-backward implementation in `src/model_runtime.cpp`, intended for correctness and engine bring-up before CUDA backward kernels are added.
- AdamW optimizer state and trainer checkpoint save/load are implemented for the current reference training path.
- Learning-rate scheduling now supports constant LR or `warmup_cosine`, and the trainer prints the effective LR each step.
- Gradient accumulation now supports larger effective batch sizes with `--grad-accum`, and `--steps` now refers to optimizer updates rather than raw microbatches.
- Data-parallel ranks synchronize after local gradient accumulation and before whole-model gradient clipping.
- Gradient clipping is now applied once across the whole accumulated model gradient, instead of independently per component.
- Validation can now save a separate best-loss checkpoint with `--best-checkpoint-out`.
- Checkpoint-backed generation can sample byte text directly or print generated token ids for externally tokenized corpora.
- The reference trainer now fails fast on non-finite logits, losses, gradients, and weight updates instead of silently continuing.
- `--layers` now instantiates multiple decoder blocks in the current runtime instead of acting as unused metadata.
- The current CUDA model implementation still only supports the GPT-style subset: decoder-only, MHA, LayerNorm, learned absolute positions, GELU, causal training, and bias-enabled FFN blocks.
- The architecture config layer is there so broader families can be added without rewiring the whole training entry point again.
- The dataset path is now real and usable, but the model and optimizer are still early-stage scaffolding.

## Tests

```powershell
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

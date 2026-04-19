#!/usr/bin/env python3

import argparse
import subprocess
import sys
from pathlib import Path


def default_trainer_path(repo_root: Path) -> Path:
    candidates = [
        repo_root / "build" / "Release" / "cpt_llm.exe",
        repo_root / "build" / "cpt_llm.exe",
        repo_root / "build" / "cpt_llm",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def run_command(command: list[str], log_path: Path) -> str:
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise RuntimeError(f"Command failed with exit code {result.returncode}: {' '.join(command)}")
    return result.stdout


def generated_text_from_output(output: str) -> str:
    marker = "Generated text:\n"
    if marker not in output:
        return output
    return output.split(marker, 1)[1].strip()


def build_cuda_flags(enable_cuda: bool) -> list[str]:
    if not enable_cuda:
        return []
    return [
        "--cuda-output-head",
        "--cuda-ffn",
        "--cuda-attn-output",
        "--cuda-qkv",
        "--cuda-attention-core",
        "--cuda-layernorm",
        "--cuda-embeddings",
        "--cuda-optimizer",
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a tiny byte-level LLM checkpoint and immediately sample from it."
    )
    parser.add_argument("--trainer", type=Path, default=None, help="Path to cpt_llm executable.")
    parser.add_argument("--dataset", type=Path, default=Path("data/tiny_alice.txt"), help="Raw text corpus.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/tiny_llm"), help="Directory for checkpoint/logs/sample.")
    parser.add_argument("--steps", type=int, default=200, help="Optimizer steps for the tiny training run.")
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--d-ff", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--prompt", default="Alice", help="Prompt used for checkpoint sampling.")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--sample-seed", type=int, default=1234)
    parser.add_argument("--cuda", action="store_true", help="Enable all currently implemented CUDA model paths.")
    parser.add_argument("--linalg-workspace-bytes", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    args = parse_args()

    trainer = args.trainer or default_trainer_path(repo_root)
    if not trainer.is_absolute():
        trainer = repo_root / trainer
    dataset = args.dataset if args.dataset.is_absolute() else repo_root / args.dataset
    out_dir = args.out_dir if args.out_dir.is_absolute() else repo_root / args.out_dir

    if not trainer.exists():
        raise RuntimeError(f"Trainer executable does not exist: {trainer}")
    if not dataset.exists():
        raise RuntimeError(f"Dataset does not exist: {dataset}")
    if args.steps <= 0:
        raise RuntimeError("--steps must be positive.")

    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "tiny_llm.ckpt"
    train_log_path = out_dir / "train.log"
    generate_log_path = out_dir / "generate.log"
    sample_path = out_dir / "sample.txt"

    train_command = [
        str(trainer),
        "--dataset",
        str(dataset),
        "--format",
        "bytes",
        "--steps",
        str(args.steps),
        "--seq-len",
        str(args.seq_len),
        "--batch-size",
        str(args.batch_size),
        "--d-model",
        str(args.d_model),
        "--d-ff",
        str(args.d_ff),
        "--heads",
        str(args.heads),
        "--layers",
        str(args.layers),
        "--learning-rate",
        str(args.learning_rate),
        "--checkpoint-out",
        str(checkpoint_path),
        *build_cuda_flags(args.cuda),
    ]
    if args.linalg_workspace_bytes > 0:
        train_command.extend(["--linalg-workspace-bytes", str(args.linalg_workspace_bytes)])

    print("Training tiny LLM...")
    print(" ".join(train_command))
    run_command(train_command, train_log_path)

    generate_command = [
        str(trainer),
        "--checkpoint-in",
        str(checkpoint_path),
        "--format",
        "bytes",
        "--generate",
        "--prompt",
        args.prompt,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--temperature",
        str(args.temperature),
        "--top-k",
        str(args.top_k),
        "--sample-seed",
        str(args.sample_seed),
    ]
    if args.cuda:
        generate_command.extend(build_cuda_flags(True))
    if args.linalg_workspace_bytes > 0:
        generate_command.extend(["--linalg-workspace-bytes", str(args.linalg_workspace_bytes)])

    print("Sampling tiny LLM...")
    print(" ".join(generate_command))
    generation_output = run_command(generate_command, generate_log_path)
    sample_path.write_text(generated_text_from_output(generation_output) + "\n", encoding="utf-8")

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Training log: {train_log_path}")
    print(f"Generation log: {generate_log_path}")
    print(f"Sample: {sample_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

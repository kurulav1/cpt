#!/usr/bin/env python3

import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run_trainer(trainer_path: Path, corpus_path: Path, extra_args: list[str]) -> str:
    result = subprocess.run(
        [
            str(trainer_path),
            "--dataset",
            str(corpus_path),
            "--format",
            "bytes",
            "--steps",
            "2",
            "--seq-len",
            "8",
            "--batch-size",
            "1",
            "--d-model",
            "16",
            "--d-ff",
            "32",
            "--heads",
            "4",
            "--layers",
            "1",
            "--learning-rate",
            "0.001",
            "--prefetch-batches",
            "2",
            "--validate-every",
            "1",
            "--val-steps",
            "1",
            *extra_args,
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise RuntimeError(f"Trainer exited with status {result.returncode}.")

    return result.stdout


def parse_losses(output: str) -> list[float]:
    return [float(match) for match in re.findall(r"loss=([0-9]+(?:\.[0-9]+)?)", output)]


def run_generation(trainer_path: Path, checkpoint_path: Path) -> str:
    result = subprocess.run(
        [
            str(trainer_path),
            "--checkpoint-in",
            str(checkpoint_path),
            "--format",
            "bytes",
            "--generate",
            "--prompt",
            "Alice",
            "--max-new-tokens",
            "4",
            "--temperature",
            "0",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise RuntimeError(f"Generation exited with status {result.returncode}.")

    return result.stdout


def run_distributed_training(trainer_path: Path, corpus_path: Path, temp_dir: Path):
    sync_dir = temp_dir / "sync"
    rank0_checkpoint = temp_dir / "rank0.ckpt"
    rank1_checkpoint = temp_dir / "rank1.ckpt"

    def command(rank: int, checkpoint_path: Path) -> list[str]:
        return [
            str(trainer_path),
            "--dataset",
            str(corpus_path),
            "--format",
            "bytes",
            "--steps",
            "1",
            "--seq-len",
            "8",
            "--batch-size",
            "1",
            "--d-model",
            "16",
            "--d-ff",
            "32",
            "--heads",
            "4",
            "--layers",
            "1",
            "--learning-rate",
            "0.001",
            "--data-parallel-size",
            "2",
            "--data-parallel-rank",
            str(rank),
            "--collective-backend",
            "filesystem",
            "--dist-sync-dir",
            str(sync_dir),
            "--dist-timeout-ms",
            "30000",
            "--checkpoint-out",
            str(checkpoint_path),
        ]

    processes = [
        subprocess.Popen(command(0, rank0_checkpoint), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE),
        subprocess.Popen(command(1, rank1_checkpoint), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE),
    ]

    outputs = []
    for process in processes:
        stdout, stderr = process.communicate(timeout=30)
        outputs.append((process.returncode, stdout, stderr))

    for returncode, stdout, stderr in outputs:
        if returncode != 0:
            for _, peer_stdout, peer_stderr in outputs:
                sys.stderr.write(peer_stdout)
                sys.stderr.write(peer_stderr)
            raise RuntimeError(f"Distributed trainer exited with status {returncode}.")

    require(rank0_checkpoint.exists(), "Rank 0 checkpoint was not written.")
    require(rank1_checkpoint.exists(), "Rank 1 checkpoint was not written.")
    require(rank0_checkpoint.read_bytes() == rank1_checkpoint.read_bytes(), "Distributed ranks produced different checkpoints.")

    return [stdout for _, stdout, _ in outputs]


def assert_training_output(
    output: str,
    expected_layernorm_backend: str,
    expected_embedding_backend: str,
    expected_optimizer_backend: str,
) -> list[float]:
    require("Dataset storage: mmap" in output, "Tiny training should use the mmap data path.")
    require("Dataset prefetch: 2 batches" in output, "Tiny training should use configured prefetching.")
    require("Linalg execution plan:" in output, "Tiny training did not report the linalg execution plan.")
    require("Linalg workspaces:" in output, "Tiny training did not report linalg workspaces.")
    require("Linalg streams:" in output, "Tiny training did not report linalg streams.")
    require(f"LayerNorm backend: {expected_layernorm_backend}" in output, "Tiny training used the wrong LayerNorm backend.")
    require(f"Embedding backend: {expected_embedding_backend}" in output, "Tiny training used the wrong embedding backend.")
    require(f"Optimizer backend: {expected_optimizer_backend}" in output, "Tiny training used the wrong optimizer backend.")
    require("Step 2" in output, "Tiny training did not complete two optimizer steps.")
    require("Validation step 2" in output, "Tiny training did not run validation.")

    losses = parse_losses(output)
    require(losses, "Tiny training did not report losses.")
    require(all(math.isfinite(loss) for loss in losses), "Tiny training reported a non-finite loss.")
    return losses


def main() -> int:
    repo_root = Path(sys.argv[1]).resolve()
    trainer_path = Path(sys.argv[2])
    if not trainer_path.is_absolute():
        trainer_path = Path.cwd() / trainer_path

    corpus_path = repo_root / "data" / "tiny_alice.txt"
    cpu_output = run_trainer(trainer_path, corpus_path, [])
    cpu_losses = assert_training_output(cpu_output, "CPU", "CPU", "CPU")

    with tempfile.TemporaryDirectory(prefix="cpt-generation-test-") as temp_dir:
        checkpoint_path = Path(temp_dir) / "tiny.ckpt"
        checkpoint_output = run_trainer(trainer_path, corpus_path, ["--checkpoint-out", str(checkpoint_path)])
        assert_training_output(checkpoint_output, "CPU", "CPU", "CPU")
        require(checkpoint_path.exists(), "Tiny checkpoint was not written.")
        generation_output = run_generation(trainer_path, checkpoint_path)
        require("Loaded checkpoint from" in generation_output, "Generation did not load the checkpoint.")
        require("Generated text:" in generation_output, "Generation did not print generated text.")
        require("Alice" in generation_output, "Generated byte text should include the prompt.")

    with tempfile.TemporaryDirectory(prefix="cpt-distributed-test-") as temp_dir:
        distributed_outputs = run_distributed_training(trainer_path, corpus_path, Path(temp_dir))
        require("Data parallel: rank 0/2" in distributed_outputs[0], "Rank 0 did not report distributed mode.")
        require("Data parallel: rank 1/2" in distributed_outputs[1], "Rank 1 did not report distributed mode.")
        require("Collective backend: filesystem" in distributed_outputs[0], "Rank 0 did not report the collective backend.")
        require("Collective backend: filesystem" in distributed_outputs[1], "Rank 1 did not report the collective backend.")
        require("Step 1" in distributed_outputs[0], "Rank 0 did not complete a distributed step.")
        require("Step 1" in distributed_outputs[1], "Rank 1 did not complete a distributed step.")

    cuda_layernorm_output = run_trainer(trainer_path, corpus_path, ["--cuda-layernorm"])
    cuda_layernorm_losses = assert_training_output(cuda_layernorm_output, "CUDA", "CPU", "CPU")
    require(
        len(cpu_losses) == len(cuda_layernorm_losses),
        "CPU and CUDA LayerNorm runs reported different loss counts.",
    )
    for idx, (cpu_loss, cuda_loss) in enumerate(zip(cpu_losses, cuda_layernorm_losses), start=1):
        require(
            math.isclose(cpu_loss, cuda_loss, rel_tol=1e-5, abs_tol=1e-5),
            f"CPU and CUDA LayerNorm loss {idx} diverged: cpu={cpu_loss} cuda={cuda_loss}",
        )

    cuda_embedding_output = run_trainer(trainer_path, corpus_path, ["--cuda-embeddings"])
    cuda_embedding_losses = assert_training_output(cuda_embedding_output, "CPU", "CUDA", "CPU")
    require(
        len(cpu_losses) == len(cuda_embedding_losses),
        "CPU and CUDA embedding runs reported different loss counts.",
    )
    for idx, (cpu_loss, cuda_loss) in enumerate(zip(cpu_losses, cuda_embedding_losses), start=1):
        require(
            math.isclose(cpu_loss, cuda_loss, rel_tol=1e-5, abs_tol=1e-5),
            f"CPU and CUDA embedding loss {idx} diverged: cpu={cpu_loss} cuda={cuda_loss}",
        )

    cuda_optimizer_output = run_trainer(trainer_path, corpus_path, ["--cuda-optimizer"])
    cuda_optimizer_losses = assert_training_output(cuda_optimizer_output, "CPU", "CPU", "CUDA")
    require(
        len(cpu_losses) == len(cuda_optimizer_losses),
        "CPU and CUDA optimizer runs reported different loss counts.",
    )
    for idx, (cpu_loss, cuda_loss) in enumerate(zip(cpu_losses, cuda_optimizer_losses), start=1):
        require(
            math.isclose(cpu_loss, cuda_loss, rel_tol=1e-5, abs_tol=1e-5),
            f"CPU and CUDA optimizer loss {idx} diverged: cpu={cpu_loss} cuda={cuda_loss}",
        )

    full_cuda_output = run_trainer(
        trainer_path,
        corpus_path,
        [
            "--cuda-output-head",
            "--cuda-ffn",
            "--cuda-attn-output",
            "--cuda-qkv",
            "--cuda-attention-core",
            "--cuda-layernorm",
            "--cuda-embeddings",
            "--cuda-optimizer",
        ],
    )
    full_cuda_losses = assert_training_output(full_cuda_output, "CUDA", "CUDA", "CUDA")
    require(
        len(cpu_losses) == len(full_cuda_losses),
        "CPU and full CUDA runs reported different loss counts.",
    )
    for idx, (cpu_loss, cuda_loss) in enumerate(zip(cpu_losses, full_cuda_losses), start=1):
        require(
            math.isclose(cpu_loss, cuda_loss, rel_tol=1e-5, abs_tol=1e-5),
            f"CPU and full CUDA loss {idx} diverged: cpu={cpu_loss} cuda={cuda_loss}",
        )

    print("Tiny training test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

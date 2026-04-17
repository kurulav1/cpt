#!/usr/bin/env python3

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run_trainer(trainer_path: Path, dataset_path: Path, extra_args=None) -> str:
    args = [
        str(trainer_path),
        "--dataset",
        str(dataset_path),
        "--steps",
        "1",
        "--seq-len",
        "4",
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
    ]
    if extra_args:
        args.extend(extra_args)

    result = subprocess.run(args, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise RuntimeError(f"Trainer exited with code {result.returncode}.")
    return result.stdout


def test_single_file_mmap(trainer_path: Path, temp_dir: Path):
    dataset_path = temp_dir / "single.bin"
    dataset_path.write_bytes(bytes(range(32)))

    output = run_trainer(
        trainer_path,
        dataset_path,
        ["--format", "bytes", "--prefetch-batches", "2"],
    )
    require("Dataset storage: mmap" in output, "Single-file fixed-width dataset should use mmap.")
    require("Dataset prefetch: 2 batches" in output, "Prefetch configuration was not reported.")
    require("Step 1" in output, "Single-file mmap training did not complete one step.")


def test_sharded_mmap(trainer_path: Path, temp_dir: Path):
    shard0 = temp_dir / "shard-000000.bin"
    shard1 = temp_dir / "shard-000001.bin"
    manifest_path = temp_dir / "dataset.json"
    shard0.write_bytes(bytes(range(16)))
    shard1.write_bytes(bytes(range(16, 32)))

    manifest = {
        "dataset_kind": "sharded",
        "format": "bytes",
        "dtype": "bytes",
        "vocab_size": 256,
        "max_token_id": 255,
        "num_tokens": 32,
        "shards": [
            {"path": shard0.name, "num_tokens": 16},
            {"path": shard1.name, "num_tokens": 16},
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    output = run_trainer(
        trainer_path,
        manifest_path,
        ["--prefetch-batches", "2"],
    )
    require("Dataset storage: mmap_sharded" in output, "Sharded fixed-width dataset should use sharded mmap.")
    require("Dataset prefetch: 2 batches" in output, "Prefetch configuration was not reported.")
    require("Step 1" in output, "Sharded mmap training did not complete one step.")


def main() -> int:
    trainer_path = Path(sys.argv[1])
    if not trainer_path.is_absolute():
        trainer_path = Path.cwd() / trainer_path

    temp_dir = Path(tempfile.mkdtemp(prefix="cpt-data-loader-cli-tests-"))
    try:
        test_single_file_mmap(trainer_path, temp_dir)
        test_sharded_mmap(trainer_path, temp_dir)
        print("Data loader CLI tests passed.")
        return 0
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())

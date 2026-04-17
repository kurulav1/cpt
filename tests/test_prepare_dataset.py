#!/usr/bin/env python3

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run(*args):
    subprocess.run(args, check=True)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def test_byte_mode_metadata(repo_root: Path, temp_dir: Path):
    input_path = temp_dir / "input.txt"
    output_path = temp_dir / "bytes.bin"
    input_bytes = b"abcdef"
    input_path.write_bytes(input_bytes)

    run(
        sys.executable,
        str(repo_root / "tools" / "prepare_dataset.py"),
        "--input",
        str(input_path),
        "--output",
        str(output_path),
        "--mode",
        "bytes",
    )

    metadata = json.loads(output_path.with_suffix(output_path.suffix + ".json").read_text(encoding="utf-8"))
    require(metadata["dtype"] == "bytes", "Byte mode should record dtype=bytes.")
    require(metadata["trainer_format"] == "bytes", "Byte mode should record trainer_format=bytes.")
    require(output_path.read_bytes() == input_bytes, "Byte mode output should preserve raw bytes.")


def test_sharded_manifest(repo_root: Path, temp_dir: Path):
    input_path = temp_dir / "input.txt"
    manifest_path = temp_dir / "dataset.json"
    input_path.write_text("abcdefghij", encoding="utf-8")

    run(
        sys.executable,
        str(repo_root / "tools" / "prepare_dataset.py"),
        "--input",
        str(input_path),
        "--output",
        str(manifest_path),
        "--mode",
        "bytes",
        "--shard-size-tokens",
        "4",
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(manifest["dataset_kind"] == "sharded", "Expected sharded manifest dataset_kind.")
    require(manifest["format"] == "bytes", "Expected sharded manifest format=bytes.")
    require(manifest["dtype"] == "bytes", "Expected sharded manifest dtype=bytes.")
    require(manifest["num_tokens"] == 10, "Unexpected sharded manifest token count.")
    require(len(manifest["shards"]) == 3, "Expected three shards for 10 tokens at shard size 4.")

    shard_token_counts = [entry["num_tokens"] for entry in manifest["shards"]]
    require(shard_token_counts == [4, 4, 2], "Unexpected sharded token counts.")

    shard_bytes = b"".join((manifest_path.parent / entry["path"]).read_bytes() for entry in manifest["shards"])
    require(shard_bytes == b"abcdefghij", "Sharded byte output should reconstruct the input corpus.")


def main() -> int:
    repo_root = Path(sys.argv[1]).resolve()
    temp_dir = Path(tempfile.mkdtemp(prefix="cpt-prepare-dataset-tests-"))
    try:
        test_byte_mode_metadata(repo_root, temp_dir)
        test_sharded_manifest(repo_root, temp_dir)
        print("All prepare_dataset tests passed.")
        return 0
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3

import subprocess
import sys
import tempfile
from pathlib import Path


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    repo_root = Path(sys.argv[1]).resolve()
    trainer_path = Path(sys.argv[2])
    if not trainer_path.is_absolute():
        trainer_path = Path.cwd() / trainer_path

    tool_path = repo_root / "tools" / "create_tiny_llm.py"
    corpus_path = repo_root / "data" / "tiny_alice.txt"

    with tempfile.TemporaryDirectory(prefix="cpt-create-tiny-") as temp_dir:
        out_dir = Path(temp_dir) / "run"
        result = subprocess.run(
            [
                sys.executable,
                str(tool_path),
                "--trainer",
                str(trainer_path),
                "--dataset",
                str(corpus_path),
                "--out-dir",
                str(out_dir),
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
            raise RuntimeError(f"create_tiny_llm.py exited with status {result.returncode}.")

        checkpoint_path = out_dir / "tiny_llm.ckpt"
        train_log_path = out_dir / "train.log"
        generate_log_path = out_dir / "generate.log"
        sample_path = out_dir / "sample.txt"

        require(checkpoint_path.exists(), "Tiny LLM checkpoint was not created.")
        require(train_log_path.exists(), "Training log was not created.")
        require(generate_log_path.exists(), "Generation log was not created.")
        require(sample_path.exists(), "Sample text was not created.")
        require("Final checkpoint saved" in train_log_path.read_text(encoding="utf-8"), "Training log did not save a checkpoint.")
        require("Generated text:" in generate_log_path.read_text(encoding="utf-8"), "Generation log did not include generated text.")
        require("Alice" in sample_path.read_text(encoding="utf-8"), "Sample should include the prompt.")

    print("Tiny LLM creation tool test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

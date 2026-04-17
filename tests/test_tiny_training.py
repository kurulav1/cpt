#!/usr/bin/env python3

import math
import re
import subprocess
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    repo_root = Path(sys.argv[1]).resolve()
    trainer_path = Path(sys.argv[2])
    if not trainer_path.is_absolute():
        trainer_path = Path.cwd() / trainer_path

    corpus_path = repo_root / "data" / "tiny_alice.txt"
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
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        return result.returncode

    output = result.stdout
    require("Dataset storage: mmap" in output, "Tiny training should use the mmap data path.")
    require("Dataset prefetch: 2 batches" in output, "Tiny training should use configured prefetching.")
    require("Step 2" in output, "Tiny training did not complete two optimizer steps.")
    require("Validation step 2" in output, "Tiny training did not run validation.")

    losses = [float(match) for match in re.findall(r"loss=([0-9]+(?:\.[0-9]+)?)", output)]
    require(losses, "Tiny training did not report losses.")
    require(all(math.isfinite(loss) for loss in losses), "Tiny training reported a non-finite loss.")
    print("Tiny training test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

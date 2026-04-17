#!/usr/bin/env python3

import argparse
import json
import sys
from array import array
from pathlib import Path
from typing import Iterable, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a packed token dataset for cpt_llm from one or more corpus files."
    )
    parser.add_argument(
        "--input",
        dest="inputs",
        action="append",
        required=True,
        help="Input file or directory. Repeat to include multiple paths.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output token file path. Recommended extension: .bin",
    )
    parser.add_argument(
        "--mode",
        choices=("bytes", "hf"),
        default="hf",
        help="Tokenization mode. 'hf' uses a Hugging Face tokenizer, 'bytes' writes one byte per token.",
    )
    parser.add_argument(
        "--tokenizer",
        default="gpt2",
        help="Tokenizer name or local path for --mode hf. Default: gpt2",
    )
    parser.add_argument(
        "--eos-token-id",
        type=int,
        help="Optional EOS token id override for --append-eos.",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "u16", "u32"),
        default="auto",
        help="Packed token dtype. 'auto' selects u16 when possible, otherwise u32.",
    )
    parser.add_argument(
        "--append-eos",
        action="store_true",
        help="Append the tokenizer EOS token after each input file when available.",
    )
    parser.add_argument(
        "--pattern",
        default="*",
        help="Glob pattern to use when an input path is a directory. Default: *",
    )
    parser.add_argument(
        "--metadata",
        help="Optional metadata JSON output path. Defaults to <output>.json",
    )
    parser.add_argument(
        "--shard-size-tokens",
        type=int,
        help="Write a sharded dataset manifest with shards of at most this many tokens.",
    )
    return parser.parse_args()


def collect_input_files(raw_inputs: Iterable[str], pattern: str) -> List[Path]:
    files: List[Path] = []
    for raw_path in raw_inputs:
        path = Path(raw_path)
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob(pattern) if p.is_file()))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"Input path does not exist or is not a file/directory: {path}")

    deduped: List[Path] = []
    seen = set()
    for path in files:
        resolved = path.resolve()
        if resolved not in seen:
            deduped.append(path)
            seen.add(resolved)
    if not deduped:
        raise ValueError("No input files matched the provided paths and pattern.")
    return deduped


def choose_dtype(dtype_arg: str, vocab_size: int) -> str:
    if dtype_arg != "auto":
        return dtype_arg
    return "u16" if vocab_size <= 0x10000 else "u32"


def dtype_max_value(dtype_name: str) -> int:
    if dtype_name == "bytes":
        return 0xFF
    if dtype_name == "u16":
        return 0xFFFF
    if dtype_name == "u32":
        return 0xFFFFFFFF
    raise ValueError(f"Unsupported packed dtype: {dtype_name}")


def dtype_array_code(dtype_name: str) -> str:
    if dtype_name == "bytes":
        return "B"
    if dtype_name == "u16":
        return "H"
    if dtype_name == "u32":
        return "I"
    raise ValueError(f"Unsupported packed dtype: {dtype_name}")


def load_hf_tokenizer(name_or_path: str):
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError(
            "tokenizers is required for --mode hf. Install it or use --mode bytes."
        ) from exc

    path = Path(name_or_path)
    try:
        if path.is_file():
            tokenizer = Tokenizer.from_file(str(path))
            source_name = str(path)
        else:
            tokenizer = Tokenizer.from_pretrained(name_or_path)
            source_name = name_or_path
    except Exception as exc:
        raise RuntimeError(f"Failed to load tokenizer '{name_or_path}': {exc}") from exc

    return tokenizer, source_name


def infer_eos_token_id(tokenizer, explicit_id):
    if explicit_id is not None:
        return explicit_id

    for candidate in ("<|endoftext|>", "</s>", "<eos>", "[EOS]", "<|eot_id|>", "<|end|>"):
        token_id = tokenizer.token_to_id(candidate)
        if token_id is not None:
            return int(token_id)
    return None


def write_tokens(output_path: Path, dtype_name: str, token_stream: Iterable[int]) -> int:
    type_code = dtype_array_code(dtype_name)
    max_value = dtype_max_value(dtype_name)
    chunk = array(type_code)
    count = 0

    with output_path.open("wb") as handle:
        for token in token_stream:
            if token < 0 or token > max_value:
                raise ValueError(
                    f"Token id {token} does not fit into {dtype_name}. Use --dtype u32."
                )
            chunk.append(token)
            count += 1
            if len(chunk) >= 1_000_000:
                chunk.tofile(handle)
                chunk = array(type_code)

        if chunk:
            chunk.tofile(handle)

    return count


def write_tokens_sharded(manifest_path: Path, dtype_name: str, token_stream: Iterable[int], shard_size_tokens: int):
    if manifest_path.suffix.lower() != ".json":
        raise ValueError("Sharded output requires --output to end with .json so the manifest path is explicit.")

    type_code = dtype_array_code(dtype_name)
    max_value = dtype_max_value(dtype_name)
    shard_prefix = manifest_path.stem
    shard_suffix = ".bin"
    current_chunk = array(type_code)
    shard_token_count = 0
    shard_index = 0
    total_tokens = 0
    shards = []

    def flush_current_chunk():
        nonlocal current_chunk, shard_token_count, shard_index
        if shard_token_count == 0:
            return

        shard_name = f"{shard_prefix}-{shard_index:06d}{shard_suffix}"
        shard_path = manifest_path.parent / shard_name
        with shard_path.open("wb") as handle:
            current_chunk.tofile(handle)
        shards.append({
            "path": shard_name,
            "num_tokens": shard_token_count,
        })
        shard_index += 1
        current_chunk = array(type_code)
        shard_token_count = 0

    for token in token_stream:
        if token < 0 or token > max_value:
            raise ValueError(
                f"Token id {token} does not fit into {dtype_name}. Use --dtype u32."
            )
        current_chunk.append(token)
        shard_token_count += 1
        total_tokens += 1
        if shard_token_count >= shard_size_tokens:
            flush_current_chunk()

    flush_current_chunk()
    return total_tokens, shards


def iter_byte_tokens(files: Iterable[Path]) -> Iterable[int]:
    for path in files:
        with path.open("rb") as handle:
            while True:
                block = handle.read(1 << 20)
                if not block:
                    break
                for value in block:
                    yield value


def iter_hf_tokens(files: Iterable[Path], tokenizer, append_eos: bool, eos_token_id):
    if append_eos and eos_token_id is None:
        raise ValueError(
            "No EOS token id could be inferred. Pass --eos-token-id explicitly."
        )

    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        encoding = tokenizer.encode(text, add_special_tokens=False)
        for token in encoding.ids:
            yield int(token)
        if append_eos:
            yield int(eos_token_id)


def main() -> int:
    args = parse_args()
    files = collect_input_files(args.inputs, args.pattern)
    if args.shard_size_tokens is not None and args.shard_size_tokens <= 0:
        raise ValueError("--shard-size-tokens must be positive.")
    if args.shard_size_tokens is not None and args.metadata:
        raise ValueError("--metadata cannot be used with --shard-size-tokens because the shard manifest is the dataset metadata.")
    if args.mode == "bytes" and args.dtype != "auto":
        raise ValueError("--dtype is only used with --mode hf. Byte mode always writes raw one-byte tokens.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = Path(args.metadata) if args.metadata else output_path.with_suffix(output_path.suffix + ".json")

    if args.mode == "bytes":
        tokenizer_name = "bytes"
        vocab_size = 256
        dtype_name = "bytes"
        token_stream = iter_byte_tokens(files)
        eos_enabled = False
        eos_token_id = None
        trainer_format = "bytes"
    else:
        tokenizer, tokenizer_name = load_hf_tokenizer(args.tokenizer)
        vocab_size = int(tokenizer.get_vocab_size())
        dtype_name = choose_dtype(args.dtype, vocab_size)
        eos_token_id = infer_eos_token_id(tokenizer, args.eos_token_id)
        token_stream = iter_hf_tokens(files, tokenizer, args.append_eos, eos_token_id)
        eos_enabled = bool(args.append_eos)
        trainer_format = dtype_name

    if args.shard_size_tokens is not None:
        total_tokens, shards = write_tokens_sharded(output_path, dtype_name, token_stream, args.shard_size_tokens)
        metadata = {
            "dataset_kind": "sharded",
            "mode": args.mode,
            "tokenizer": tokenizer_name,
            "dtype": dtype_name,
            "format": trainer_format,
            "vocab_size": vocab_size,
            "max_token_id": vocab_size - 1,
            "num_tokens": total_tokens,
            "num_documents": len(files),
            "append_eos": eos_enabled,
            "eos_token_id": eos_token_id,
            "inputs": [str(path) for path in files],
            "shards": shards,
        }
        output_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {total_tokens} tokens across {len(shards)} shards")
        print(f"Manifest: {output_path}")
    else:
        total_tokens = write_tokens(output_path, dtype_name, token_stream)

        metadata = {
            "output": str(output_path),
            "mode": args.mode,
            "tokenizer": tokenizer_name,
            "dtype": dtype_name,
            "trainer_format": trainer_format,
            "vocab_size": vocab_size,
            "num_tokens": total_tokens,
            "num_documents": len(files),
            "append_eos": eos_enabled,
            "eos_token_id": eos_token_id,
            "inputs": [str(path) for path in files],
        }

        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {total_tokens} tokens to {output_path}")
        print(f"Metadata: {metadata_path}")

    print(f"Mode: {args.mode}, tokenizer: {tokenizer_name}, dtype: {dtype_name}, vocab_size: {vocab_size}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)

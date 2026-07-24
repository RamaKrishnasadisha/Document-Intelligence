#!/usr/bin/env python
"""
CLI entry point for tokenizing the cleaned CORD dataset.

Usage::

    # Tokenize all splits
    python scripts/run_tokenize.py --input data/processed --output data/tokenized --max-length 1024

    # Tokenize a single split (e.g. for testing)
    python scripts/run_tokenize.py --input data/processed --output data/tokenized --splits dev

Pipeline steps
--------------
1. Load Qwen2.5 tokeniser (sets pad_token = eos_token for dynamic padding).
2. For each split (train, dev, test):
   a. Load cleaned JSONL pairs from ``{input_dir}/{split}.jsonl``.
   b. Tokenise each pair with -100 label masking on the prompt.
   c. Build a Hugging Face ``Dataset`` and cache to ``{output_dir}/{split}/``.
"""

import argparse
import sys
from pathlib import Path

from datasets import Dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tokenize and cache the CORD dataset.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/processed",
        help="Directory containing cleaned JSONL files (train.jsonl, dev.jsonl, test.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/tokenized",
        help="Output directory for cached HF Datasets.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=1024,
        help="Maximum sequence length for tokenization.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Hugging Face model ID for loading the tokenizer.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train", "dev", "test"],
        help="Splits to process (default: train dev test).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ---- 1. Load tokenizer ----
    print("Loading Qwen2.5 tokenizer ...")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)

    # Qwen2.5 tokenizer does not set pad_token by default.
    # We set it to eos_token so dynamic padding works correctly.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"  Set pad_token = eos_token ('{tokenizer.eos_token}')")
    print(f"  Vocab size: {tokenizer.vocab_size}")

    # ---- 2. Tokenize each split ----
    from src.data.clean import load_processed
    from src.data.tokenize import tokenize_dataset

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        split_path = input_dir / f"{split}.jsonl"
        if not split_path.exists():
            print(f"\n  WARNING: {split_path} not found — skipping split '{split}'")
            continue

        print(f"\n{'='*60}")
        print(f"  Processing split: {split}")
        print(f"{'='*60}")

        # 2a. Load cleaned pairs
        print(f"  Loading {split_path} ...")
        pairs = load_processed(str(split_path))
        print(f"  Loaded {len(pairs)} prompt/completion pairs")

        # 2b. Tokenize with label masking
        tokenized = tokenize_dataset(
            pairs=pairs,
            tokenizer=tokenizer,
            max_length=args.max_length,
        )

        # 2c. Build Hugging Face Dataset and cache to disk
        dataset = Dataset.from_dict(tokenized)
        cache_dir = output_dir / split
        dataset.save_to_disk(str(cache_dir))

        # Compute and report stats
        seq_lengths = [len(ids) for ids in tokenized["input_ids"]]
        completion_lengths = []
        for labels in tokenized["labels"]:
            num_completion = sum(1 for l in labels if l != -100)
            completion_lengths.append(num_completion)

        print(f"\n    Statistics for '{split}':")
        print(f"      Samples:     {len(dataset)}")
        print(f"      Avg seq len: {sum(seq_lengths) / len(seq_lengths):.0f}")
        print(f"      Max seq len: {max(seq_lengths)}")
        print(f"      Avg completion tokens: {sum(completion_lengths) / len(completion_lengths):.0f}")
        print(f"      Cached to: {cache_dir}")

    print(f"\n  All done. Tokenized data in {output_dir}/")


if __name__ == "__main__":
    main()

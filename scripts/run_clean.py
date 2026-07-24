#!/usr/bin/env python
"""
CLI entry point for CORD data cleaning pipeline.

Usage::

    # Full pipeline: download → clean → save
    python scripts/run_clean.py --data-dir data/raw/cord --out-dir data/processed

    # Skip download if data already exists
    python scripts/run_clean.py --data-dir data/raw/cord --out-dir data/processed --no-download

    # Re-download and re-process
    python scripts/run_clean.py --data-dir data/raw/cord --out-dir data/processed --force

Pipeline steps
--------------
1. Download CORD from GitHub (unless ``--no-download`` or already present).
2. For each split (train, dev, test):
   a. Load all raw JSON files.
   b. Extract spatially-sorted OCR text from each receipt.
   c. Normalise the ``gt_parse`` field to a flattened dot-separated schema.
   d. Build (prompt, completion) pairs with ground-truth JSON.
   e. Save as JSONL to ``{out_dir}/{split}.jsonl``.
"""

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and clean the CORD dataset.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw/cord",
        help="Path to raw CORD data directory (created by download).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/processed",
        help="Output directory for cleaned JSONL files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-process even if data already exists.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Skip download step. Assumes data already at --data-dir.",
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

    # ---- 1. Download (unless skipped) ----
    if not args.no_download:
        from src.data.download import download_cord

        dest_dir = str(Path(args.data_dir).parent.parent)  # data/
        try:
            download_cord(dest_dir=dest_dir, force=args.force)
            print("  Download complete.")
        except FileExistsError:
            print(f"  CORD already exists at {args.data_dir}. Use --force to re-download.")
        except Exception as e:
            print(f"  Error downloading CORD: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        print("  Skipping download (--no-download).")

    # ---- 2. Clean each split ----
    from src.data.clean import (
        build_prompt_completion_pairs,
        extract_ocr_text,
        load_raw_cord,
        normalize_schema,
        save_processed,
    )

    for split in args.splits:
        print(f"\n{'='*60}")
        print(f"  Processing split: {split}")
        print(f"{'='*60}")

        # 2a. Load raw JSON files
        raw_examples = load_raw_cord(data_dir=args.data_dir, split=split)

        # 2b. Extract OCR text + normalise schema for each receipt
        ocr_texts: list[str] = []
        normalized: list[dict] = []
        skip_count = 0
        for raw in raw_examples:
            text = extract_ocr_text(raw)
            flat = normalize_schema(raw)
            # Skip receipts with no OCR text or no gt_parse fields
            if not text or not flat:
                skip_count += 1
                continue
            ocr_texts.append(text)
            normalized.append(flat)

        print(f"    Skipped {skip_count} receipt(s) with empty OCR or annotations")
        print(f"    Working samples: {len(normalized)}")

        # 2c. Build prompt/completion pairs
        pairs = build_prompt_completion_pairs(
            normalized_examples=normalized,
            ocr_texts=ocr_texts,
        )

        # 2d. Save to JSONL
        out_path = str(Path(args.out_dir) / f"{split}.jsonl")
        save_processed(pairs, out_path=out_path)

    print(f"\n  All done. Cleaned data in {args.out_dir}/")


if __name__ == "__main__":
    main()

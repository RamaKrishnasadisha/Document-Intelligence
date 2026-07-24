#!/usr/bin/env python
"""
CLI entry point for single-sample interactive inference and batch inference.

Usage::

    # Single-sample: run with OCR text provided inline
    python scripts/run_inference.py --zeroshot --ocr-text "Nasi Goreng 15000"

    # Single-sample: load from a CORD JSON file
    python scripts/run_inference.py --zeroshot --input-file data/raw/cord/test/1.json

    # Batch inference: run on all test samples, show repair stats
    python scripts/run_inference.py --zeroshot --batch --split test

    # Use a trained LoRA checkpoint
    python scripts/run_inference.py \\
        --checkpoint experiments/run-123/checkpoint-500 \\
        --ocr-text "Nasi Goreng 15000"

Output: the model's predicted JSON and post-processing statistics.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference on one or more receipts."
    )

    # Mode
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--batch",
        action="store_true",
        help="Batch mode: process all samples from a dataset split.",
    )

    # Model
    model_group = parser.add_argument_group("Model")
    model_group.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to LoRA adapter checkpoint.",
    )
    model_group.add_argument(
        "--zeroshot",
        action="store_true",
        help="Use base model without LoRA.",
    )

    # Input
    input_group = parser.add_argument_group("Input")
    input_group.add_argument(
        "--ocr-text",
        type=str,
        default=None,
        help="Raw OCR text to process (inline, single-sample mode).",
    )
    input_group.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Path to a CORD JSON file (single-sample) or JSONL (batch).",
    )
    input_group.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to process in batch mode (test, dev).",
    )

    # Config
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for padded generation (default: 4).",
    )

    return parser.parse_args()


# ===========================================================================
# Input helpers
# ===========================================================================


def _get_ocr_text(args) -> str:
    """Extract OCR text from args (inline, file, or prompt)."""
    if args.ocr_text:
        return args.ocr_text
    if args.input_file:
        from src.data.clean import extract_ocr_text
        input_path = Path(args.input_file)
        if not input_path.exists():
            print(f"File not found: {input_path}", file=sys.stderr)
            sys.exit(1)
        with open(input_path, encoding="utf-8") as f:
            raw = json.load(f)
        return extract_ocr_text(raw)
    # Interactive prompt
    print("Enter OCR text (Ctrl+Z then Enter to finish):")
    lines = []
    try:
        while True:
            line = input()
            lines.append(line)
    except EOFError:
        pass
    return "\n".join(lines)


def _get_batch_ocr_texts(args) -> List[str]:
    """Load OCR texts for batch mode from a processed JSONL split."""
    from src.data.clean import load_processed

    data_dir = "data/processed"
    split = args.split
    data_path = Path(data_dir) / f"{split}.jsonl"

    if not data_path.exists():
        print(f"Processed data not found at {data_path}", file=sys.stderr)
        print("Run `python scripts/run_clean.py` first.", file=sys.stderr)
        sys.exit(1)

    pairs = load_processed(str(data_path))
    print(f"Loaded {len(pairs)} samples from {split} split")
    return [p["ocr_text"] for p in pairs]


# ===========================================================================
# Main
# ===========================================================================


def main() -> None:
    args = parse_args()

    if not args.zeroshot and args.checkpoint is None:
        print("ERROR: Provide --checkpoint or --zeroshot", file=sys.stderr)
        sys.exit(1)

    # ---- Load config ----
    import yaml
    from src.models.lora_config import build_lora_config

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        cfg = build_lora_config(yaml.safe_load(f))

    # ---- Load model ----
    from src.models.load_model import load_base_model, load_adapter_checkpoint

    print(f"Loading model: {cfg.model_id}")
    model, tokenizer = load_base_model(cfg.model_id, quantise=True)

    if args.checkpoint:
        print(f"  Loading adapter from {args.checkpoint}")
        model = load_adapter_checkpoint(model, args.checkpoint)

    # ---- Batch mode ----
    if args.batch:
        from src.inference.pipeline import batch_predict
        from src.data.clean import get_schema_keys

        ocr_texts = _get_batch_ocr_texts(args)
        schema_keys = get_schema_keys()

        print(f"\nRunning batch inference (batch_size={args.batch_size}) ...")
        result = batch_predict(
            model=model,
            tokenizer=tokenizer,
            ocr_texts=ocr_texts,
            schema_keys=schema_keys,
            batch_size=args.batch_size,
        )

        # Print detailed repair stats
        print("\n" + "=" * 58)
        print("  REPAIR STATISTICS (Reliability Signal)")
        print("=" * 58)
        stats = result.repair_stats
        print(f"  Total samples:               {stats.total}")
        print(f"  Parsed first try:            {stats.parsed_first_try} "
              f"({stats.pre_repair_rate:.1%})")
        print(f"  Repaired:                    {stats.repaired} "
              f"({stats.repair_rate:.1%})")
        print(f"  Failed (even after repair):  {stats.failed} "
              f"({stats.failure_rate:.1%})")
        print(f"  Total parse rate:            {stats.total_parse_rate:.1%}")
        print(f"  Repair effectiveness:        {stats.repair_of_attempted:.1%} "
              f"of failed-first-attempt recovered")
        print("=" * 58)

        # Print system metrics
        from src.eval.metrics import format_latency_report
        print(f"\n{format_latency_report(result.system_metrics)}")
        return

    # ---- Single-sample mode ----
    from src.inference.postprocess import postprocess_single

    ocr_text = _get_ocr_text(args)
    if not ocr_text:
        print("ERROR: No OCR text provided", file=sys.stderr)
        sys.exit(1)

    from src.inference.generate import run_inference

    print("\nGenerating ...")
    raw = run_inference(model, tokenizer, ocr_text)

    print("\n--- RAW OUTPUT ---")
    print(raw)
    print("--- END RAW ---\n")

    # Post-process with repair tracking
    from src.data.clean import get_schema_keys
    schema_keys = get_schema_keys()

    pred, stats = postprocess_single(raw, schema_keys)

    print("--- POST-PROCESSING ---")
    print(f"  Parsed first try:  {stats.parsed_first_try}")
    print(f"  Repaired:          {stats.repaired}")
    print(f"  Failed:            {stats.failed}")

    if pred is not None:
        print("\n--- PREDICTED JSON (flattened) ---")
        print(json.dumps(pred, indent=2, ensure_ascii=False))
    else:
        print("\nFAILED to parse model output as JSON.")
        sys.exit(1)


if __name__ == "__main__":
    main()

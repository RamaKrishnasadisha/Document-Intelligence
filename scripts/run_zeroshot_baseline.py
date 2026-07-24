#!/usr/bin/env python
"""
Zero-shot baseline evaluation.

Load Qwen2.5-1.5B-Instruct (no LoRA, 4-bit NF4) and evaluate it on the CORD
test set using the same prompt template as training.

Usage::

    # Full evaluation with W&B logging
    python scripts/run_zeroshot_baseline.py

    # Local only (no W&B)
    python scripts/run_zeroshot_baseline.py --no-wandb

    # Use a different config
    python scripts/run_zeroshot_baseline.py --config configs/default.yaml

This script:
  1. Loads the base model in 4-bit NF4 (same config as fine-tuned runs).
  2. Uses ``prompt_templates.build_prompt()`` — the **same** function used
     to generate training data (critical for prompt identity).
  3. Runs greedy-decoding inference on the test split.
  4. Post-processes outputs (parse → repair → normalise).
  5. Computes Exact Match, per-field F1, and schema-validity.
  6. Saves results to ``results/zeroshot/``.
  7. Optionally logs to W&B as a separately tagged ``zeroshot`` run.

Why a separate run (not a column in the LoRA run)?
---------------------------------------------------
The zero-shot baseline is a **different experiment** from the LoRA fine-tuned
model. It shares the same prompt template and metrics but has:
- No training phase
- Different config parameters (no LoRA, no training loop)
- Different run metadata

Having it as a separate W&B run with the ``zeroshot`` tag makes comparison
clean in W&B's Compare interface: we compare two *runs*, not two columns
within a run.
"""

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot baseline evaluation on CORD.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Skip W&B logging (save results locally only).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to evaluate on (default: test).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed",
        help="Directory containing processed JSONL files.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory for saving evaluation results.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ---- Load config ----
    import yaml
    from src.models.lora_config import build_lora_config

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path, "r") as f:
        raw_cfg = yaml.safe_load(f)

    cfg = build_lora_config(raw_cfg)

    # ---- Run evaluation ----
    from src.eval.evaluate import run_evaluation

    print("=" * 60)
    print("  ZERO-SHOT BASELINE EVALUATION")
    print(f"  Model: {cfg.model_id}")
    print(f"  Split: {args.split}")
    print("=" * 60)

    metrics = run_evaluation(
        cfg=cfg,
        checkpoint_path=None,
        split=args.split,
        zeroshot=True,
        log_wandb=not args.no_wandb,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
    )

    # ---- Summary ----
    print(f"\n  Zero-shot baseline complete.")
    print(f"  Results saved to {Path(args.results_dir) / 'zeroshot'}/")


if __name__ == "__main__":
    main()

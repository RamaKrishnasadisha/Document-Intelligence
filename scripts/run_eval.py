#!/usr/bin/env python
"""
CLI entry point for evaluation.

Usage::

    # Evaluate a LoRA checkpoint
    python scripts/run_eval.py --checkpoint experiments/run-123/checkpoint-500

    # Zero-shot baseline (delegates to run_zeroshot_baseline.py)
    python scripts/run_eval.py --zeroshot
"""

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate model on CORD test set.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to LoRA adapter checkpoint.",
    )
    parser.add_argument(
        "--zeroshot",
        action="store_true",
        help="Evaluate base model without LoRA (zero-shot baseline).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to evaluate on (test, dev).",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Skip W&B logging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.zeroshot and args.checkpoint is None:
        print("ERROR: Provide --checkpoint or --zeroshot")
        sys.exit(1)

    if args.zeroshot:
        # Delegate to the dedicated zero-shot script
        from scripts.run_zeroshot_baseline import main as zeroshot_main
        zeroshot_main()
        return

    # Loaded config
    import yaml
    from src.models.lora_config import build_lora_config
    from src.eval.evaluate import run_evaluation

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path) as f:
        cfg = build_lora_config(yaml.safe_load(f))

    print(f"Evaluating checkpoint: {args.checkpoint}")
    metrics = run_evaluation(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        split=args.split,
        zeroshot=False,
        log_wandb=not args.no_wandb,
    )
    print(f"\nEvaluation complete. EM={metrics.get('exact_match', 0):.4f}")


if __name__ == "__main__":
    main()

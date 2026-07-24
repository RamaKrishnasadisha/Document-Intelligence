#!/usr/bin/env python
"""
CLI entry point for LoRA fine-tuning.

Usage::

    # Basic training
    python scripts/run_train.py --config configs/default.yaml

    # Resume from a checkpoint
    python scripts/run_train.py --config configs/default.yaml --resume experiments/run-name/checkpoint-500

    # Override config from command line
    python scripts/run_train.py --config configs/default.yaml --override lr=5e-4 --override r=32
"""

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LoRA fine-tuning.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a PEFT checkpoint directory to resume from.",
    )
    parser.add_argument(
        "--override",
        type=str,
        action="append",
        default=[],
        help="Override a config key (format: key=value), e.g. --override r=32 --override lr=5e-4",
    )
    return parser.parse_args()


def _apply_overrides(raw_cfg: dict, overrides: list[str]) -> dict:
    """Apply command-line overrides to the config dictionary."""
    import ast

    for override in overrides:
        if "=" not in override:
            print(f"WARNING: Invalid override '{override}' (expected key=value). Skipping.")
            continue
        key, str_value = override.split("=", 1)
        key = key.strip()
        str_value = str_value.strip()

        # Try to interpret the value as a Python literal (int, float, bool, list, None)
        try:
            value = ast.literal_eval(str_value)
        except (ValueError, SyntaxError):
            value = str_value  # Fall back to string

        raw_cfg[key] = value
        print(f"  Override: {key} = {value} (type={type(value).__name__})")

    return raw_cfg


def main() -> None:
    args = parse_args()

    import yaml
    from src.models.lora_config import build_lora_config
    from src.train.train import run_training

    # ---- Load config ----
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path, "r") as f:
        raw_cfg = yaml.safe_load(f)

    # Apply CLI overrides
    if args.override:
        print(f"Applying {len(args.override)} config override(s):")
        raw_cfg = _apply_overrides(raw_cfg, args.override)

    cfg = build_lora_config(raw_cfg)

    # ---- Run training ----
    run_training(
        cfg=cfg,
        resume_from_checkpoint=args.resume,
    )


if __name__ == "__main__":
    main()

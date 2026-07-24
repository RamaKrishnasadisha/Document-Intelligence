#!/usr/bin/env python
"""
Generate a side-by-side comparison table: zero-shot baseline vs. LoRA fine-tuned.

This script can either:
  - Run both evaluations from scratch (``--run``, requires GPU), or
  - Combine existing results from ``results/zeroshot/`` and a LoRA checkpoint.

Usage::

    # Combine existing results (fast, no GPU needed)
    python scripts/run_comparison.py --lora-checkpoint experiments/run-name/final --no-run

    # Run both evaluations (requires GPU + trained checkpoint)
    python scripts/run_comparison.py --lora-checkpoint experiments/run-name/final --run

Output: ``reports/comparison_YYYYMMDD.md`` — a Markdown table with deltas.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RESULTS_BASE = "results"
REPORTS_DIR = "reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot vs LoRA comparison report.",
    )
    parser.add_argument(
        "--lora-checkpoint",
        type=str,
        required=True,
        help="Path to the trained LoRA checkpoint to evaluate.",
    )
    parser.add_argument(
        "--zeroshot-results",
        type=str,
        default=None,
        help="Path to existing zero-shot results (eval_summary.json). "
             "If not provided, looks in results/zeroshot/.",
    )
    parser.add_argument(
        "--lora-results",
        type=str,
        default=None,
        help="Path to existing LoRA results (eval_summary.json). "
             "If not provided, runs or loads from results/<run_name>/.",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually run the evaluations (requires GPU). "
             "If False, only combines existing result files.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Config for evaluations (model_id, batch size, etc.).",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Skip W&B logging during evaluation runs.",
    )
    return parser.parse_args()


# ===========================================================================
# Load existing results
# ===========================================================================


def load_results(path: str) -> Optional[Dict[str, Any]]:
    """Load an ``eval_summary.json`` file, return None if missing."""
    p = Path(path)
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


# ===========================================================================
# Run an evaluation
# ===========================================================================


def run_eval(
    config_path: str,
    checkpoint: Optional[str],
    zeroshot: bool,
    no_wandb: bool,
) -> Dict[str, Any]:
    """
    Execute evaluation via ``run_evaluation()`` and return the full report.

    Parameters
    ----------
    config_path : str
        YAML config file path.
    checkpoint : str or None
        LoRA checkpoint path (ignored if zeroshot=True).
    zeroshot : bool
        Run zero-shot baseline.
    no_wandb : bool
        Skip W&B logging.

    Returns
    -------
    Dict[str, Any]
        The full report dict as saved to ``eval_summary.json``.
    """
    import yaml
    from src.eval.evaluate import run_evaluation
    from src.models.lora_config import build_lora_config

    with open(config_path) as f:
        cfg = build_lora_config(yaml.safe_load(f))

    # run_evaluation returns a flat metrics dict. We also need the full report.
    # To get the full report, we call run_evaluation and then load the report file.
    metrics = run_evaluation(
        cfg=cfg,
        checkpoint_path=checkpoint,
        split="test",
        zeroshot=zeroshot,
        log_wandb=not no_wandb,
    )
    # Find the report file from the run tag
    tag = "zeroshot" if zeroshot else Path(checkpoint).parent.name if checkpoint else "lora"
    report_path = Path(RESULTS_BASE) / tag / "eval_summary.json"
    if report_path.exists():
        with open(report_path) as f:
            return json.load(f)
    return {"metrics": metrics, "error": "report file not found after evaluation"}


# ===========================================================================
# Build comparison table
# ===========================================================================


def _get(report: Dict[str, Any], *keys: str, default: Any = 0.0) -> Any:
    """Safely navigate nested report dict."""
    d = report
    for k in keys:
        if isinstance(d, dict):
            d = d.get(k, {})
        else:
            return default
    return d if d is not None else default


def _delta(zeroshot: float, lora: float) -> str:
    """Format the delta between two values."""
    diff = lora - zeroshot
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.4f}"


def _compute_deltas(
    zs_report: Dict[str, Any],
    lora_report: Dict[str, Any],
) -> List[Tuple[str, float, float, str]]:
    """
    Compute a list of (metric_name, zero_shot_value, lora_value, delta_str).

    Returns
    -------
    List[Tuple[str, float, float, str]]
    """
    rows: List[Tuple[str, float, float, str]] = []
    zs_metrics = _get(zs_report, "metrics", default={})
    lora_metrics = _get(lora_report, "metrics", default={})

    # Primary metrics
    primary_keys = [
        ("exact_match", "Exact Match"),
        ("field_f1", "Per-field F1"),
        ("field_precision", "  Precision"),
        ("field_recall", "  Recall"),
        ("schema_validity", "Schema Validity"),
    ]
    for key, label in primary_keys:
        zs_val = zs_metrics.get(key, 0.0)
        lora_val = lora_metrics.get(key, 0.0)
        rows.append((label, zs_val, lora_val, _delta(zs_val, lora_val)))

    # Parse rates
    zs_parse = _get(zs_report, "parse_rates", default={})
    lora_parse = _get(lora_report, "parse_rates", default={})
    parse_keys = [
        ("pre_repair_rate", "Parse: pre-repair rate"),
        ("post_repair_rate", "Parse: post-repair rate"),
        ("total_parse_rate", "Parse: total success rate"),
        ("total_failure_rate", "Parse: failed rate"),
    ]
    for key, label in parse_keys:
        zs_val = zs_parse.get(key, 0.0)
        lora_val = lora_parse.get(key, 0.0)
        rows.append((label, zs_val, lora_val, _delta(zs_val, lora_val)))

    # Category breakdown
    zs_cats = {
        c["name"]: c for c in _get(zs_report, "per_category_f1", default={}).values()
    }
    # Might be dict or list depending on format
    if isinstance(_get(zs_report, "per_category_f1", default={}), dict):
        zs_cats = _get(zs_report, "per_category_f1", default={})
    else:
        zs_cats = {c.get("name", k): c for k, c in enumerate(_get(zs_report, "per_category_f1", default=[]))}

    lora_cats_raw = _get(lora_report, "per_category_f1", default={})
    if isinstance(lora_cats_raw, dict):
        lora_cats = lora_cats_raw
    else:
        lora_cats = {c.get("name", k): c for k, c in enumerate(lora_cats_raw)}

    all_cats = sorted(set(list(zs_cats.keys()) + list(lora_cats.keys())))
    for cat in all_cats:
        zs_f1 = zs_cats.get(cat, {}).get("f1", 0.0)
        lora_f1 = lora_cats.get(cat, {}).get("f1", 0.0)
        if isinstance(zs_f1, dict):
            zs_f1 = zs_f1.get("f1", 0.0)
        if isinstance(lora_f1, dict):
            lora_f1 = lora_f1.get("f1", 0.0)
        rows.append((f"  [{cat}] F1", float(zs_f1), float(lora_f1), _delta(float(zs_f1), float(lora_f1))))

    # System metrics
    zs_sys = _get(zs_report, "system_metrics", default={})
    lora_sys = _get(lora_report, "system_metrics", default={})
    sys_keys = [
        ("throughput_samples_per_sec", "Throughput (samples/sec)"),
        ("gpu_peak_memory_mb", "GPU Peak Memory (MB)"),
    ]
    for key, label in sys_keys:
        zs_val = zs_sys.get(key, 0.0)
        lora_val = lora_sys.get(key, 0.0)
        rows.append((label, zs_val, lora_val, _delta(zs_val, lora_val)))

    # Latency
    zs_lat = _get(zs_sys, "latency", default={})
    lora_lat = _get(lora_sys, "latency", default={})
    lat_keys = [
        ("mean_ms", "Latency mean (ms)"),
        ("median_ms", "Latency median (ms)"),
        ("p95_ms", "Latency P95 (ms)"),
    ]
    for key, label in lat_keys:
        zs_val = zs_lat.get(key, 0.0)
        lora_val = lora_lat.get(key, 0.0)
        rows.append((label, zs_val, lora_val, _delta(zs_val, lora_val)))

    return rows


def _format_percent(val: float) -> str:
    """Format a probability as percentage string."""
    if val < 1.0 and val > -1.0:
        return f"{val*100:>6.1f}%"
    return f"{val:>8.2f}"


def _generate_markdown_table(
    zs_report: Dict[str, Any],
    lora_report: Dict[str, Any],
    lora_checkpoint: str,
) -> str:
    """Create a Markdown comparison table."""
    rows = _compute_deltas(zs_report, lora_report)

    lines: List[str] = []
    lines.append(f"# PEFTDocIntel: Zero-Shot vs LoRA Comparison")
    lines.append("")
    lines.append(f"- **Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- **Model**: {_get(zs_report, 'config', 'model_id', default='Qwen2.5-1.5B-Instruct')}")
    lines.append(f"- **Dataset**: CORD (test split)")
    lines.append(f"- **LoRA checkpoint**: `{lora_checkpoint}`")
    lines.append(f"- **Prompt version**: {_get(zs_report, 'config', 'prompt_version', default='?')}")
    lines.append(f"- **Prompt hash**: `{_get(zs_report, 'config', 'prompt_hash', default='?')[:12]}…`")
    lines.append("")

    # Config comparison
    lines.append("## Config Comparison")
    lines.append("")
    lines.append("| Parameter | Zero-Shot | LoRA |")
    lines.append("|-----------|-----------|------|")
    for param in ["model_id", "prompt_version"]:
        zs_val = _get(zs_report, "config", param, default="?")
        lora_val = _get(lora_report, "config", param, default="?")
        lines.append(f"| {param} | {zs_val} | {lora_val} |")
    lines.append("")

    # Metrics table
    lines.append("## Metrics Comparison")
    lines.append("")
    lines.append("| Metric | Zero-Shot | LoRA | Δ |")
    lines.append("|--------|-----------|------|---|")

    for label, zs_val, lora_val, delta_str in rows:
        # Format values appropriately
        if "%" in delta_str or any(kw in label.lower() for kw in ["rate", "f1", "precision", "recall", "validity", "match"]):
            zs_fmt = _format_percent(zs_val)
            lora_fmt = _format_percent(lora_val)
        else:
            zs_fmt = f"{zs_val:>8.2f}"
            lora_fmt = f"{lora_val:>8.2f}"
        lines.append(f"| {label} | {zs_fmt} | {lora_fmt} | {delta_str} |")

    lines.append("")
    lines.append("---")
    lines.append("*Generated by `scripts/run_comparison.py`*")
    lines.append("")

    return "\n".join(lines)


# ===========================================================================
# Main
# ===========================================================================


def main() -> None:
    args = parse_args()
    reports_dir = Path(REPORTS_DIR)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # ---- Locate or run zero-shot baseline ----
    zeroshot_results_path = args.zeroshot_results or str(Path(RESULTS_BASE) / "zeroshot" / "eval_summary.json")
    zs_report = load_results(zeroshot_results_path)

    if zs_report is None and args.run:
        print("Zero-shot results not found — running evaluation ...")
        zs_report = run_eval(args.config, None, zeroshot=True, no_wandb=args.no_wandb)
        # Save for future runs
        out = Path(RESULTS_BASE) / "zeroshot" / "eval_summary.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(zs_report, f, indent=2)
    elif zs_report is None:
        print(f"Zero-shot results not found at {zeroshot_results_path}")
        print("  Either run the zero-shot baseline first:")
        print("    python scripts/run_zeroshot_baseline.py")
        print("  Or pass --run to run all evaluations here.")
        sys.exit(1)

    # ---- Locate or run LoRA evaluation ----
    lora_checkpoint = args.lora_checkpoint
    lora_results_path = args.lora_results or str(Path(RESULTS_BASE) / Path(lora_checkpoint).parent.name / "eval_summary.json")
    lora_report = load_results(lora_results_path)

    if lora_report is None and args.run:
        print("LoRA results not found — running evaluation ...")
        lora_report = run_eval(args.config, lora_checkpoint, zeroshot=False, no_wandb=args.no_wandb)
    elif lora_report is None:
        print(f"LoRA results not found at {lora_results_path}")
        print("  Either evaluate the checkpoint first:")
        print(f"    python scripts/run_eval.py --checkpoint {lora_checkpoint}")
        print("  Or pass --run to run both evaluations here.")
        sys.exit(1)

    # ---- Generate comparison ----
    print(f"\nZero-shot samples: {_get(zs_report, 'num_samples', default=0)}")
    print(f"LoRA samples:      {_get(lora_report, 'num_samples', default=0)}")

    zs_em = _get(zs_report, "metrics", "exact_match", default=0.0) * 100
    lora_em = _get(lora_report, "metrics", "exact_match", default=0.0) * 100
    print(f"Zero-shot EM:      {zs_em:.1f}%")
    print(f"LoRA EM:           {lora_em:.1f}%")
    print(f"Δ:                 {lora_em - zs_em:+.1f}%")

    # Generate Markdown table
    table = _generate_markdown_table(zs_report, lora_report, lora_checkpoint)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    table_path = reports_dir / f"comparison_{timestamp}.md"
    with open(table_path, "w") as f:
        f.write(table)
    print(f"\nComparison table saved to {table_path}")
    print(table)


if __name__ == "__main__":
    main()

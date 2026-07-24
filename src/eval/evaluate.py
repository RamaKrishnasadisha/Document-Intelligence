"""
Evaluation orchestrator: run inference over a split, compute metrics, log to W&B.

This is the bridge between ``src/inference/generate.py`` and ``src/eval/metrics.py``.

Flow
----
1. Load model (base model only for zero-shot; base + LoRA for checkpoint eval).
2. Load test split from processed JSONL.
3. For each sample: build prompt → generate → post-process (parse + repair + normalise).
4. Compute three metrics + per-field breakdown + system metrics.
5. Save results to ``results/`` (local JSON) and optionally log to W&B.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.data.clean import get_schema_keys, load_processed
from src.data.prompt_templates import PROMPT_HASH, PROMPT_VERSION
from src.eval.metrics import (
    SystemMetricsCollector,
    exact_match,
    field_f1,
    field_f1_by_category,
    field_f1_by_field,
    format_latency_report,
    compute_latency_stats,
    schema_validity,
)
from src.inference.generate import run_batch_inference
from src.inference.postprocess import normalize_fields, parse_json_safe, repair_and_reparse, _flatten_nested_json
from src.models.load_model import load_base_model, load_adapter_checkpoint
from src.models.lora_config import LoRATrainingConfig


def run_evaluation(
    cfg: LoRATrainingConfig,
    checkpoint_path: Optional[str] = None,
    split: str = "test",
    zeroshot: bool = False,
    log_wandb: bool = True,
    data_dir: str = "data/processed",
    results_dir: str = "results",
) -> Dict[str, float]:
    """
    Run evaluation on a dataset split.

    Parameters
    ----------
    cfg : LoRATrainingConfig
        Experiment configuration.
    checkpoint_path : str, optional
        Path to a LoRA adapter checkpoint. Ignored if ``zeroshot=True``.
    split : str
        Dataset split to evaluate on (``"test"``, ``"dev"``).
    zeroshot : bool
        If True, evaluate base model without LoRA adapters.
    log_wandb : bool
        If True, log metrics to W&B as a tagged run.
    data_dir : str
        Directory containing processed JSONL files.
    results_dir : str
        Directory for saving result JSON files.

    Returns
    -------
    Dict[str, float]
        Aggregate metrics plus system-performance numbers.
    """
    # ---- Validate ----
    if not zeroshot and checkpoint_path is None:
        raise ValueError(
            "Either provide a checkpoint_path or set zeroshot=True."
        )

    run_tag = "zeroshot" if zeroshot else Path(checkpoint_path).parent.name
    output_dir = Path(results_dir) / run_tag
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Load model ----
    print(f"Loading model: {cfg.model_id} (zeroshot={zeroshot})")
    model, tokenizer = load_base_model(
        model_id=cfg.model_id,
        quantise=True,
        use_double_quant=True,
        compute_dtype="float16",
    )

    if not zeroshot and checkpoint_path is not None:
        print(f"  Loading LoRA adapter from {checkpoint_path}")
        model = load_adapter_checkpoint(model, checkpoint_path)

    # ---- 2. Load evaluation data ----
    data_path = Path(data_dir) / f"{split}.jsonl"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Evaluation data not found at {data_path}. "
            "Run `python scripts/run_clean.py` first."
        )
    print(f"Loading eval data from {data_path}")
    pairs = load_processed(str(data_path))
    print(f"  {len(pairs)} samples loaded")

    # ---- 3. Run inference with system metrics ----
    print(f"\nRunning inference on {len(pairs)} samples ...")
    print(f"  Batch size: {cfg.per_device_eval_batch_size}")
    ocr_texts = [p["ocr_text"] for p in pairs]

    collector = SystemMetricsCollector()
    collector._snapshot_memory()

    # We instrument run_batch_inference by wrapping per-sample timers.
    # For batch inference we measure total time and compute per-sample average.
    # A single timer around the full run gives us accurate total time.
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    raw_outputs = run_batch_inference(
        model=model,
        tokenizer=tokenizer,
        ocr_texts=ocr_texts,
        batch_size=cfg.per_device_eval_batch_size,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t_start

    # Fill the collector with aggregate timing
    collector.total_inference_time = total_time
    avg_latency_ms = (total_time / max(len(ocr_texts), 1)) * 1000
    collector.sample_latencies = [avg_latency_ms] * len(ocr_texts)
    if torch.cuda.is_available():
        collector.peak_memory_mb = torch.cuda.max_memory_allocated() / 1_000_000
        collector.post_inference_mb = torch.cuda.memory_allocated() / 1_000_000

    system_metrics = collector.compute(num_samples=len(ocr_texts))

    # ---- 4. Post-process ----
    print("\nPost-processing outputs ...")
    predictions: List[Optional[Dict[str, Any]]] = []
    ground_truth_flattened: List[Dict[str, Any]] = []
    postprocess_stats = {"total": 0, "parsed_first_try": 0, "repaired": 0, "failed": 0}
    parse_latencies: List[float] = []

    schema_key_set = get_schema_keys()

    for idx, (pair, raw_text) in enumerate(zip(pairs, raw_outputs)):
        postprocess_stats["total"] += 1
        t_pp = time.perf_counter()

        # --- Ground truth: flatten the completion JSON ---
        try:
            gt_dict = json.loads(pair["completion"])
            gt_flat = _flatten_nested_json(gt_dict)
        except json.JSONDecodeError:
            gt_flat = {}
        ground_truth_flattened.append(gt_flat)

        # --- Prediction: parse → repair → normalise ---
        parsed, ok = parse_json_safe(raw_text)

        if ok:
            postprocess_stats["parsed_first_try"] += 1
        else:
            # Repair attempt
            parsed, ok, was_repaired = repair_and_reparse(raw_text)
            if ok:
                postprocess_stats["repaired"] += 1
            else:
                postprocess_stats["failed"] += 1

        # Normalise to flattened form for metric comparison
        if ok and parsed is not None:
            pred_flat = normalize_fields(parsed, valid_schema_keys=schema_key_set)
        else:
            pred_flat = {}

        predictions.append(pred_flat if ok else None)

        parse_latencies.append((time.perf_counter() - t_pp) * 1000)

        if (idx + 1) % 50 == 0:
            print(f"    Post-processed {idx + 1}/{len(pairs)}")

    # ---- 5. Compute metrics ----
    print("\nComputing metrics ...")

    # Filter out None predictions for field metrics
    valid_predictions: List[Dict[str, Any]] = [
        p if p is not None else {} for p in predictions
    ]

    em = exact_match(valid_predictions, ground_truth_flattened)
    f1_scores = field_f1(valid_predictions, ground_truth_flattened)
    f1_by_cat = field_f1_by_category(valid_predictions, ground_truth_flattened)
    f1_by_field = field_f1_by_field(valid_predictions, ground_truth_flattened)
    sv_score, parse_rates = schema_validity(
        predictions,
        ground_truth_flattened,
        list(schema_key_set),
        postprocess_stats=postprocess_stats,
    )

    metrics: Dict[str, float] = {
        "exact_match": em,
        "field_f1": f1_scores.f1,
        "field_precision": f1_scores.precision,
        "field_recall": f1_scores.recall,
        "schema_validity": sv_score,
        "pre_repair_parse_rate": parse_rates.pre_repair_rate,
        "post_repair_parse_rate": parse_rates.post_repair_rate,
        "total_parse_rate": parse_rates.total_parse_rate,
        "parse_failure_rate": parse_rates.total_failure_rate,
        "num_samples": len(pairs),
        "num_gt_fields": f1_scores.support,
        # System metrics
        "total_inference_time_s": system_metrics.total_inference_time_s,
        "throughput_samples_per_sec": system_metrics.throughput_samples_per_sec,
        "gpu_peak_memory_mb": system_metrics.gpu_peak_memory_mb,
        "gpu_pre_inference_mb": system_metrics.gpu_pre_inference_mb,
        "gpu_post_inference_mb": system_metrics.gpu_post_inference_mb,
    }
    # Add latency stats
    latency_stats = compute_latency_stats(system_metrics.per_sample_latency_ms)
    for k, v in latency_stats.items():
        metrics[f"latency_{k}"] = v

    # ---- Print results ----
    print("\n" + "=" * 58)
    print("  RESULTS")
    print("=" * 58)
    print(f"  Exact Match:              {em:.4f}")
    print(f"  Per-field F1:             {f1_scores.f1:.4f}")
    print(f"  Precision:                {f1_scores.precision:.4f}")
    print(f"  Recall:                   {f1_scores.recall:.4f}")
    print(f"  Schema Validity:          {sv_score:.4f}")
    print(f"  Parse — pre-repair:       {parse_rates.pre_repair_success}/{parse_rates.total} ({parse_rates.pre_repair_rate:.1%})")
    print(f"  Parse — post-repair:      {parse_rates.post_repair_success}/{parse_rates.total} ({parse_rates.post_repair_rate:.1%})")
    print(f"  Parse — failed:           {parse_rates.total_failed}/{parse_rates.total} ({parse_rates.total_failure_rate:.1%})")

    if f1_by_cat:
        print(f"\n  Per-category breakdown:")
        print(f"    {'Category':<20} {'F1':>6} {'Prec':>6} {'Rec':>6} {'Supp':>6}")
        for cat, s in sorted(f1_by_cat.items()):
            print(f"    {cat:<20} {s.f1:>6.3f} {s.precision:>6.3f} {s.recall:>6.3f} {s.support:>6}")

    # Print top-5 best and worst field types
    if f1_by_field:
        sorted_fields = sorted(f1_by_field.items(), key=lambda x: x[1].f1)
        print(f"\n  5 worst field types (by F1):")
        for field_type, s in sorted_fields[:5]:
            print(f"    {field_type:<30} F1={s.f1:.3f}  P={s.precision:.3f}  R={s.recall:.3f}  supp={s.support}")
        print(f"\n  5 best field types (by F1):")
        for field_type, s in sorted_fields[-5:]:
            print(f"    {field_type:<30} F1={s.f1:.3f}  P={s.precision:.3f}  R={s.recall:.3f}  supp={s.support}")

    print(f"\n  System:")
    print(f"    {format_latency_report(system_metrics)}")
    print("=" * 58)

    # ---- 6. Save results ----
    # Helper to serialise FieldF1Scores
    def _serialise_f1(name: str, s) -> dict:
        return {"name": name, "f1": s.f1, "precision": s.precision,
                "recall": s.recall, "support": s.support}

    report = {
        "config": {
            "model_id": cfg.model_id,
            "zeroshot": zeroshot,
            "checkpoint": str(checkpoint_path) if checkpoint_path else None,
            "prompt_version": PROMPT_VERSION,
            "prompt_hash": PROMPT_HASH,
            "split": split,
            "per_device_eval_batch_size": cfg.per_device_eval_batch_size,
        },
        "metrics": metrics,
        "per_category_f1": {
            cat: _serialise_f1(cat, s) for cat, s in sorted(f1_by_cat.items())
        },
        "per_field_type_f1": [
            _serialise_f1(ft, s) for ft, s in sorted(f1_by_field.items())
        ],
        "parse_rates": {
            "total": parse_rates.total,
            "pre_repair_success": parse_rates.pre_repair_success,
            "pre_repair_rate": parse_rates.pre_repair_rate,
            "post_repair_success": parse_rates.post_repair_success,
            "post_repair_rate": parse_rates.post_repair_rate,
            "total_parse_rate": parse_rates.total_parse_rate,
            "total_failed": parse_rates.total_failed,
            "total_failure_rate": parse_rates.total_failure_rate,
        },
        "system_metrics": {
            "total_inference_time_s": system_metrics.total_inference_time_s,
            "throughput_samples_per_sec": system_metrics.throughput_samples_per_sec,
            "gpu_peak_memory_mb": system_metrics.gpu_peak_memory_mb,
            "gpu_pre_inference_mb": system_metrics.gpu_pre_inference_mb,
            "gpu_post_inference_mb": system_metrics.gpu_post_inference_mb,
            "latency": latency_stats,
        },
        "num_samples": len(pairs),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    report_path = output_dir / "eval_summary.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nFull report saved to {report_path}")

    # Per-sample breakdown
    samples_path = output_dir / "per_sample_results.jsonl"
    with open(samples_path, "w", encoding="utf-8") as f:
        for idx, (pair, pred, raw, gt_flat) in enumerate(
            zip(pairs, predictions, raw_outputs, ground_truth_flattened)
        ):
            pred_flat = pred if pred is not None else {}
            sample_em = 1.0 if pred_flat == gt_flat else 0.0
            sample = {
                "idx": idx,
                "ocr_text_preview": pair["ocr_text"][:200],
                "ground_truth_json": pair["completion"],
                "ground_truth_flat": gt_flat,
                "prediction_json": None if pred is None else dict(sorted(pred_flat.items())),
                "prediction_raw": raw_text,
                "is_valid_json": pred is not None,
                "exact_match": sample_em,
            }
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"Per-sample results saved to {samples_path}")

    # ---- 7. Log to W&B (optional) ----
    if log_wandb:
        _log_to_wandb(
            metrics=metrics,
            cfg=cfg,
            run_tag=run_tag,
            zeroshot=zeroshot,
            per_category_f1=f1_by_cat,
            report_path=str(report_path),
        )

    return metrics


def _log_to_wandb(
    metrics: Dict[str, float],
    cfg: LoRATrainingConfig,
    run_tag: str,
    zeroshot: bool,
    per_category_f1: Dict[str, "FieldF1Scores"],  # noqa: F821
    report_path: str,
) -> None:
    """Log evaluation results to a tagged W&B run."""
    try:
        import wandb

        run_name = f"{run_tag}-{time.strftime('%Y%m%d_%H%M%S')}"
        tags = ["zeroshot"] if zeroshot else ["lora"]

        run = wandb.init(
            project=cfg.wandb_project,
            name=run_name,
            tags=tags,
            group="baseline" if zeroshot else "lora",
            config={
                "model_id": cfg.model_id,
                "zeroshot": zeroshot,
                "prompt_version": PROMPT_VERSION,
                "prompt_hash": PROMPT_HASH,
                "split": "test",
                "model_params": {
                    "load_in_4bit": cfg.load_in_4bit,
                    "bnb_4bit_quant_type": cfg.bnb_4bit_quant_type,
                    "bnb_4bit_compute_dtype": cfg.bnb_4bit_compute_dtype,
                },
                "generation": {
                    "max_new_tokens": cfg.max_new_tokens,
                    "do_sample": cfg.do_sample,
                    "num_beams": cfg.num_beams,
                },
            },
        )

        # Log summary metrics
        wandb.log(metrics)

        # Log per-category breakdown
        for cat, scores in per_category_f1.items():
            wandb.log({f"f1_{cat}": scores.f1})

        # Log artifact
        artifact = wandb.Artifact(
            name=f"eval-{run_tag}",
            type="evaluation",
            description=f"Evaluation results for {run_tag}",
        )
        artifact.add_file(report_path)
        run.log_artifact(artifact)

        run.finish()
        print(f"W&B run '{run_name}' complete (tags: {tags})")

    except ImportError:
        print("wandb not installed — skipping W&B logging")
    except Exception as e:
        print(f"W&B logging failed (non-fatal): {e}")

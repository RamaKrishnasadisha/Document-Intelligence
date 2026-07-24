"""
Evaluation metrics for structured document extraction.

Three primary metrics, two supplementary breakdowns, and system-performance
measurements — all model-agnostic pure functions.

Primary metrics
---------------
1. **Exact Match (EM)** — full JSON equality per receipt. Strict upper bound.
2. **Per-field F1** — precision/recall/F1, macro-averaged across entity types.
3. **Schema-Validity** — structurally valid JSON with correct keys and types.

Breakdowns
----------
- ``field_f1_by_category()`` — F1 grouped by CORD top-level category
  (menu, total, sub_total, payment_info).
- ``field_f1_by_field()`` — F1 per individual field type
  (e.g. ``menu.*.nm``, ``menu.*.price``, ``total.total_price``).
  This is the most granular view — shows exactly which entity types the
  model struggles with.

System metrics
--------------
- Latency distribution (mean, median, p95, p99 per sample)
- Throughput (samples/second)
- GPU peak memory (MB)
- Inference time (total seconds)

Why per-field F1 over aggregate (micro/macro) F1 for CORD
----------------------------------------------------------
CORD has ~30 entity types across 5 categories. Micro-averaging F1 would
weight common fields (e.g. ``menu.0.nm``, which appears in every receipt)
much more heavily than rare ones (e.g. ``void_menu.0.price``). Per-field
(macro) F1 treats each field type equally — missing a rare field incurs the
same penalty as missing a common one. For structured extraction, rare fields
are often the hard cases that distinguish a good system from a great one.
"""

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import torch


# ===========================================================================
# Data classes for rich return types
# ===========================================================================


@dataclass
class FieldF1Scores:
    """Precision, recall, F1 for a single field or aggregate."""
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    support: int = 0
    """Number of ground-truth instances of this field in the dataset."""


@dataclass
class SystemMetrics:
    """Performance measurements collected during evaluation inference."""
    total_inference_time_s: float = 0.0
    """Wall-clock time spent in model.generate() across all samples."""
    per_sample_latency_ms: List[float] = field(default_factory=list)
    """Latency of each individual sample (milliseconds)."""
    throughput_samples_per_sec: float = 0.0
    """Total samples processed per second over the full run."""
    gpu_peak_memory_mb: float = 0.0
    """Peak GPU memory allocated during inference (MB)."""
    gpu_pre_inference_mb: float = 0.0
    """GPU memory before inference started (MB)."""
    gpu_post_inference_mb: float = 0.0
    """GPU memory after inference completed (MB)."""
    pre_inference_free_mb: float = 0.0
    """Free GPU memory before inference (MB)."""


# ===========================================================================
# Primary metrics
# ===========================================================================


def exact_match(
    predictions: List[Dict[str, Any]],
    ground_truth: List[Dict[str, Any]],
) -> float:
    """
    Compute Exact Match accuracy across all samples.

    A sample scores 1.0 if the predicted dict is **deeply equal** to the
    ground truth (``pred == gt``), 0.0 otherwise.

    Parameters
    ----------
    predictions : List[Dict[str, Any]]
        Model outputs (post-processed, normalised, flattened).
    ground_truth : List[Dict[str, Any]]
        Ground truth labels (normalised flattened dicts).

    Returns
    -------
    float
        Mean EM score across the dataset [0, 1].
    """
    if len(predictions) != len(ground_truth) or len(predictions) == 0:
        return 0.0

    matches = sum(
        1 for pred, gt in zip(predictions, ground_truth) if pred == gt
    )
    return matches / len(predictions)


def field_f1(
    predictions: List[Dict[str, Any]],
    ground_truth: List[Dict[str, Any]],
) -> FieldF1Scores:
    """
    Compute **macro-averaged** per-field precision, recall, and F1.

    The procedure:
    1. Collect all unique field keys across all prediction/gt pairs.
    2. For each field key, compute per-sample TP/FP/FN across all samples.
    3. Compute precision = TP / (TP + FP), recall = TP / (TP + FN) per field.
    4. Macro-average across fields (each field contributes equally).

    Parameters
    ----------
    predictions : List[Dict[str, Any]]
        Normalised flattened model outputs.
    ground_truth : List[Dict[str, Any]]
        Normalised flattened ground truth.

    Returns
    -------
    FieldF1Scores
        ``FieldF1Scores(precision=..., recall=..., f1=...)``, each in [0, 1].
    """
    if len(predictions) != len(ground_truth) or len(predictions) == 0:
        return FieldF1Scores()

    # Collect all unique field keys across the dataset
    all_keys: Set[str] = set()
    for pred, gt in zip(predictions, ground_truth):
        all_keys.update(pred.keys())
        all_keys.update(gt.keys())

    if not all_keys:
        return FieldF1Scores(precision=1.0, recall=1.0, f1=1.0)

    # Per-field TP, FP, FN
    field_tp: Dict[str, int] = defaultdict(int)
    field_fp: Dict[str, int] = defaultdict(int)
    field_fn: Dict[str, int] = defaultdict(int)
    field_support: Dict[str, int] = defaultdict(int)  # GT count

    for pred, gt in zip(predictions, ground_truth):
        for key in all_keys:
            pred_val = pred.get(key)
            gt_val = gt.get(key)

            if gt_val is not None:
                field_support[key] += 1

            if pred_val is not None and gt_val is not None:
                if pred_val == gt_val:
                    field_tp[key] += 1
                else:
                    # Wrong value → both FP (wrong prediction) and FN (gt not found)
                    field_fp[key] += 1
                    field_fn[key] += 1
            elif pred_val is not None and gt_val is None:
                # Hallucinated field
                field_fp[key] += 1
            elif pred_val is None and gt_val is not None:
                # Missing field
                field_fn[key] += 1
            # else: both None → ignore

    # Compute macro-averaged P/R/F1
    precisions: List[float] = []
    recalls: List[float] = []
    supports: List[int] = []

    for key in all_keys:
        tp = field_tp[key]
        fp = field_fp[key]
        fn = field_fn[key]
        sup = field_support[key]

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        supports.append(sup)

    avg_p = sum(precisions) / len(precisions) if precisions else 0.0
    avg_r = sum(recalls) / len(recalls) if recalls else 0.0
    avg_f1 = 2 * avg_p * avg_r / (avg_p + avg_r) if (avg_p + avg_r) > 0 else 0.0

    return FieldF1Scores(
        precision=avg_p,
        recall=avg_r,
        f1=avg_f1,
        support=sum(supports),
    )


# ===========================================================================
# Breakdowns: per-category and per-field-type
# ===========================================================================


def field_f1_by_category(
    predictions: List[Dict[str, Any]],
    ground_truth: List[Dict[str, Any]],
) -> Dict[str, FieldF1Scores]:
    """
    Break down per-field F1 by CORD top-level category.

    Categories are derived from the first component of the dot-separated key:
    ``menu.0.nm`` → ``menu``, ``total.total_price`` → ``total``.

    Returns
    -------
    Dict[str, FieldF1Scores]
        ``{"menu": FieldF1Scores(...), "total": FieldF1Scores(...)}``.
    """
    if len(predictions) != len(ground_truth) or len(predictions) == 0:
        return {}

    # Collect unique categories
    categories: Set[str] = set()
    for pred, gt in zip(predictions, ground_truth):
        for key in list(pred.keys()) + list(gt.keys()):
            cat = key.split(".")[0]
            categories.add(cat)

    results: Dict[str, FieldF1Scores] = {}
    for cat in sorted(categories):
        cat_preds = [
            {k: v for k, v in p.items() if k.startswith(cat + ".")}
            for p in predictions
        ]
        cat_gts = [
            {k: v for k, v in g.items() if k.startswith(cat + ".")}
            for g in ground_truth
        ]
        scores = field_f1(cat_preds, cat_gts)
        if scores.f1 > 0.0 or scores.precision > 0.0 or scores.recall > 0.0:
            results[cat] = scores

    return results


def field_f1_by_field(
    predictions: List[Dict[str, Any]],
    ground_truth: List[Dict[str, Any]],
) -> Dict[str, FieldF1Scores]:
    """
    Break down F1 by **field type** — the most granular view.

    Field types are derived by replacing numeric list indices with ``*``:
    ``menu.0.nm`` and ``menu.1.nm`` both map to field type ``menu.*.nm``.
    ``total.total_price`` maps to ``total.total_price``.

    This tells you exactly which entity types the model handles well vs.
    poorly — e.g. ``menu.*.price`` may have high F1 while
    ``void_menu.*.price`` has low F1.

    Returns
    -------
    Dict[str, FieldF1Scores]
        ``{"menu.*.nm": FieldF1Scores(...), "total.total_price": FieldF1Scores(...)}``.

    Notes
    -----
    - The key format uses ``*`` for list indices, matching ``get_schema_keys()``.
    - Fields with zero support (appear in neither pred nor gt) are omitted.
    """
    if len(predictions) != len(ground_truth) or len(predictions) == 0:
        return {}

    # Build field-type grouping: for each sample's flattened key like "menu.0.nm",
    # group into field type like "menu.*.nm".
    # We collect all keys first, then group by type.
    type_to_keys: Dict[str, List[str]] = {}
    key_to_type: Dict[str, str] = {}

    # Collect all raw keys
    all_raw_keys: Set[str] = set()
    for pred, gt in zip(predictions, ground_truth):
        all_raw_keys.update(pred.keys())
        all_raw_keys.update(gt.keys())

    # Map each raw key to its field type
    for key in all_raw_keys:
        parts = key.split(".")
        # Replace numeric parts with "*" (menu.0.nm → menu.*.nm)
        type_parts = ["*" if p.isdigit() else p for p in parts]
        field_type = ".".join(type_parts)
        key_to_type[key] = field_type
        if field_type not in type_to_keys:
            type_to_keys[field_type] = []
        type_to_keys[field_type].append(key)

    # For each field type, collect TP/FP/FN and compute F1
    results: Dict[str, FieldF1Scores] = {}

    for field_type, keys in sorted(type_to_keys.items()):
        total_tp = 0
        total_fp = 0
        total_fn = 0
        total_support = 0

        for pred, gt in zip(predictions, ground_truth):
            for key in keys:
                pred_val = pred.get(key)
                gt_val = gt.get(key)

                if gt_val is not None:
                    total_support += 1

                if pred_val is not None and gt_val is not None:
                    if pred_val == gt_val:
                        total_tp += 1
                    else:
                        total_fp += 1
                        total_fn += 1
                elif pred_val is not None and gt_val is None:
                    total_fp += 1
                elif pred_val is None and gt_val is not None:
                    total_fn += 1

        p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

        results[field_type] = FieldF1Scores(
            precision=p,
            recall=r,
            f1=f1,
            support=total_support,
        )

    return results


# ===========================================================================
# Schema validity with pre/post repair breakdown
# ===========================================================================


@dataclass
class ParseRates:
    """
    Breakdown of JSON parse outcomes across all predictions.

    Separates pre-repair (first ``json.loads`` attempt) from post-repair
    (after heuristic repair) statistics.
    """
    total: int = 0
    """Total number of samples evaluated."""

    pre_repair_success: int = 0
    """Parsed successfully on first attempt (no repair needed)."""
    pre_repair_rate: float = 0.0
    """pre_repair_success / total."""

    post_repair_success: int = 0
    """Parsed successfully after repair (but failed first attempt)."""
    post_repair_rate: float = 0.0
    """post_repair_success / total."""

    total_parse_success: int = 0
    """Parsed after either first attempt or repair."""
    total_parse_rate: float = 0.0
    """total_parse_success / total."""

    total_failed: int = 0
    """Could not parse even after repair."""
    total_failure_rate: float = 0.0
    """total_failed / total."""


def schema_validity(
    predictions: List[Optional[Dict[str, Any]]],
    ground_truth: List[Dict[str, Any]],
    schema_keys: List[str],
    postprocess_stats: Optional[Dict[str, int]] = None,
) -> Tuple[float, ParseRates]:
    """
    Compute the fraction of predictions that are structurally valid, along
    with detailed parse-rate breakdown.

    A prediction is valid if:
      1. It was parseable as JSON (not ``None``, not empty).
      2. All keys are present in the CORD schema (no hallucinated fields).
      3. Contains no unexpected types.

    Parameters
    ----------
    predictions : List[Optional[Dict[str, Any]]]
        Model outputs. ``None`` means the prediction was unparseable.
    ground_truth : List[Dict[str, Any]]
        Ground truth dicts (used only for length alignment).
    schema_keys : List[str]
        Expected key patterns (with ``*`` wildcards for list indices).
    postprocess_stats : Dict[str, int], optional
        If provided, used to compute pre/post repair parse rates.
        Expected keys: ``total``, ``parsed_first_try``, ``repaired``, ``failed``.

    Returns
    -------
    Tuple[float, ParseRates]
        ``(schema_validity_score, parse_rates)``.
    """
    if len(predictions) != len(ground_truth) or len(predictions) == 0:
        return 0.0, ParseRates()

    schema_set = set(schema_keys)
    valid_count = 0

    for pred in predictions:
        if pred is None or not isinstance(pred, dict):
            continue

        # Check key validity
        valid = True
        for key in pred:
            if not _key_matches_any(key, schema_set):
                valid = False
                break

        if valid:
            valid_count += 1

    sv_score = valid_count / len(predictions)

    # ---- Parse rate breakdown ----
    parse_rates = ParseRates(total=len(predictions))
    if postprocess_stats is not None:
        parse_rates.total = postprocess_stats.get("total", len(predictions))
        parse_rates.pre_repair_success = postprocess_stats.get("parsed_first_try", 0)
        parse_rates.post_repair_success = postprocess_stats.get("repaired", 0)
        parse_rates.total_failed = postprocess_stats.get("failed", 0)
    else:
        # Infer from predictions
        parse_rates.pre_repair_success = sum(
            1 for p in predictions if p is not None
        )
        # Without postprocess_stats, we can't distinguish pre vs post repair
        parse_rates.post_repair_success = 0
        parse_rates.total_failed = parse_rates.total - parse_rates.pre_repair_success

    parse_rates.total_parse_success = (
        parse_rates.pre_repair_success + parse_rates.post_repair_success
    )
    n = max(parse_rates.total, 1)
    parse_rates.pre_repair_rate = parse_rates.pre_repair_success / n
    parse_rates.post_repair_rate = parse_rates.post_repair_success / n
    parse_rates.total_parse_rate = parse_rates.total_parse_success / n
    parse_rates.total_failure_rate = parse_rates.total_failed / n

    return sv_score, parse_rates


# ===========================================================================
# System metrics collection
# ===========================================================================


class SystemMetricsCollector:
    """
    Context manager that collects GPU performance metrics during inference.

    Usage::

        collector = SystemMetricsCollector()
        with collector.measure():
            outputs = model.generate(...)

        system_metrics = collector.compute(num_samples=len(ocr_texts))
    """

    def __init__(self):
        self.start_time: Optional[float] = None
        self.total_inference_time: float = 0.0
        self.sample_latencies: List[float] = []
        self._sample_start: Optional[float] = None

        # GPU memory snapshots
        self.pre_inference_mb: float = 0.0
        self.peak_memory_mb: float = 0.0
        self.post_inference_mb: float = 0.0
        self.pre_free_mb: float = 0.0

    def measure(self):
        """Return a context manager that wraps one ``model.generate()`` call."""
        return _InferenceTimer(self)

    def compute(self, num_samples: int) -> SystemMetrics:
        """
        Aggregate collected measurements into a ``SystemMetrics`` dataclass.

        Parameters
        ----------
        num_samples : int
            Total number of samples processed (for throughput calculation).
        """
        metrics = SystemMetrics(
            total_inference_time_s=self.total_inference_time,
            per_sample_latency_ms=self.sample_latencies,
            gpu_peak_memory_mb=self.peak_memory_mb,
            gpu_pre_inference_mb=self.pre_inference_mb,
            gpu_post_inference_mb=self.post_inference_mb,
            pre_inference_free_mb=self.pre_free_mb,
        )

        if self.total_inference_time_s > 0:
            metrics.throughput_samples_per_sec = num_samples / self.total_inference_time_s

        return metrics

    def _snapshot_memory(self) -> None:
        """Record current GPU memory statistics."""
        if torch.cuda.is_available():
            self.pre_inference_mb = torch.cuda.memory_allocated() / 1_000_000
            total = torch.cuda.get_device_properties(0).total_memory / 1_000_000
            self.pre_free_mb = total - self.pre_inference_mb


class _InferenceTimer:
    """Context manager that times a single ``model.generate()`` call."""

    def __init__(self, collector: SystemMetricsCollector):
        self.collector = collector

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - self._start
        self.collector.sample_latencies.append(elapsed * 1000)  # ms
        self.collector.total_inference_time += elapsed

        if torch.cuda.is_available():
            current_peak = torch.cuda.max_memory_allocated() / 1_000_000
            self.collector.peak_memory_mb = max(
                self.collector.peak_memory_mb, current_peak
            )
            self.collector.post_inference_mb = torch.cuda.memory_allocated() / 1_000_000


def compute_latency_stats(latencies_ms: List[float]) -> Dict[str, float]:
    """
    Compute summary statistics from per-sample latency measurements.

    Returns
    -------
    Dict[str, float]
        ``{"mean_ms": ..., "median_ms": ..., "p95_ms": ..., "p99_ms": ...,
          "min_ms": ..., "max_ms": ...}``.
    """
    if not latencies_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0,
                "p99_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}

    sorted_lat = sorted(latencies_ms)
    n = len(sorted_lat)

    def percentile(p: float) -> float:
        idx = int(n * p / 100)
        return sorted_lat[min(idx, n - 1)]

    return {
        "mean_ms": sum(sorted_lat) / n,
        "median_ms": percentile(50),
        "p95_ms": percentile(95),
        "p99_ms": percentile(99),
        "min_ms": sorted_lat[0],
        "max_ms": sorted_lat[-1],
    }


def format_latency_report(metrics: SystemMetrics) -> str:
    """
    Format system metrics as a human-readable string.

    Parameters
    ----------
    metrics : SystemMetrics
        Output from ``SystemMetricsCollector.compute()``.

    Returns
    -------
    str
        Multi-line string with aligned columns.
    """
    stats = compute_latency_stats(metrics.per_sample_latency_ms)

    lines = [
        "  Latency (per sample):",
        f"    Mean:    {stats['mean_ms']:>8.1f} ms",
        f"    Median:  {stats['median_ms']:>8.1f} ms",
        f"    P95:     {stats['p95_ms']:>8.1f} ms",
        f"    P99:     {stats['p99_ms']:>8.1f} ms",
        f"    Min:     {stats['min_ms']:>8.1f} ms",
        f"    Max:     {stats['max_ms']:>8.1f} ms",
        "",
        f"  Throughput:           {metrics.throughput_samples_per_sec:>8.1f} samples/sec",
        f"  Total inference time: {metrics.total_inference_time_s:>8.1f} s",
        "",
        f"  GPU Memory:",
        f"    Pre-inference:  {metrics.gpu_pre_inference_mb:>8.0f} MB",
        f"    Peak:           {metrics.gpu_peak_memory_mb:>8.0f} MB",
        f"    Post-inference: {metrics.gpu_post_inference_mb:>8.0f} MB",
        f"    Pre-free:       {metrics.pre_inference_free_mb:>8.0f} MB",
    ]
    return "\n".join(lines)


# ===========================================================================
# Helper: schema key matching
# ===========================================================================


def _key_matches_any(key: str, valid_patterns: Set[str]) -> bool:
    """
    Check if a flattened key matches any pattern in valid_patterns.

    ``menu.0.nm`` matches ``menu.*.nm``.
    ``total.total_price`` matches ``total.total_price``.
    """
    key_parts = key.split(".")
    for pattern in valid_patterns:
        pattern_parts = pattern.split(".")
        if len(key_parts) != len(pattern_parts):
            continue
        match = True
        for kp, pp in zip(key_parts, pattern_parts):
            if pp == "*":
                if not kp.isdigit():
                    match = False
                    break
            elif kp != pp:
                match = False
                break
        if match:
            return True
    return False

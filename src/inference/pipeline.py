"""
High-level orchestration: batch inference + post-processing + system metrics.

Combines ``generate.run_batch_inference()`` and ``postprocess.postprocess_batch()``
with GPU-performance tracking into a single ``batch_predict()`` call.

Typical usage::

    from src.inference.pipeline import batch_predict
    from src.models.load_model import load_base_model
    from src.data.clean import load_processed, get_schema_keys

    model, tokenizer = load_base_model("Qwen/Qwen2.5-1.5B-Instruct")
    pairs = load_processed("data/processed/test.jsonl")
    ocr_texts = [p["ocr_text"] for p in pairs]
    schema_keys = get_schema_keys()

    result = batch_predict(
        model=model,
        tokenizer=tokenizer,
        ocr_texts=ocr_texts,
        schema_keys=schema_keys,
        batch_size=4,
    )

    print(f"Repair rate: {result.repair_stats.repair_rate:.1%}")
    print(f"Throughput:  {result.system_metrics.throughput_samples_per_sec:.1f} samples/sec")
"""

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.eval.metrics import SystemMetrics, compute_latency_stats
from src.inference.generate import run_batch_inference
from src.inference.postprocess import RepairStats, postprocess_batch


# ===========================================================================
# Result dataclass
# ===========================================================================


@dataclass
class BatchPredictionResult:
    """
    Complete output from ``batch_predict()``.

    Attributes
    ----------
    predictions : List[Optional[Dict[str, Any]]]
        One flattened dict per input sample, or ``None`` if the output was
        unparseable even after repair.
    raw_outputs : List[str]
        Raw model output strings (before post-processing).
    repair_stats : RepairStats
        Aggregated repair statistics across all samples.
        Key reliability signal: ``repair_stats.repair_rate`` is the fraction
        of outputs that required heuristic repair.
    system_metrics : SystemMetrics
        GPU performance metrics (latency, throughput, memory).
    num_samples : int
        Number of processed samples (``len(predictions)``).
    """
    predictions: List[Optional[Dict[str, Any]]]
    raw_outputs: List[str]
    repair_stats: RepairStats
    system_metrics: SystemMetrics
    num_samples: int = 0

    def __post_init__(self):
        self.num_samples = len(self.predictions)

    def summary(self) -> str:
        """Return a human-readable one-line summary of the results."""
        n = self.num_samples
        rr = self.repair_stats.repair_rate
        pr = self.repair_stats.total_parse_rate
        tput = self.system_metrics.throughput_samples_per_sec
        p95 = compute_latency_stats(
            self.system_metrics.per_sample_latency_ms
        ).get("p95_ms", 0.0)
        return (
            f"{n} samples | parse rate: {pr:.1%} | "
            f"repair rate: {rr:.1%} | "
            f"throughput: {tput:.1f} samples/sec | "
            f"p95 latency: {p95:.0f} ms"
        )


# ===========================================================================
# Main orchestrator
# ===========================================================================


def batch_predict(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    ocr_texts: List[str],
    schema_keys: Optional[Set[str]] = None,
    gen_config: Optional[Dict[str, Any]] = None,
    batch_size: int = 4,
    verbose: bool = True,
) -> BatchPredictionResult:
    """
    End-to-end prediction: batch inference → post-processing → structured results.

    This is the primary entry point for running inference on a dataset or
    production batch.  It handles:

    1. System metrics collection (GPU memory, latency, throughput).
    2. Left-padded batch generation (via ``run_batch_inference()``).
    3. Post-processing with repair tracking (via ``postprocess_batch()``).

    Parameters
    ----------
    model : PreTrainedModel
        The quantised model, optionally with LoRA adapters loaded.
    tokenizer : PreTrainedTokenizerBase
        Tokenizer with ``pad_token`` set.
    ocr_texts : List[str]
        OCR texts to process (one per receipt).
    schema_keys : Set[str], optional
        Valid schema key patterns (``"menu.*.nm"``, ``"total.total_price"``).
        If provided, hallucinated fields are stripped.
        Get via ``clean.get_schema_keys()``.
    gen_config : Dict[str, Any], optional
        Overrides for generation hyperparameters.
        See ``generate.default_gen_config()``.
    batch_size : int
        Samples per batch.  Default 4 — see the module docstring in
        ``generate.py`` for T4 memory analysis.
    verbose : bool
        If True, print progress updates during inference.

    Returns
    -------
    BatchPredictionResult
        ``result.predictions[i]`` is the structured extraction for sample ``i``
        (as a flattened dict), or ``None`` if the output was unparseable.

    Examples
    --------
    >>> result = batch_predict(model, tokenizer, ocr_texts, batch_size=4)
    >>> result.summary()
    '100 samples | parse rate: 95.0% | repair rate: 12.0% | ...'
    """
    # ---- 1. Snapshot pre-inference GPU state ----
    if verbose:
        print(f"Running batch prediction: {len(ocr_texts)} samples, "
              f"batch_size={batch_size}")

    pre_memory_mb = 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        pre_memory_mb = torch.cuda.memory_allocated() / 1_000_000
        if verbose:
            total_mb = torch.cuda.get_device_properties(0).total_memory / 1_000_000
            print(f"  GPU memory pre-inference: {pre_memory_mb:.0f} MB / "
                  f"{total_mb:.0f} MB")

    # ---- 2. Batch inference ----
    t_start = time.perf_counter()

    raw_outputs = run_batch_inference(
        model=model,
        tokenizer=tokenizer,
        ocr_texts=ocr_texts,
        gen_config=gen_config,
        batch_size=batch_size,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t_start

    # ---- 3. Collect system metrics ----
    avg_latency_ms = (total_time / max(len(ocr_texts), 1)) * 1000
    peak_memory_mb = 0.0
    post_memory_mb = 0.0
    if torch.cuda.is_available():
        peak_memory_mb = torch.cuda.max_memory_allocated() / 1_000_000
        post_memory_mb = torch.cuda.memory_allocated() / 1_000_000

    system_metrics = SystemMetrics(
        total_inference_time_s=total_time,
        per_sample_latency_ms=[avg_latency_ms] * len(ocr_texts),
        throughput_samples_per_sec=len(ocr_texts) / max(total_time, 1e-9),
        gpu_peak_memory_mb=peak_memory_mb,
        gpu_pre_inference_mb=pre_memory_mb,
        gpu_post_inference_mb=post_memory_mb,
    )

    # ---- 4. Post-processing with repair tracking ----
    if verbose:
        print(f"  Post-processing {len(raw_outputs)} outputs ...")

    predictions, repair_stats = postprocess_batch(raw_outputs, schema_keys)

    # ---- 5. Build result ----
    result = BatchPredictionResult(
        predictions=predictions,
        raw_outputs=raw_outputs,
        repair_stats=repair_stats,
        system_metrics=system_metrics,
    )

    if verbose:
        lat = compute_latency_stats(system_metrics.per_sample_latency_ms)
        print(f"  Done — {result.summary()}")
        print(f"  Latency: mean={lat['mean_ms']:.0f} ms, "
              f"p95={lat['p95_ms']:.0f} ms")
        print(f"  Parse — pre-repair: {repair_stats.parsed_first_try}/"
              f"{repair_stats.total} ({repair_stats.pre_repair_rate:.1%}), "
              f"repaired: {repair_stats.repaired}/{repair_stats.total} "
              f"({repair_stats.repair_rate:.1%}), "
              f"failed: {repair_stats.failed}/{repair_stats.total} "
              f"({repair_stats.failure_rate:.1%})")

    return result

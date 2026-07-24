"""
Post-processing of raw model output into structured JSON.

The model generates a raw string that should be JSON but often has minor
defects (trailing commas, unescaped quotes, truncation). This module
implements a recovery pipeline: extract → parse → repair → normalise.

Expected failure modes with Qwen2.5-1.5B zero-shot on CORD
-----------------------------------------------------------
A 1.5B model, even instruction-tuned, struggles with nested JSON schemas
for three specific reasons:

1. **Brace-depth tracking**: CORD's 3-level hierarchy (menu → item → fields)
   requires tracking brace depth across ~30 entities. A 1.5B model's limited
   hidden dimension (1536) means the attention heads have less capacity to
   maintain positional depth information, leading to unbalanced braces.

2. **Key hallucination**: The model may invent field names that look schema-
   like but don't exist in CORD (e.g. ``"tax"`` instead of ``"service_charge"``).
   The ``normalize_fields()`` function filters these out, but they still
   reduce precision.

3. **Value truncation**: Receipts with many menu items push the output beyond
   256 tokens. The model stops generating mid-JSON. ``repair_and_reparse()``
   can fix some truncation (adds missing closing braces) but loses fields.

Repair rate as reliability signal
---------------------------------
The ``RepairStats`` dataclass tracks three outcomes per sample:

  - **parsed_first_try**: JSON was valid on first ``json.loads()``.
  - **repaired**: First parse failed, but heuristic repair succeeded.
  - **failed**: Even repair could not produce valid JSON.

The *repair rate* (``repaired / total``) is NOT a direct quality metric
(repaired JSON can still have wrong field values) but a **reliability
signal**: if 40% of outputs need repair, the generation strategy needs
attention even if field F1 looks OK.  See the module docstring in
``generate.py`` for the full rationale.
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Repair statistics (reliability signal)
# ---------------------------------------------------------------------------


@dataclass
class RepairStats:
    """
    Aggregated post-processing repair statistics for one or more samples.

    Tracks three mutually exclusive outcomes per sample:

    - ``parsed_first_try``: JSON parsed on first ``json.loads()`` attempt.
    - ``repaired``: First attempt failed, but heuristic repair succeeded.
    - ``failed``: Even after repair, the output could not be parsed as JSON.

    Properties provide the rates as fractions of total.
    Use ``merge()`` to combine statistics across batches.
    """

    total: int = 0
    """Number of samples processed."""
    parsed_first_try: int = 0
    """Samples that parsed successfully on first attempt (no repair needed)."""
    repaired: int = 0
    """Samples that failed first parse but were recovered by heuristic repair."""
    failed: int = 0
    """Samples that could not be parsed even after repair."""

    @property
    def pre_repair_rate(self) -> float:
        """Fraction that parsed on first attempt (no repair needed)."""
        return self.parsed_first_try / max(self.total, 1)

    @property
    def repair_rate(self) -> float:
        """Fraction of *total* samples that were repaired successfully.

        This is the primary reliability signal: a high repair rate means
        the model consistently produces near-JSON output that needs fixing.
        """
        return self.repaired / max(self.total, 1)

    @property
    def repair_of_attempted(self) -> float:
        """Of samples that failed first parse, the fraction that were repaired.

        Measures the effectiveness of the repair strategies themselves
        (independent of how many needed repair in the first place).
        """
        attempted = self.total - self.parsed_first_try
        return self.repaired / max(attempted, 1)

    @property
    def total_parse_rate(self) -> float:
        """Fraction of samples that ultimately parsed (first try + repaired)."""
        return (self.parsed_first_try + self.repaired) / max(self.total, 1)

    @property
    def failure_rate(self) -> float:
        """Fraction of samples that could not be parsed even after repair."""
        return self.failed / max(self.total, 1)

    def merge(self, other: "RepairStats") -> "RepairStats":
        """
        Combine two ``RepairStats`` objects (e.g. from successive batches).

        Returns a new ``RepairStats`` with summed counters.  The original
        objects are not modified.
        """
        return RepairStats(
            total=self.total + other.total,
            parsed_first_try=self.parsed_first_try + other.parsed_first_try,
            repaired=self.repaired + other.repaired,
            failed=self.failed + other.failed,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert all fields and computed properties to a flat dict."""
        return {
            "total": self.total,
            "parsed_first_try": self.parsed_first_try,
            "repaired": self.repaired,
            "failed": self.failed,
            "pre_repair_rate": self.pre_repair_rate,
            "repair_rate": self.repair_rate,
            "repair_of_attempted": self.repair_of_attempted,
            "total_parse_rate": self.total_parse_rate,
            "failure_rate": self.failure_rate,
        }


# ---------------------------------------------------------------------------
# Public API: single-sample functions
# ---------------------------------------------------------------------------


def parse_json_safe(raw_text: str) -> Tuple[Optional[Dict[str, Any]], bool]:
    """
    Attempt to parse the raw model output as JSON.

    First extracts the first valid JSON object ``{...}`` from the text (the
    model may generate leading/trailing whitespace, commentary, or newlines).

    Parameters
    ----------
    raw_text : str
        Raw output from ``model.generate()``.

    Returns
    -------
    Tuple[Optional[Dict[str, Any]], bool]
        ``(parsed_dict, success)``. If parsing fails, ``parsed_dict`` is
        ``None`` and ``success`` is ``False``.

    Notes
    -----
    This function does NOT attempt repairs — it only attempts ``json.loads()``
    on the extracted JSON object. For repair, see ``repair_and_reparse()``.
    """
    json_str = extract_json_from_text(raw_text)
    if not json_str:
        return None, False

    try:
        parsed = json.loads(json_str)
        if not isinstance(parsed, dict):
            return None, False
        return parsed, True
    except json.JSONDecodeError:
        return None, False


def repair_and_reparse(malformed: str) -> Tuple[Optional[Dict[str, Any]], bool, bool]:
    """
    Attempt heuristic repairs on malformed JSON and re-parse.

    Repair strategies (applied in order, stopping at first success):
      1. Strip trailing commas before ``]`` and ``}``.
      2. Replace single quotes with double quotes (only where unambiguous).
      3. Try adding missing closing braces.
      4. Try wrapping unquoted keys with double quotes.

    Parameters
    ----------
    malformed : str
        The raw text that failed ``parse_json_safe()``.

    Returns
    -------
    Tuple[Optional[Dict[str, Any]], bool, bool]
        ``(parsed_dict, success, was_repaired)``.
        ``was_repaired=True`` indicates the result came from a repaired input.
    """
    repaired_text = _strip_trailing_commas(malformed)
    parsed, ok = _try_parse(repaired_text)
    if ok:
        return parsed, True, True

    repaired_text = _replace_single_quotes(repaired_text)
    parsed, ok = _try_parse(repaired_text)
    if ok:
        return parsed, True, True

    repaired_text = _close_unbalanced_braces(repaired_text)
    parsed, ok = _try_parse(repaired_text)
    if ok:
        return parsed, True, True

    repaired_text = _wrap_unquoted_keys(repaired_text)
    parsed, ok = _try_parse(repaired_text)
    if ok:
        return parsed, True, True

    return None, False, True


def normalize_fields(
    parsed: Dict[str, Any],
    valid_schema_keys: Optional[set] = None,
) -> Dict[str, Any]:
    """
    Normalise field keys for consistent metric comparison.

    Parameters
    ----------
    parsed : Dict[str, Any]
        The parsed (and repaired) JSON dict from the model. This is the
        **nested** JSON output (e.g. ``{"menu": [{"nm": "..."}]}``), not
        the flattened dot-separated representation.

    Returns
    -------
    Dict[str, Any]
        **Flattened** dict with dot-separated keys, ready for metric
        comparison with ground truth. Hallucinated fields are removed
        if ``valid_schema_keys`` is provided.
    """
    # Flatten the nested dict to dot-separated keys
    flat = _flatten_nested_json(parsed)

    # Filter to only valid schema keys if provided
    if valid_schema_keys is not None:
        flat = {k: v for k, v in flat.items() if _key_matches_schema(k, valid_schema_keys)}

    return flat


# ---------------------------------------------------------------------------
# High-level pipeline: postprocess_single / postprocess_batch
# ---------------------------------------------------------------------------


def postprocess_single(
    raw_text: str,
    schema_keys: Optional[set] = None,
) -> Tuple[Optional[Dict[str, Any]], RepairStats]:
    """
    Full post-processing pipeline for a single raw model output.

    Steps
    -----
    1. Extract the JSON substring via ``extract_json_from_text()``.
    2. Attempt ``parse_json_safe()``.
    3. If that fails, attempt ``repair_and_reparse()`` with all 4 strategies.
    4. ``normalize_fields()`` to flatten and filter to schema keys.

    Parameters
    ----------
    raw_text : str
        Raw output from ``model.generate()``.
    schema_keys : set, optional
        Set of valid schema key patterns (with ``*`` wildcards).  If provided,
        hallucinated fields are stripped during normalisation.  If ``None``,
        all fields are kept.

    Returns
    -------
    Tuple[Optional[Dict[str, Any]], RepairStats]
        ``(flattened_dict or None if unparseable, stats for this sample)``.

        The returned ``RepairStats`` always has ``total=1`` and exactly one
        of ``parsed_first_try``, ``repaired``, or ``failed`` set to 1.
        Use ``merge()`` to aggregate across a batch.
    """
    stats = RepairStats(total=1)

    parsed, ok = parse_json_safe(raw_text)

    if ok:
        stats.parsed_first_try = 1
    else:
        # First parse failed — attempt repair
        parsed, ok, was_repaired = repair_and_reparse(raw_text)
        if ok:
            stats.repaired = 1
        else:
            stats.failed = 1

    if ok and parsed is not None:
        pred = normalize_fields(parsed, valid_schema_keys=schema_keys)
    else:
        pred = None

    return pred, stats


def postprocess_batch(
    raw_outputs: List[str],
    schema_keys: Optional[set] = None,
) -> Tuple[List[Optional[Dict[str, Any]]], RepairStats]:
    """
    Post-process a batch of raw model outputs.

    Runs ``postprocess_single()`` for each output and aggregates repair
    statistics.  This is the standard entry point for evaluation pipelines.

    Parameters
    ----------
    raw_outputs : List[str]
        Raw model outputs from ``run_batch_inference()``.
    schema_keys : set, optional
        Set of valid schema key patterns for normalisation.

    Returns
    -------
    Tuple[List[Optional[Dict[str, Any]]], RepairStats]
        ``(predictions, aggregated_stats)``.
        ``predictions[i]`` is the flattened dict for sample ``i``, or ``None``
        if the output was unparseable even after repair.
        ``aggregated_stats`` has ``total=len(raw_outputs)`` with summed
        counters across all samples.
    """
    predictions: List[Optional[Dict[str, Any]]] = []
    total_stats = RepairStats()

    for raw_text in raw_outputs:
        pred, stats = postprocess_single(raw_text, schema_keys=schema_keys)
        predictions.append(pred)
        total_stats = total_stats.merge(stats)

    return predictions, total_stats


def extract_json_from_text(text: str) -> str:
    """
    Extract the first JSON-like substring ``{...}`` from free-form text.

    Uses brace-depth tracking to find the balanced JSON object. This is
    robust to newlines and whitespace inside the JSON.

    Parameters
    ----------
    text : str
        Raw model output that may contain text surrounding a JSON object.

    Returns
    -------
    str
        The substring starting at the first ``{`` and ending at the matching
        ``}`` (inclusive). Returns an empty string if no balanced JSON
        object is found.
    """
    start = text.find("{")
    if start == -1:
        return ""

    depth = 0
    in_string = False
    escape_next = False

    for i in range(start, len(text)):
        ch = text[i]

        if escape_next:
            escape_next = False
            continue

        if ch == "\\" and in_string:
            escape_next = True
            continue

        if ch == '"' and not escape_next:
            in_string = not in_string
            continue

        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]

    # Unbalanced braces — return empty
    return ""


# ---------------------------------------------------------------------------
# Repair helpers
# ---------------------------------------------------------------------------


def _try_parse(text: str) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Try ``json.loads()`` and return ``(result, success)``."""
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed, True
        return None, False
    except json.JSONDecodeError:
        return None, False


def _strip_trailing_commas(text: str) -> str:
    """Remove trailing commas before ``]`` and ``}``.

    Handles ``{"a": 1,}`` → ``{"a": 1}`` and
    ``[1, 2,]`` → ``[1, 2]``.
    """
    return re.sub(r",\s*([}\]])", r"\1", text)


def _replace_single_quotes(text: str) -> str:
    """Replace single quotes with double quotes where unambiguous.

    Walks character-by-character to avoid replacing apostrophes inside
    double-quoted strings.
    """
    result = []
    in_double = False
    escape = False
    for ch in text:
        if escape:
            result.append(ch)
            escape = False
            continue
        if ch == "\\" and in_double:
            result.append(ch)
            escape = True
            continue
        if ch == '"':
            in_double = not in_double
            result.append(ch)
            continue
        if ch == "'" and not in_double:
            result.append('"')
            continue
        result.append(ch)
    return "".join(result)


def _close_unbalanced_braces(text: str) -> str:
    """Append missing closing braces by counting ``{`` vs ``}``.

    Only appends if there are more opening braces than closing ones.
    """
    opens = text.count("{")
    closes = text.count("}")
    if opens > closes:
        text += "}" * (opens - closes)
    return text


def _wrap_unquoted_keys(text: str) -> str:
    """Wrap unquoted JSON keys with double quotes.

    Matches patterns like ``{key: value}`` → ``{"key": value}``.
    Only replaces keys that are simple identifiers (letters, digits, underscore).
    """
    # Match unquoted keys at the start of a JSON object or after a comma
    return re.sub(
        r"([{,])\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:",
        r'\1"\2":',
        text,
    )


# ---------------------------------------------------------------------------
# Flattening helpers
# ---------------------------------------------------------------------------


def _flatten_nested_json(
    nested: Any,
    parent_key: str = "",
    sep: str = ".",
) -> Dict[str, Any]:
    """
    Recursively flatten a nested JSON structure to dot-separated keys.

    Lists get numeric indices: ``{"menu": [{"nm": "..."}]}`` →
    ``{"menu.0.nm": "..."}``.

    This is the inverse of ``clean.normalize_schema_to_json()`` and produces
    the same format as ``clean.normalize_schema()`` for consistent metric
    comparison.
    """
    items: Dict[str, Any] = {}

    if isinstance(nested, dict):
        for key, value in nested.items():
            new_key = f"{parent_key}{sep}{key}" if parent_key else key
            if isinstance(value, (dict, list)):
                items.update(_flatten_nested_json(value, new_key, sep=sep))
            else:
                items[new_key] = value
    elif isinstance(nested, list):
        for idx, value in enumerate(nested):
            new_key = f"{parent_key}{sep}{idx}" if parent_key else str(idx)
            if isinstance(value, (dict, list)):
                items.update(_flatten_nested_json(value, new_key, sep=sep))
            else:
                items[new_key] = value

    return items


def _key_matches_schema(key: str, valid_keys: set) -> bool:
    """
    Check if a flattened key matches the schema, accounting for list indices.

    ``menu.0.nm`` matches the schema pattern ``menu.*.nm``.
    """
    parts = key.split(".")
    for valid in valid_keys:
        valid_parts = valid.split(".")
        if len(parts) != len(valid_parts):
            continue
        match = True
        for p, vp in zip(parts, valid_parts):
            if vp == "*":
                # Wildcard: matches any numeric index
                if not p.isdigit():
                    match = False
                    break
            elif p != vp:
                match = False
                break
        if match:
            return True
    return False

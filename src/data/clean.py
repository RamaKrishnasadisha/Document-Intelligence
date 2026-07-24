"""
Load raw CORD JSON, normalise schema, build prompt/completion pairs.

This module defines the single deterministic pipeline from raw annotations
to the text pairs consumed by tokenization. Every transformation is explained
inline — there should be no surprises in the data pipeline.

Why the explicit schema matters for CORD's nested structure
-----------------------------------------------------------
CORD's hierarchy (category → sub-category → value) means a single receipt
has ~30+ entity types. Without an explicit schema:
  1. Two researchers would flatten to different key formats.
  2. Metrics would be incomparable.
  3. The model could be trained with different prompts than evaluated with.

We define ``CORD_SCHEMA`` once as a frozen dataclass — it is the single
source of truth for both normalisation and validation.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.data.prompt_templates import build_prompt

# =============================================================================
# 1. Explicit CORD schema definition
# =============================================================================


@dataclass(frozen=True)
class CORDCategory:
    """A CORD top-level category and its allowed sub-fields."""

    name: str
    """Category name, e.g. ``"menu"``, ``"total"``."""

    fields: Tuple[str, ...]
    """Allowed sub-field names for this category, e.g. ``("nm", "cnt", "price")``."""

    is_list: bool = False
    """
    If True, this category contains a list of items (e.g. menu items).
    If False, it is a single dict of fields (e.g. total, sub_total).
    """


# All known CORD categories and their allowed fields.
# This is derived from Park et al. 2019 Table 1 and verified against the
# actual CORD data at https://github.com/clovaai/cord.
CORD_CATEGORIES: Tuple[CORDCategory, ...] = (
    CORDCategory(
        name="menu",
        fields=("nm", "cnt", "unitprice", "price", "sub_nm", "sub_cnt", "sub_unitprice", "sub_price"),
        is_list=True,
    ),
    CORDCategory(
        name="void_menu",
        fields=("nm", "cnt", "unitprice", "price"),
        is_list=True,
    ),
    CORDCategory(
        name="sub_total",
        fields=("subtotal_price", "service_charge", "etc"),
        is_list=False,
    ),
    CORDCategory(
        name="total",
        fields=("total_price", "cash_price", "change_price", "etc"),
        is_list=False,
    ),
    CORDCategory(
        name="payment_info",
        fields=("card_type", "card_number"),
        is_list=False,
    ),
)


def get_schema_keys() -> Set[str]:
    """
    Return the set of all valid flattened keys for the CORD schema.

    For list categories, keys include index placeholders ``menu.*.nm``.
    The ``*`` matches any numeric index (the actual index is filled at
    flattening time). For metrics validation we match against the pattern.

    Returns
    -------
    Set[str]
        All valid flattened key patterns.
    """
    keys: Set[str] = set()
    for cat in CORD_CATEGORIES:
        if cat.is_list:
            for field in cat.fields:
                keys.add(f"{cat.name}.*.{field}")
        else:
            for field in cat.fields:
                keys.add(f"{cat.name}.{field}")
    return keys


# =============================================================================
# 2. Load raw CORD data
# =============================================================================


def load_raw_cord(data_dir: str, split: str = "train") -> List[Dict[str, Any]]:
    """
    Read all raw CORD JSON files for ``split`` into a list of dicts.

    CORD stores each receipt as one JSON file under ``{data_dir}/{split}/``.
    Each file contains OCR output + ground-truth annotations.

    Parameters
    ----------
    data_dir : str
        Path to the extracted CORD directory, e.g. ``data/raw/cord/``.
    split : str
        One of ``"train"``, ``"dev"``, ``"test"``.

    Returns
    -------
    List[Dict[str, Any]]
        List of raw receipt annotations. Each ``gt_parse`` key contains the
        structured annotation; each ``ocr`` key contains the OCR data.
    """
    split_dir = Path(data_dir) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"CORD split directory not found: {split_dir}\n"
            f"Expected path: {data_dir}/{{train,dev,test}}/"
        )

    json_files = sorted(split_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {split_dir}")

    examples: List[Dict[str, Any]] = []
    for path in json_files:
        with open(path, "r", encoding="utf-8") as f:
            example = json.load(f)
        examples.append(example)

    print(f"  Loaded {len(examples)} receipts from '{split}' split")
    return examples


# =============================================================================
# 3. Schema normalisation (flatten CORD hierarchy → dot-separated keys)
# =============================================================================


def normalize_schema(raw_example: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten a raw CORD annotation into a deterministic key-value dictionary.

    The CORD hierarchy is three levels deep (category → sub-category → value).
    This function flattens it to dot-separated keys::

        {"menu.0.nm": "Nasi Goreng", "total.total_price": "15000"}

    The output is the **canonical ground-truth representation** used by
    both training and evaluation — this function MUST be deterministic.

    Parameters
    ----------
    raw_example : Dict[str, Any]
        A single raw CORD annotation as returned by ``load_raw_cord``.
        Expected structure: ``{"gt_parse": {category: ...}, "ocr": ...}``.

    Returns
    -------
    Dict[str, Any]
        Dot-separated flat dictionary containing only values from the
        ``gt_parse`` field that match the known schema.

    Notes
    -----
    - Array indices (menu items) are zero-based integers in the key.
    - Only the ``text`` sub-field of each value is extracted (not
      ``confidence``, ``unit``, etc.).
    - Only categories and fields in ``CORD_CATEGORIES`` are included.
    - Fields not present in the annotation are omitted from the output.
    """
    flat: Dict[str, Any] = {}

    gt_parse = raw_example.get("gt_parse", {})
    if not gt_parse:
        return flat  # Empty annotation — return empty dict

    for cat in CORD_CATEGORIES:
        raw_cat_data = gt_parse.get(cat.name)
        if raw_cat_data is None:
            continue

        if cat.is_list:
            # List category (e.g. menu items)
            if not isinstance(raw_cat_data, list):
                continue  # Malformed — skip
            for idx, item in enumerate(raw_cat_data):
                if not isinstance(item, dict):
                    continue
                for field in cat.fields:
                    value_obj = item.get(field)
                    if value_obj is None:
                        continue
                    text = _extract_text(value_obj)
                    if text is not None:
                        flat[f"{cat.name}.{idx}.{field}"] = text
        else:
            # Dict category (e.g. total, sub_total)
            if not isinstance(raw_cat_data, dict):
                continue
            for field in cat.fields:
                value_obj = raw_cat_data.get(field)
                if value_obj is None:
                    continue
                text = _extract_text(value_obj)
                if text is not None:
                    flat[f"{cat.name}.{field}"] = text

    return flat


def _extract_text(value_obj: Any) -> Optional[str]:
    """
    Extract the ``text`` field from a CORD value object.

    In CORD, each value is a dict::

        {"text": "Nasi Goreng", "confidence": 0.99}

    We only extract ``text`` — metadata like confidence is discarded.

    Parameters
    ----------
    value_obj : Any
        The value object, expected to be a dict with a ``"text"`` key.

    Returns
    -------
    Optional[str]
        The text string, or ``None`` if it's not available.
    """
    if isinstance(value_obj, dict):
        text = value_obj.get("text")
        if text is not None:
            return str(text).strip()
    return None


def normalize_schema_to_json(
    flat: Dict[str, Any],
) -> str:
    """
    Reconstruct a cleaned nested JSON string from a flattened schema dict.

    This is what appears in the **assistant completion** during training.
    The model learns to generate this structure.

    For example::

        {"menu": [{"nm": "Nasi Goreng", "price": "15000"}],
         "total": {"total_price": "50000"}}

    Parameters
    ----------
    flat : Dict[str, Any]
        Output of ``normalize_schema()`` — dot-separated flat keys.

    Returns
    -------
    str
        Compact JSON string of the nested structure.
    """
    nested: Dict[str, Any] = {}

    for dot_key, value in flat.items():
        parts = dot_key.split(".")

        if parts[0] not in nested:
            # Determine if this category is a list by checking the schema
            cat = _get_category(parts[0])
            if cat is not None and cat.is_list:
                nested[parts[0]] = []
            else:
                nested[parts[0]] = {}

        if cat is not None and cat.is_list:
            # Key is like: menu.0.nm → parts = ["menu", "0", "nm"]
            # We need to fill the list at index 1 with a dict of fields
            idx = int(parts[1])
            field = parts[2]
            # Ensure the list is long enough
            while len(nested[parts[0]]) <= idx:
                nested[parts[0]].append({})
            nested[parts[0]][idx][field] = value
        else:
            # Key is like: total.total_price → parts = ["total", "total_price"]
            field = parts[1]
            nested[parts[0]][field] = value

    return json.dumps(nested, ensure_ascii=False, separators=(",", ":"))


def _get_category(name: str) -> Optional[CORDCategory]:
    """Look up a ``CORDCategory`` by its name."""
    for cat in CORD_CATEGORIES:
        if cat.name == name:
            return cat
    return None


# =============================================================================
# 4. OCR text extraction with spatial sorting
# =============================================================================


def extract_ocr_text(raw_example: Dict[str, Any]) -> str:
    """
    Extract spatially-sorted OCR text from a raw CORD example.

    Steps
    -----
    1. Read ``valid_line`` entries from ``ocr`` section.
    2. Sort top-to-bottom (by ``y``), then left-to-right (by ``x``).
    3. Concatenate each line's ``text`` with newlines.

    This ordering MUST be consistent between training and inference — if the
    model is trained on top-to-bottom text but given bottom-to-top at inference,
    the spatial relationships change and extraction quality drops.

    Parameters
    ----------
    raw_example : Dict[str, Any]
        Raw CORD JSON as loaded by ``load_raw_cord()``.

    Returns
    -------
    str
        Single string of OCR text, lines separated by ``\\n``.
        Returns an empty string if no valid lines found.
    """
    ocr = raw_example.get("ocr", {})
    valid_lines = ocr.get("valid_line", [])
    if not valid_lines:
        return ""

    # Sort spatially: primary key = y (top-to-bottom), secondary = x (left-to-right)
    sorted_lines = sorted(
        valid_lines,
        key=lambda line: (line.get("y", 0), line.get("x", 0)),
    )

    texts: List[str] = []
    for line in sorted_lines:
        text = line.get("text", "").strip()
        if text:
            texts.append(text)

    return "\n".join(texts)


# =============================================================================
# 5. Build prompt/completion pairs for training
# =============================================================================


def build_prompt_completion_pairs(
    normalized_examples: List[Dict[str, Any]],
    ocr_texts: List[str],
) -> List[Dict[str, str]]:
    """
    Build a list of ``{"prompt": ..., "completion": ...}`` dicts.

    Each example yields one training sample. The ``prompt`` field contains
    the OCR text (used by ``build_prompt()``) and the ``completion`` is the
    ground-truth JSON string the model must learn to generate.

    Parameters
    ----------
    normalized_examples : List[Dict[str, Any]]
        Output of ``normalize_schema`` applied to each receipt.
    ocr_texts : List[str]
        Corresponding OCR text for each receipt (output of ``extract_ocr_text``).

    Returns
    -------
    List[Dict[str, str]]
        Each entry: ``{"prompt": ..., "completion": ...}``.
        The ``prompt`` is the full prompt text (**not** a chat message list);
        the ``completion`` is the ground-truth JSON.

    Raises
    ------
    ValueError
        If ``normalized_examples`` and ``ocr_texts`` have different lengths.
    """
    if len(normalized_examples) != len(ocr_texts):
        raise ValueError(
            f"Length mismatch: {len(normalized_examples)} examples vs "
            f"{len(ocr_texts)} OCR texts"
        )

    pairs: List[Dict[str, str]] = []
    for flat, ocr_text in zip(normalized_examples, ocr_texts):
        completion = normalize_schema_to_json(flat)
        # The prompt text is a serialised message list — we store the OCR
        # text so the tokenizer (which has access to apply_chat_template)
        # can reconstruct it with correct special tokens.
        pairs.append({
            "ocr_text": ocr_text,
            "completion": completion,
        })

    return pairs


# =============================================================================
# 6. Serialisation helpers
# =============================================================================


def save_processed(pairs: List[Dict[str, str]], out_path: str) -> None:
    """
    Write prompt/completion pairs as JSON Lines (JSONL).

    One object per line, two fields: ``ocr_text`` and ``completion``.

    Parameters
    ----------
    pairs : List[Dict[str, str]]
        Output of ``build_prompt_completion_pairs``.
    out_path : str
        Destination file path (e.g. ``data/processed/train.jsonl``).
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(f"  Saved {len(pairs)} pairs to {out}")


def load_processed(in_path: str) -> List[Dict[str, str]]:
    """
    Read a processed JSONL file back into memory.

    Parameters
    ----------
    in_path : str
        Path to a ``.jsonl`` file previously written by ``save_processed``.

    Returns
    -------
    List[Dict[str, str]]
        List of ``{"ocr_text": ..., "completion": ...}`` dicts.
    """
    pairs: List[Dict[str, str]] = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs

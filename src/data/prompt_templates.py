"""
Single-source prompt template for Qwen2.5-1.5B-Instruct.

**WARNING**: This file is the highest-risk point in the project.
Train-time and inference-time prompt construction MUST use the same
``build_prompt()`` function. See ``test_prompt_templates.py`` for the
identity enforcement test.

Why this matters for Qwen2.5 specifically
-----------------------------------------
Qwen2.5 uses ``<|im_start|>`` / ``<|im_end|>`` special tokens (the "chatml"
pattern). If the prompt prefix differs by even one token between training and
inference, the model's learned conditional distribution over the completion is
invalid — it was trained to complete ``<|im_start|>assistant\n{json}<|im_end|>``
but at inference it sees a slightly different prefix. This is the highest-risk
bug in the project.
"""

from hashlib import sha256
from typing import List, Optional

# ---------------------------------------------------------------------------
# Version constant — bump this when the template changes
# ---------------------------------------------------------------------------

PROMPT_VERSION: str = "v1.0"
"""
Semantic version for the prompt template.

Logged to W&B config for both training and inference runs. If train and
inference have different versions, their comparison is invalid.
"""

PROMPT_HASH: str = ""
"""
SHA-256 of the rendered template (computed at import time).

Set during module initialisation to detect unintended template drift.
"""

# ---------------------------------------------------------------------------
# Schema description — embedded in the system prompt
#
# This description is a human-readable summary of the CORD schema that the
# model uses during zero-shot inference. It must match the training data
# structure. If the schema changes, bump PROMPT_VERSION.
# ---------------------------------------------------------------------------

SYSTEM_PROMPT: str = (
    "You are a precise receipt data extraction assistant. "
    "Extract structured information from the OCR text of a receipt "
    "following the schema exactly. Output ONLY valid JSON."
).strip()

USER_PROMPT_TEMPLATE: str = (
    "Receipt OCR text:\n{ocr_text}\n\n"
    "Extract the fields from this receipt as a JSON object "
    "following this schema:\n{schema}"
).strip()

SCHEMA_DESCRIPTION: str = (
    "The receipt has these categories:\n"
    "- menu: list of menu items ordered. Each item has fields:\n"
    "    nm (name), cnt (quantity), unitprice, price\n"
    "- sub_total: summary before tax. Fields: subtotal_price, service_charge\n"
    "- total: final total. Fields: total_price, cash_price, change_price\n"
    "- payment_info: Fields: card_type, card_number\n"
    "- void_menu: voided menu items (same fields as menu)"
).strip()
"""
Human-readable schema description injected into the user message.

This must reflect the actual CORD structure extracted in ``clean.py``.
If modified, bump ``PROMPT_VERSION``.
"""

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_prompt(
    ocr_text: str,
    schema_description: Optional[str] = None,
) -> List[dict]:
    """
    Build a Qwen2.5 chat-format prompt for receipt extraction.

    Returns two message dicts: system + user. The caller is responsible for
    appending the assistant turn at training time or calling
    ``apply_chat_template(add_generation_prompt=True)`` at inference.

    Parameters
    ----------
    ocr_text : str
        Spatially-sorted OCR text extracted from a receipt. See
        ``clean._sort_ocr_spatially()``.
    schema_description : str, optional
        Schema description for the user message. Defaults to
        ``SCHEMA_DESCRIPTION``.

    Returns
    -------
    List[dict]
        A message list compatible with ``tokenizer.apply_chat_template()``::

            [
                {"role": "system", "content": "You are a precise ..."},
                {"role": "user",
                 "content": "Receipt OCR text:\\n...\\n\\nExtract the fields ..."},
            ]
    """
    schema = schema_description if schema_description is not None else SCHEMA_DESCRIPTION
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(ocr_text=ocr_text, schema=schema)},
    ]


def build_full_training_text(
    ocr_text: str,
    completion_json: str,
    tokenizer: "PreTrainedTokenizerBase",  # noqa: F821 — string annotation
) -> str:
    """
    Build the full string that enters the model during training (prompt + completion).

    This is the string that gets tokenized. The prompt portion will be masked
    (``labels = -100``) and the completion portion contributes to the loss.

    Parameters
    ----------
    ocr_text : str
        Same OCR text passed to ``build_prompt()``.
    completion_json : str
        Ground-truth JSON as a compact string, e.g.
        ``'{"menu": [{"nm": "Nasi Goreng", "price": "15000"}]}'``.
    tokenizer : PreTrainedTokenizerBase
        The Qwen2.5 tokenizer. Used solely to call
        ``apply_chat_template()`` so the special tokens match exactly.

    Returns
    -------
    str
        Full training string with template tokens applied.
        Example structure::

            <|im_start|>system
            You are a precise receipt...
            <|im_end|>
            <|im_start|>user
            Receipt OCR text:
            ...
            <|im_end|>
            <|im_start|>assistant
            {completion_json}<|im_end|>

    Notes
    -----
    **Critical detail for label masking**: The caller should tokenize this
    full string, then also tokenize only the prompt portion (first two turns)
    to determine where to set ``labels = -100``. See ``tokenize.py``.
    """
    messages = build_prompt(ocr_text)
    messages.append({"role": "assistant", "content": completion_json})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        # Do NOT add_generation_prompt — we include the ground-truth completion
    )


def get_schema_description() -> str:
    """Return the current schema description string (for logging / unit tests)."""
    return SCHEMA_DESCRIPTION


# ---------------------------------------------------------------------------
# Module-level initialisation — compute and export the prompt hash
# ---------------------------------------------------------------------------


def _compute_prompt_hash() -> str:
    """Compute a SHA-256 hash of the current template for identity checks."""
    return sha256(
        (PROMPT_VERSION + SYSTEM_PROMPT + USER_PROMPT_TEMPLATE + SCHEMA_DESCRIPTION).encode("utf-8")
    ).hexdigest()


PROMPT_HASH = _compute_prompt_hash()

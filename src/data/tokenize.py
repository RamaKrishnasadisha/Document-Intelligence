"""
Tokenization of prompt/completion pairs into cached HF Datasets.

Tokenization is the last data-preparation step before training. It converts
text pairs to ``input_ids``, ``labels`` (with -100 masking on the prompt),
and ``attention_mask`` tensors.

Why -100 masking? (Crucial for QLoRA)
-------------------------------------
Causal LMs predict the next token given all previous tokens. Without masking,
the model would be penalised for incorrectly "predicting" the prompt tokens —
we only want it to learn to predict the **completion tokens** (the JSON
response). Setting ``labels = -100`` tells ``CrossEntropyLoss(ignore_index=-100)``
to skip those positions entirely.

Why the prompt-length computation must be exact for Qwen2.5
-----------------------------------------------------------
Qwen2.5 uses ``apply_chat_template()`` to insert ``<|im_start|>`` and
``<|im_end|>`` tokens. These are special tokens with dedicated IDs.
If we miscount the prompt length (e.g. by counting characters instead of
tokens), the masking boundary falls in the wrong place and the model learns
to predict part of its own prompt — wasting capacity and biasing evaluation.
"""

import copy
from typing import Any, Callable, Dict, List, Optional, Union

import torch
from transformers import DataCollatorForSeq2Seq, PreTrainedTokenizerBase

from src.data.prompt_templates import build_prompt, build_full_training_text


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def tokenize_with_prompt_masking(
    ocr_text: str,
    completion: str,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 1024,
) -> Dict[str, Any]:
    """
    Tokenize a single prompt/completion pair with -100 label masking.

    This is the core tokenisation function. Every training sample passes
    through this function.

    Parameters
    ----------
    ocr_text : str
        Spatially-sorted OCR text (same as used in ``build_prompt()``).
    completion : str
        Ground-truth JSON string (serialised by ``clean.normalize_schema_to_json()``).
    tokenizer : PreTrainedTokenizerBase
        Qwen2.5 tokenizer loaded via ``AutoTokenizer.from_pretrained``.
        Must have ``pad_token`` set (we set it to ``eos_token``).
    max_length : int
        Maximum total sequence length (prompt + completion). If exceeded,
        the sequence is **truncated from the left** (preserving the completion
        and the end of the prompt, dropping the start of the OCR text).

    Returns
    -------
    Dict[str, Any]
        ``{"input_ids": [...], "labels": [...], "attention_mask": [...]}``.
        ``input_ids`` and ``attention_mask`` are lists of ints.
        ``labels`` is a list of ints where prompt positions are -100.

    Notes
    -----
    Label masking logic:

    1. Build the full training text via ``build_full_training_text()``,
       which calls ``tokenizer.apply_chat_template()``. This produces a
       string with special tokens.

    2. Build the prompt-only text: system + user turns, ending with
       ``<|im_start|>assistant\\n`` (via ``add_generation_prompt=True``).

    3. Tokenize both. The prompt token count is ``len(prompt_tokens)``.

    4. ``labels = full_tokens["input_ids"].copy()`` and
       ``labels[:prompt_len] = -100``.

    We use ``truncation=True`` on the full text only, not the prompt text,
    to ensure the prompt-length computation is always correct.
    """
    # Step 1: Build the full training text with special tokens
    full_text = build_full_training_text(ocr_text, completion, tokenizer)

    # Step 2: Build the prompt-only text (system + user + assistant prefix)
    prompt_messages = build_prompt(ocr_text)
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,  # adds "<|im_start|>assistant\n"
    )

    # Step 3: Tokenize
    full_tokens = tokenizer(
        full_text,
        max_length=max_length,
        truncation=True,
        return_attention_mask=True,
    )

    prompt_tokens = tokenizer(
        prompt_text,
        # Do NOT truncate the prompt text — we need its exact length.
        # If the prompt alone exceeds max_length, something is wrong.
    )

    # Step 4: Determine the masking boundary
    prompt_len = len(prompt_tokens["input_ids"])

    # Step 5: Build labels with -100 masking on prompt tokens
    input_ids = full_tokens["input_ids"]
    labels = copy.deepcopy(input_ids)
    mask_end = min(prompt_len, len(labels))
    labels[:mask_end] = [-100] * mask_end

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": full_tokens["attention_mask"],
    }


def tokenize_dataset(
    pairs: List[Dict[str, str]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 1024,
) -> Dict[str, List]:
    """
    Tokenize a list of prompt/completion pairs with label masking.

    Parameters
    ----------
    pairs : List[Dict[str, str]]
        List of ``{"ocr_text": ..., "completion": ...}`` from ``clean.py``.
    tokenizer : PreTrainedTokenizerBase
        Qwen2.5 tokenizer.
    max_length : int
        Maximum sequence length.

    Returns
    -------
    Dict[str, List]
        Dictionary with keys ``"input_ids"``, ``"labels"``, ``"attention_mask"``.
        Each value is a list of lists (the tokenized tensors for each sample).

    Notes
    -----
    This iterates over all pairs and collects results into flat lists.
    The output can be converted to a ``datasets.Dataset`` for use with
    Hugging Face ``Trainer``.
    """
    input_ids_list: List[List[int]] = []
    labels_list: List[List[int]] = []
    attention_mask_list: List[List[int]] = []

    for idx, pair in enumerate(pairs):
        result = tokenize_with_prompt_masking(
            ocr_text=pair["ocr_text"],
            completion=pair["completion"],
            tokenizer=tokenizer,
            max_length=max_length,
        )
        input_ids_list.append(result["input_ids"])
        labels_list.append(result["labels"])
        attention_mask_list.append(result["attention_mask"])

        if (idx + 1) % 100 == 0:
            print(f"    Tokenised {idx + 1}/{len(pairs)}")

    print(f"  Tokenised {len(pairs)} pairs (max_length={max_length})")
    return {
        "input_ids": input_ids_list,
        "labels": labels_list,
        "attention_mask": attention_mask_list,
    }


def get_collator(tokenizer: PreTrainedTokenizerBase) -> Callable:
    """
    Build a dynamic-padding collator for variable-length batches.

    The returned collator pads each batch to the **longest sequence in that
    batch** (not to ``max_length``), which saves GPU memory.

    Returns
    -------
    Callable
        ``collate_fn(batch: List[Dict]) -> Dict[str, Tensor]`` that returns
        padded ``input_ids``, ``labels``, and ``attention_mask``.
        Labels are padded with ``-100`` (so ignored in loss computation).

    Notes
    -----
    We use ``DataCollatorForSeq2Seq`` from Transformers because:
    - It handles dynamic padding correctly for causal LM labels.
    - It pads labels with -100 (the default ``label_pad_token_id``).
    - It moves to PyTorch tensors automatically.

    For Qwen2.5, we must ensure ``pad_token_id`` is set before calling
    (we set ``tokenizer.pad_token = tokenizer.eos_token`` in
    ``load_model.get_tokenizer()``).
    """
    return DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=None,  # No model needed — we handle label shifting separately
        padding="longest",
        max_length=None,  # Let the collator compute per-batch max
        label_pad_token_id=-100,
        return_tensors="pt",
    )

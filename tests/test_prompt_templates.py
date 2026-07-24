"""
Unit tests for ``src/data/prompt_templates.py``.

**CRITICAL**: Test that the prompt template produces identical output for
the same OCR text whether called from training or inference context.
"""

import pytest


def test_prompt_identity_train_vs_inference() -> None:
    """
    **CRITICAL**: The single-most important test in this project.

    Assert: For the same ``ocr_text`` input, the prompt prefix produced by
    ``build_prompt()`` (inference) is byte-identical to the prompt portion
    produced by ``build_full_training_text()`` (training).

    How:
    - Call ``build_prompt(ocr_text)`` to get the inference prompt.
    - Call ``build_full_training_text(ocr_text, completion)`` and extract
      only the prompt portion (everything before the assistant completion).
    - Compare byte-for-byte.

    If this test fails, the training/inference distribution is shifted and
    all metrics from the run are INVALID.
    """
    ...


def test_prompt_version_bump_changes_hash() -> None:
    """
    Assert: Changing ``PROMPT_VERSION`` in ``prompt_templates.py`` changes
    the ``PROMPT_HASH``. This ensures accidental version bumps don't go
    unnoticed.
    """
    ...


def test_schema_description_is_stable() -> None:
    """
    Assert: The ``SCHEMA_DESCRIPTION`` constant is stable across repeated
    imports (no non-deterministic elements like timestamps or random values).
    """
    ...


def test_build_prompt_returns_correct_structure() -> None:
    """
    Assert: ``build_prompt()`` returns a list of dicts with correct roles:
    ``[{"role": "system", ...}, {"role": "user", ...}]``.
    """
    ...


def test_build_full_training_includes_assistant() -> None:
    """
    Assert: ``build_full_training_text()`` returns a string that, when
    tokenized, includes an assistant turn with the ground-truth completion.
    """
    ...

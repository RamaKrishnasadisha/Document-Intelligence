"""
Unit tests for ``src/eval/metrics.py``.

Covers exact match, per-field F1, schema-validity, and the category breakdown.
Each test uses hand-crafted small dicts so expected values are computed by hand.
"""

import pytest


def test_exact_match_perfect() -> None:
    """
    Assert: When predictions match ground truth exactly for all samples,
    ``exact_match()`` returns 1.0.
    """
    ...


def test_exact_match_none() -> None:
    """
    Assert: When no prediction matches ground truth, ``exact_match()`` returns 0.0.
    """
    ...


def test_field_f1_partial_correct() -> None:
    """
    Assert: When 2 of 3 fields are correct and 1 is wrong, per-field precision
    is 2/3, recall is 2/3, and F1 is 2/3.
    """
    ...


def test_field_f1_missing_field() -> None:
    """
    Assert: When a field is present in ground truth but absent from prediction,
    recall decreases (FN) but precision may remain 1.0 if no fields are wrong.
    """
    ...


def test_field_f1_hallucinated_field() -> None:
    """
    Assert: When a field is present in prediction but absent from ground truth,
    precision decreases (FP) but recall stays 1.0.
    """
    ...


def test_schema_validity_all_valid() -> None:
    """
    Assert: When all predictions parse correctly and have the right keys/types,
    ``schema_validity()`` returns 1.0.
    """
    ...


def test_schema_validity_unparsable() -> None:
    """
    Assert: A prediction that failed to parse (None) scores 0 on schema-validity.
    """
    ...


def test_schema_validity_hallucinated_key() -> None:
    """
    Assert: A prediction with a key not in the schema scores 0 on schema-validity
    (even if the JSON itself is valid).
    """
    ...


def test_field_f1_by_category_separates_groups() -> None:
    """
    Assert: ``field_f1_by_category()`` returns separate entries for "menu"
    and "total" fields, and the per-category scores are computed independently.
    """
    ...

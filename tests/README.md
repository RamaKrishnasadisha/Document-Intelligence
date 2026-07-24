# Tests

Unit tests for core functionality.

| Test file | What it asserts |
|---|---|
| `test_metrics.py` | Exact Match, per-field F1, schema-validity with hand-crafted edge cases |
| `test_postprocess.py` | JSON parse + repair + normalize on known-bad strings |
| `test_prompt_templates.py` | Train-time and inference-time prompts are byte-identical for the same input |
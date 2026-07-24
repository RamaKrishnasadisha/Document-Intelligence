# Data

Pipeline stages for the CORD dataset.

| Subdirectory | Contents |
|---|---|
| `raw/` | Untouched CORD download (original JSON format) |
| `processed/` | Schema-normalized prompt/completion pairs (JSONL) |
| `tokenized/` | Cached Hugging Face Dataset objects ready for training |

Do **not** manually edit files in `raw/` or `processed/` — use the scripts in `src/data/` to generate them deterministically.
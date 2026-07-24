# Scripts

Thin CLI entry points. Each script **only** parses arguments and calls into `src/`. No logic lives here.

| Script | Calls |
|---|---|
| `run_clean.py` | `src.data.clean.download_cord` + `normalize_schema` + `build_prompt_completion_pairs` |
| `run_tokenize.py` | `src.data.tokenize.tokenize_dataset` |
| `run_train.py` | `src.train.train.run_training` |
| `run_eval.py` | `src.eval.evaluate.run_evaluation` |
| `run_inference.py` | `src.inference.generate.run_inference` |
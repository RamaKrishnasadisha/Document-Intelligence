# Notebooks

Exploratory analysis and visualisation only.

**Notebooks are never the source of truth** for production logic. If code written in a notebook needs to be reused, extract it into `src/` as a proper module and call it from both the notebook and the scripts.

Policy:
- All imports resolve to `src/` modules, not inlined logic.
- Notebook outputs (figures, tables) that you want to keep should be exported to `reports/`.
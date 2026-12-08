# Submission notebooks

These eight notebooks are the end-of-semester submission. There is one per section of the write-up, and they're meant to be read in order. Each one has short cells, plain-English comments, and a summary table at the end.

| # | Notebook | Write-up section | Runs in |
|---|---|---|---|
| 1 | `1_dataset_and_preprocessing.ipynb` | Dataset; why Parquet + DuckDB; the 3% sample | ~30 s (scans the full 228 M-row CSV once) |
| 2 | `2_cleaning_and_splitting.ipynb` | Validity checks, ID map, editions → works, duplicates, rating 0, shelved rows, genre, series, split, hold-outs | ~20 s |
| 3 | `3_exploratory_data_analysis.ipynb` | EDA and the decision each finding led to | ~10 s |
| 4 | `4_evaluation_metrics.ipynb` | Every metric on a tiny worked example; what we didn't use; disclaimer | ~5 s |
| 5 | `5_model_b_v1_association_rules.ipynb` | Model B v1: association rules (live mining + every experiment) | ~1 min |
| 6 | `6_model_a_star_rating.ipynb` | Model A: star rating (live retrain of the final model + every experiment) | ~1 min |
| 7 | `7_model_b_advanced.ipynb` | Model B: EASE, kNN, RP3β, iALS, fusion, learning to rank | ~2 min (trains EASE live) |
| 8 | `8_final_test_results.ipynb` | Sealed test set, opened once: validation vs test | ~5 s (reads saved results only) |

**How they work:** each notebook does the core step *live* (for example mining the rules or training the final model) so you can see it happen, then reads the saved results of the longer experiments from `docs/results/sample/`. `helpers.py` holds the shared code: finding the project folder, loading results, and three chart functions.

## Running them

```bash
conda activate gmba
cd muslim/submission
jupyter lab            # then open any notebook and choose Run All
```

The data must already be built (`python -m gmba --profile sample all`, see `../README.md`).

## What to submit

- **The 8 notebooks** in this folder, **with outputs saved** (they're already executed, so they can be read without running anything), plus `helpers.py`.
- **The project code:** `src/gmba/`, `configs/`, and the top-level `README.md` / `RUNNING_MODELS.md`, so the results can be reproduced.
- **Not** the raw data (≈ 7 GB) or `data/`. Instead, say where to download it: the UCSD Goodreads Book Graph.
- `_build/` is not needed: it holds the scripts that generate these notebooks.

## Regenerating a notebook

The notebooks are generated from `_build/nb*.py` (one list of cells per notebook). After editing one, rebuild and re-execute it with:

```bash
/opt/anaconda3/envs/gmba/bin/python muslim/submission/_build/build.py 5      # or: 1 2 3 4 5 6 7 8
```

# Muslim's work on Goodreads MBA: what's here and how to run it

This folder gathers everything I built for the project in one place: the Python code, the notebooks, the results and the commands to run.

**Everything in this folder is a link, not a copy.** `muslim/code/ingest.py` is the same file as `src/gmba/ingest.py`, so editing either one edits both. Nothing can drift out of sync, and the code still imports normally. My teammate's notebooks (`04_model_b_improvements`, `05_model_a_improvements`) are not included.

Naming used everywhere (same as the notebooks):
- **Model A** predicts how many stars a reader would give a book, and the chance they like it (rate it 4★ or more).
- **Model B** recommends the next 10 books to read. **Model B version 1** is the association-rules recommender (market basket analysis); the advanced versions are EASE, item-kNN, RP3β and learning-to-rank.

---

> **For the end-of-semester submission, use `submission/`:** eight clean, commented notebooks, one per write-up section. See `submission/README.md` for what to submit.

## 1. Folder layout

```
muslim/
├── README.md                 ← this guide
├── notebooks/                ← the 7 notebooks, renamed into reading order
├── code/                     ← the Python files, grouped by project step
│   ├── 0_run/                   command line + settings
│   ├── 1_data/                  download → Parquet → clean → split → EDA
│   ├── 2_model_b_v1_rules/      association rules + baselines + evaluation
│   ├── 3_model_a/               star-rating model
│   ├── 4_model_b_advanced/      EASE, kNN, RP3β, learning-to-rank
│   └── 5_saved_models_and_predict/   save the final models, predict for a new reader
├── src  → ../src             ← the real package (the notebooks need this link)
├── docs → ../docs            ← reports, results CSVs, figures
├── configs → ../configs      ← base.yaml, sample.yaml
└── tests → ../tests          ← unit tests, including the data-leakage checks
```

---

## 2. One-time setup

```bash
cd goodreadsmba
conda env create -f environment.yml     # creates the "gmba" environment (Python 3.12)
conda activate gmba
```

The raw UCSD Goodreads files go in `data/raw/` (download instructions are in the main `README.md`, under *Dataset setup*). All 7 are already there on my laptop.

Every command below runs from the repo root (`goodreadsmba/`), with the `gmba` environment active. `--profile sample` means the 3% user sample (26,316 readers, 6.78 M rows). Settings are in `configs/sample.yaml`, which overrides `configs/base.yaml`.

---

## 3. How the pieces fit

There are two kinds of files, and they do different jobs:

1. **The Python code does the actual training and testing.** You run it from the terminal (`python -m gmba --profile sample <stage>`). Each stage writes its results to `docs/results/sample/` as CSV or JSON files, and prints a log line as it scores each model, for example:
   ```
   [w4 19:45:23] B3_ease   val_report full  R@10=0.3973 TBR@10=0.567
   ```
2. **The notebooks show the data and the results.** Most cells load those saved CSVs and draw charts. Two notebooks also **train a model live** (see section 5); those are the ones to run in front of the professor.

So the order is always: **run the stage, then open the notebook that charts it.**

> **The sealed test set was opened once, on 2026-12-08** (sample data). Validation numbers are the development results; `final_*.csv` in `docs/results/sample/` are the final ones. See section 9. Both test commands are now locked.

---

## 4. What to run, step by step

| # | Step | Command | Time | What it writes | Code | Notebook |
|---|---|---|---|---|---|---|
| 1 | Convert raw CSV/JSON to Parquet, take the 3% user sample | `ingest` | ~10–15 min* | `data/interim/`, `ingest_validation.json` | `1_data/ingest.py` | 1 |
| 2 | Map IDs, group editions into works, attach genres and series | `metadata` | ~10 min* | `data/interim/meta/*.parquet` | `1_data/metadata.py` | 1, 2 |
| 3 | First look: nulls, ranges, duplicates | `inspect` | ~1 min* | `inspection.json` | `1_data/inspect_data.py` | 1 |
| 4 | Clean to one row per (reader, book) | `preprocess` | ~2 min* | `preprocess.json` | `1_data/preprocess.py` | 3 |
| 5 | Split readers 60/20/20, build the book catalog and the hidden-book hold-outs | `split` | <1 min | `split.json`, `catalog_s*.json`, `holdouts_s*.json` | `1_data/split.py`, `catalog.py` | 3 |
| 6 | Exploratory data analysis (training readers only) | `eda` | ~2 min* | `eda.json` | `1_data/eda.py` | 4 |
| 7 | **Model B v1:** baselines (random, popularity) | `x0` | 3 min | `x0_baselines*.csv` | `2_model_b_v1_rules/baselines.py`, `experiments.py` | 4, 7 |
| 8 | **Model B v1:** Apriori vs FP-Growth vs Eclat | `x1` | 3–4 min | `x1_feasibility.csv` | `fim_backend.py` | 7 |
| 9 | **Model B v1:** support threshold, P99 basket cap | `x2` | 2 min | `x2_support.csv` | `rules.py`, `transactions.py` | 7 |
| 10 | **Model B v1:** how to rank rules (confidence, lift, …) | `x3` | 3 min | `x3_ranking.csv` | `rules_rec.py` | 7 |
| 11 | **Model B v1:** what goes in a basket | `x4` | 1 min | `x4_baskets.csv` | `transactions.py` | 7 |
| 12 | **Model B v1:** sequels, diversity, hybrid | `x5` | 4 min | `x5_series_diversity_hybrid.csv` | `rerank.py` | 7 |
| 13 | Readable top rules | `interp` | <1 min | `interpretability.json`, `rules_top.md` | `experiments.py` | — |
| 14 | Weeks 3–4 data: new metadata, histories, want-to-read shelves | `w34data` | ~10 min* | `w34_data_s*.json`, `w3_integration.json` | `3_model_a/bookmeta.py`, `data.py` | 5 |
| 15 | **Model A:** every variant, tuning, stacking, slices, 3 seeds | `w3` | ~20 min | `w3_models.csv`, `w3_ablation.csv`, `w3_slices.csv`, `w3_tbr.csv`, `w3_calibration.csv`, `w3_robustness.csv` … | `3_model_a/rating.py`, `features.py`, `exp_w3.py` | 5, 7 |
| 16 | **Model B advanced:** every model, tuning, fusion, learning-to-rank, 3 seeds | `w4` | ~80 min | `w4_models.csv`, `w4_tuning.csv`, `w4_train_gap.csv`, `w4_ltr.csv`, `w4_robustness.csv`, `w4_bootstrap.csv` … | `4_model_b_advanced/topn.py`, `exp_w4.py` | 6, 7 |
| 17 | Fit and save the final Model A + Model B | `w34save` | ~7 min | `artifacts/sample/model_w34/` (~1 GB) | `5_.../bundle.py` | — |
| 18 | Reload the saved models and check they match the reports | `w34verify` | ~1.5 min | prints a check table | `5_.../bundle.py` | — |
| 19 | **Sealed test, Weeks 1–2 models** (rules, baselines). Done; locked | `final` | 1 min | `final_test.csv`, `final_vs_popularity.csv`, `final_slices.csv`, `FINAL_TEST_LOCK.json` | `experiments.py` | — |
| 20 | Dry run of step 21 on val-report readers: must reproduce 0.763 / 0.444 / 0.391 (no test data) | `w34final_check` | 2 min | `final_w34_check_*.csv` | `5_.../final.py` | — |
| 21 | **Sealed test, Weeks 3–4 models** (Model A + Model B finalists). Done; locked | `w34final` | 4 min | `final_w34_model_a.csv`, `final_w34_model_b.csv`, `FINAL_TEST_W34_LOCK.json` | `5_.../final.py` | — |

Each command is `python -m gmba --profile sample <command>`. Run steps 1–16 together with `python -m gmba --profile sample all` (about 2–2.5 hours). Times come from my last runs (`runs/sample/stage_log.jsonl` and the `w3`/`w4` logs); the ones marked * weren't logged and are estimates. Steps 17–21 are always run separately.

Expected numbers from `w34verify`:

| Check | Expected |
|---|---|
| Model A error in stars (root mean squared error, RMSE) | ≈ 0.763 |
| Model B best, learning-to-rank, Recall@10 | ≈ 0.444 |
| Model B, EASE alone, Recall@10 | ≈ 0.391 |

---

## 5. The notebooks (in reading order)

Open with `jupyter lab muslim/notebooks` and pick the **gmba** kernel. Each notebook already contains its saved outputs, so you can read them without running anything.

| File | Original name | What it shows | Trains live? |
|---|---|---|---|
| `1_raw_data` | `10_data_raw` | The raw files as downloaded: what a row means, that half the rows are want-to-read, that `book_id` is not a Goodreads ID, editions | No (reads raw data, slow-ish) |
| `2_combined_data` | `11_data_combined` | Is the 3% sample representative? Did every join work? Editions → works, genre and series after joining | No |
| `3_cleaned_split_baskets` | `12_data_transformed` | Cleaning funnel (6.78 M → 6.73 M → 3.38 M → 2.20 M liked), the user split, the catalog, baskets, the P99 cap, hold-outs | No |
| `4_eda_and_baselines` | `01_weeks1-2_eda_baselines` | The EDA questions (is 4★ = liked sensible? heavy readers? rare books? star-scale habits?) and the baseline scores | No |
| `5_model_a_star_rating` | `02_week3_model_a_rating` | Model A: new data sources, the 48 features, all variants, slices, the want-to-read test, a one-reader demo | **Yes: section 3 retrains the final model and prints RMSE for every model; the next cell trains the P(like) classifier** |
| `6_model_b_top10` | `03_week4_model_b_recommend` | Model B: want-to-read shelves, every model compared, tuning, overfitting gap, learning-to-rank, seeds and confidence intervals | **Yes: section 2 fits EASE (~95 s) and scores it; "One reader's list" shows a real reader's favourites next to their top 10** |
| `7_presentation_figures` | `13_presentation_figures` | Every slide chart, in presentation order. Saves PNGs to `docs/figures/sample/deck/` | No |
| `8_final_test_results` | `14_final_test_results` | **The sealed test set results**: proof it was opened once, the dry-run check, Model A, Model B and the rules on test vs validation, with confidence intervals. Saves slides `30`–`32` to `docs/figures/sample/deck/` | No (reads the saved test results only, safe to re-run) |

---

## 6. The code, file by file

**`0_run/` – how everything is started**
- `cli.py`: the command line. Every stage in section 4 is a branch in `run_stage()`.
- `__main__.py`: lets you type `python -m gmba`.
- `config.py`: loads the YAML settings, defines all folder paths, and opens DuckDB with an 8 GB memory limit and 6 threads, so joins too big for memory spill to disk instead of crashing.
- `viz.py`: shared chart style (colours, fonts).
- `base.yaml`, `sample.yaml`: all settings (sample fraction, seeds, catalog cut-off, etc.).

**`1_data/` – from raw files to clean, split data**
- `ingest.py`: converts raw CSV/JSON.gz to compressed, typed Parquet once, and samples 3% of readers.
- `metadata.py`: maps the CSV's internal IDs to Goodreads IDs, groups editions into works, attaches genre and series.
- `inspect_data.py`: first checks (nulls, value ranges, duplicates), run before any split.
- `preprocess.py`: cleaning: one row per (reader, work), rating 0 = unrated, want-to-read rows dropped.
- `split.py`: splits readers into train/validation/test, and hides 20% of each evaluation reader's books.
- `catalog.py`: which books can be recommended (enough likers among *training* readers only).
- `transactions.py`: builds one basket per training reader as a sparse matrix, with the P99 basket cap.
- `eda.py`: the EDA numbers, from training readers only.

**`2_model_b_v1_rules/` – association rules (Model B version 1) and the evaluation tools**
- `experiments.py`: experiments X0–X5, the readable-rules analysis, and the one-time final test.
- `fim_backend.py`: Apriori, FP-Growth and Eclat (they return the same rules at different speeds).
- `pairs.py`: exact pair counts via a matrix product (a fast check on the miners).
- `rules.py`: turns frequent itemsets into rules with support, confidence and lift.
- `base.py`: the shared `Recommender` interface every model follows.
- `baselines.py`: random and popularity baselines.
- `cooccur.py`: "people who liked X also liked Y" from all pairs, with no minimum support.
- `rules_rec.py`: recommends from the mined rules.
- `rerank.py`: re-ranking (sequel filter, diversity) and the hybrid recommender.
- `metrics.py`: Recall@10, Precision@10, Hit@10, NDCG@10 for one reader, averaged over readers.
- `runner.py`: scores any recommender on the hidden books.
- `stats.py`: bootstrap confidence intervals.

**`3_model_a/` – how many stars**
- `bookmeta.py`: new data sources for Weeks 3–4 (Goodreads average ratings, shelf tags, descriptions).
- `data.py`: the Weeks 3–4 reader groups (fit, stack, val-tune, val-report) and their hold-outs.
- `features.py`: book features and shelf-tag content embeddings.
- `rating.py`: the models (bias baseline, item-kNN, matrix factorisation, content-kNN) and the 48 stacking features.
- `exp_w3.py`: runs every Model A experiment: tuning, stacking, ablation, slices, calibration, want-to-read test.

**`4_model_b_advanced/` – top 10, advanced**
- `topn.py`: the models: popularity, EASE, item-kNN, RP3β, PureSVD, iALS, content-only.
- `exp_w4.py`: runs every Model B experiment: tuning, both input settings, rank fusion, learning-to-rank with Model A features, overfitting gap, slices, seeds.
- `summary_figs.py`: the before/after data figures and metric scoreboard for `docs/WEEK4.md`.

**`5_saved_models_and_predict/` – using the final models**
- `bundle.py`: `w34save`, `w34verify`, and `predict` (scores a Goodreads library export).
- `artifacts.py`: the older Weeks 1–2 rules bundle and its `recommend` command.
- `final.py`: the one-time test-set run of the Weeks 3–4 finalists (`w34final`), and its dry run on validation readers (`w34final_check`).

---

## 7. Demo for the professor

1. **Data:** open `7_presentation_figures` (or notebooks 1–4) and walk through the data charts.
2. **Model A live:** run `5_model_a_star_rating` top to bottom (needs `w34data` and `w3` already run). Section 3 retrains the model and prints the RMSE table.
3. **Model B live:** run `6_model_b_top10`. Section 2 fits EASE and prints Recall@10; "One reader's list" shows a real top 10.
4. **A new reader, end to end:** export your own Goodreads library (*My Books → Import and export → Export library*), then run:
   ```bash
   python -m gmba --profile sample predict goodreads_library_export.csv
   python -m gmba --profile sample predict goodreads_library_export.csv --model ease -k 20
   python -m gmba --profile sample predict goodreads_library_export.csv --book "The Martian" --book "Dune"
   ```
   This prints Model B's top 10, then Model A's predicted stars and P(like) for each book on your want-to-read shelf (and any `--book` titles). It needs `w34save` to have run.

---

## 8. Where the write-ups are

- `docs/WEEK1_WEEK2.md`: data, cleaning, EDA, association rules
- `docs/WEEK3.md`: Model A
- `docs/WEEK4.md`: Model B advanced
- `docs/PROJECT_LOG.md`: every decision, in order
- `docs/RUNNING_MODELS.md`: saving, sharing and loading the final models
- `docs/results/sample/`: every number, as CSV or JSON
- `docs/figures/sample/deck/`: the slide charts (PNG)

---

## 9. Final test-set results (sealed test readers, opened once)

Charts and full tables: `notebooks/8_final_test_results`.

The test readers are the 20% of readers set aside in Week 1, never used for training or for any choice. The models are the saved final ones (`w34save`), and nothing was changed after seeing these numbers.

**Model A, star rating** (4,414 test readers, 93,748 hidden ratings)

| Model | RMSE validation | **RMSE test** | AUC (liked?) validation | **AUC test** |
|---|---|---|---|---|
| Global mean | 0.986 | 0.975 | — | — |
| Bias baseline | 0.849 | 0.856 | 0.764 | 0.751 |
| Item-kNN | 0.797 | 0.806 | 0.805 | 0.793 |
| **Stacked GBM (final)** | **0.763** | **0.772** | 0.829 | 0.819 |
| **GBM classifier P(like)** | — | — | **0.833** | **0.825** |

**Model B, top-10** (4,291 test readers, full reading history as input)

| Model | Recall@10 validation | **Recall@10 test** (95% CI) | Hit@10 test | Coverage test |
|---|---|---|---|---|
| Popularity | 0.096 | 0.104 (0.098–0.108) | 0.399 | 0.1% |
| Rules (refit on fit readers) | 0.342 | 0.343 (0.333–0.352) | 0.762 | 9.3% |
| Item-kNN | 0.344 | 0.344 (0.336–0.353) | 0.783 | 13.9% |
| EASE | 0.391 | 0.392 (0.383–0.401) | 0.820 | 10.0% |
| Fusion | 0.394 | 0.397 (0.388–0.407) | 0.819 | 10.8% |
| **Learning-to-rank + Model A (final)** | **0.444** | **0.444 (0.434–0.455)** | **0.841** | 17.0% |

**Model B version 1, Weeks 1–2 protocol** (liked books as input, `final`)

| Model | Recall@10 validation | **Recall@10 test** (95% CI) |
|---|---|---|
| Popularity | 0.089 | 0.096 (0.090–0.101) |
| Co-occurrence | 0.147 | 0.153 |
| **Best rules** | 0.310 | **0.315 (0.305–0.323)**, 3.3× popularity |
| Best rules + sequel filter | 0.108 | 0.110 |

Validation and test agree closely for every model (Model A is 0.009 stars worse on test; Model B is the same within the confidence intervals), so tuning on val-tune did not overfit.

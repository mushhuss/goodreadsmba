# goodreadsmba: Goodreads Market Basket Analysis

Association-rule book recommendations mined from the UCSD Goodreads Book Graph
(228 M user–book interactions, all genres). Each user's set of books rated ≥ 4
is a *basket*. We mine frequent itemsets / association rules
(Apriori, FP-Growth, Eclat), recommend books whose rules fire on a user's
history, and evaluate against random, popularity and co-occurrence baselines
on held-out users.

* **Week-by-week report (what was explored, cleaned and transformed):** [`docs/WEEKLY_REPORT.md`](docs/WEEKLY_REPORT.md)
* **Weeks 1–2 in detail (design, collection, cleaning, EDA, baselines):** [`docs/WEEK1_WEEK2.md`](docs/WEEK1_WEEK2.md)
* **Week 3, Model A: "how much would I like this book?" (rating prediction, want-to-read test):** [`docs/WEEK3.md`](docs/WEEK3.md)
* **Week 4, Model B: "what should I read next?" (advanced top-N models, ensembles, Model A + B combined):** [`docs/WEEK4.md`](docs/WEEK4.md)
* **Why we did every step, organised by the course's week-by-week rubric:**
  [`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md)
* Result tables (CSV/JSON) live in `docs/results/`, figures in `docs/figures/`.
* **Notebooks (charts computed from the data, with the reasoning behind each step):**
  [`01` Weeks 1–2 EDA and baselines](notebooks/01_weeks1-2_eda_baselines.ipynb),
  [`02` Week 3 Model A](notebooks/02_week3_model_a_rating.ipynb),
  [`03` Week 4 Model B](notebooks/03_week4_model_b_recommend.ipynb).
  They run on the sample profile after `python -m gmba --profile sample all w34data w3 w4`
  (kernel: `python -m ipykernel install --user --name gmba`); 02 and 03 refit the final models live
  (~30 s and ~2 min) and reproduce the reported numbers. Regenerate with `python notebooks/_build_notebooks.py`.
* **Data walkthrough notebooks (every part of the data, graphed, with the reason for each step):**
  [`10` raw files as downloaded](notebooks/10_data_raw.ipynb) (full 228 M rows, ~3 min),
  [`11` combined but not yet cleaned](notebooks/11_data_combined.ipynb),
  [`12` after cleaning and transformation](notebooks/12_data_transformed.ipynb).
  Regenerate with `python notebooks/_build_data_notebooks.py`.
* **Presentation figures:** [`13` every chart in the deck, slide by slide](notebooks/13_presentation_figures.ipynb),
  saved to `docs/figures/sample/deck/`. Regenerate with `python notebooks/_build_presentation_notebook.py`.

## Quick start

```bash
conda env create -f environment.yml && conda activate gmba
# put the raw files in data/raw/ (see "Dataset setup" below)

python -m gmba --profile sample all     # 3 % of users, ~15 min, writes runs/sample/
python -m gmba all                      # full data (needs ≥15 GB free disk)
python -m gmba final                    # ONE run on the reserved test users (locked afterwards)
python -m gmba bundle                   # save rules + catalog to artifacts/full/model_v1
python -m gmba recommend goodreads_library_export.csv
pytest                                  # unit tests (synthetic data)
```

Pipeline stages (`python -m gmba <stage>`): `ingest → metadata → inspect →
preprocess → split → eda → x0 … x5 → interp → w34data → w3 → w4 → final → bundle`.

| Module | Role |
|---|---|
| `ingest.py` | raw CSV/JSON.gz → typed Parquet (parsed once) + row-count validation |
| `metadata.py` | edition → work mapping; work titles, series, primary genre |
| `inspect_data.py` | Week-1 basic data-quality checks (before the test split) |
| `preprocess.py` | one row per (user, work); rating semantics; shelved-only removed |
| `split.py` / `catalog.py` | user-level train/val/test split, train-only catalog, sealed hold-outs |
| `transactions.py` | basket variants, P99 basket cap, sparse matrix |
| `mining/` | pyfim Apriori/FP-Growth/Eclat in measured subprocesses; rules; XᵀX pair counts |
| `recommend/` | random, popularity, co-occurrence, rules, series filter, genre MMR, hybrid |
| `evaluate/` | Recall/Precision/Hit/NDCG@10, availability, coverage, novelty, bootstrap CIs |
| `experiments.py` | X0–X5, interpretability, final test |
| `artifacts.py` | saved model bundle + Goodreads-export recommender |
| `w34/bookmeta.py` | data integration: Goodreads-wide rating stats, shelf tags, descriptions (raw JSON) |
| `w34/data.py` | Weeks 3–4 groups (fit / stack / val-tune / val-report), want-to-read shelves, rating hold-outs |
| `w34/features.py` | book feature table, shelf-tag and description embeddings |
| `w34/rating.py` | Model A: baseline, item-kNN, MF, content-kNN, 48 engineered features, rating metrics |
| `w34/topn.py` | Model B: item-kNN, RP3β, EASE, PureSVD, iALS, content, Model A as ranker |
| `w34/exp_w3.py`, `w34/exp_w4.py` | Week 3 / Week 4 experiments (tuning, stacking, fusion, learning-to-rank, robustness) |

---

# Dataset setup

## 1. Download Datasets

Download the following datasets from the [UCSD Goodreads Book Graph](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html).

### Required

- [User–Book Interactions (~4.1 GB)](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_interactions.csv) — Complete dataset of ~228 million interactions, including ratings and reading status.
- [Book Metadata (~2 GB)](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_books.json.gz) — Metadata for ~2.36 million books.
- [Book ID Mapping](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/book_id_map.csv) — Maps interaction book IDs to Goodreads book IDs.

### Additional Metadata

- [Book Works](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_book_works.json.gz) — Groups different editions of the same literary work.
- [Book Genres](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_book_genres_initial.json.gz) — Genre classifications for books.
- [Book Series](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_book_series.json.gz) — Information about book series.
- [User ID Mapping](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/user_id_map.csv) — Maps numeric user IDs to the dataset's anonymized Goodreads user IDs.

## 2. Directory Structure

Place all downloaded files in `data/raw/`. Keep `.json.gz` files compressed.

```text
goodreadsmba/
├── data/                 # git-ignored
│   ├── raw/              # the 7 downloaded files
│   ├── interim/          # Parquet conversions (meta/ shared, full/ and sample/ per profile)
│   └── processed/        # user_work, splits, catalogs, hold-outs (sealed/ = test)
├── src/gmba/             # pipeline package
├── configs/              # base.yaml (+ sample.yaml overrides)
├── docs/                 # PROJECT_LOG.md, results/, figures/
├── tests/
└── runs/, artifacts/     # git-ignored outputs
```

## 3. Download via Terminal

Run these commands from the repository root.

### macOS / Linux (Bash)

```bash
mkdir -p data/raw
BASE="https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads"

curl -fL -C - "$BASE/goodreads_interactions.csv" -o data/raw/goodreads_interactions.csv
curl -fL -C - "$BASE/book_id_map.csv" -o data/raw/book_id_map.csv
curl -fL -C - "$BASE/user_id_map.csv" -o data/raw/user_id_map.csv
curl -fL -C - "$BASE/goodreads_books.json.gz" -o data/raw/goodreads_books.json.gz
curl -fL -C - "$BASE/goodreads_book_works.json.gz" -o data/raw/goodreads_book_works.json.gz
curl -fL -C - "$BASE/goodreads_book_genres_initial.json.gz" -o data/raw/goodreads_book_genres_initial.json.gz
curl -fL -C - "$BASE/goodreads_book_series.json.gz" -o data/raw/goodreads_book_series.json.gz
```

### Windows (PowerShell)

```powershell
New-Item -ItemType Directory -Force -Path data/raw | Out-Null

$base = "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads"

$files = @(
    "goodreads_interactions.csv",
    "book_id_map.csv",
    "user_id_map.csv",
    "goodreads_books.json.gz",
    "goodreads_book_works.json.gz",
    "goodreads_book_genres_initial.json.gz",
    "goodreads_book_series.json.gz"
)

foreach ($file in $files) {
    Invoke-WebRequest -Uri "$base/$file" -OutFile "data/raw/$file"
}
```

**Note:** The complete dataset is several gigabytes. Downloads may take some time depending on your connection.

## 4. Git Configuration

`.gitignore` excludes everything under `data/`, plus `runs/` and `artifacts/`. The original datasets are provided for academic use and must not be redistributed through the repository.

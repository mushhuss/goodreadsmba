# Running the saved Weeks 3–4 models

There are two models:
- **Model A** predicts how many stars a reader would give a book they choose, and the probability they'll like it (rate it ≥ 4★).
- **Model B** recommends the next 10 books to read.

Both are saved in one folder, `artifacts/sample/model_w34/`, which is about 1 GB. Model files are never committed; `artifacts/` is in `.gitignore`.

You can get the models in two ways:
- **Option 1:** a teammate sends you the saved folder. This takes about 5 minutes and doesn't need the raw data.
- **Option 2:** build everything yourself from the raw data. This takes about 2 hours and about 15 GB of disk.

---

## Setup (both options)

```bash
git clone git@github.com:mushhuss/goodreadsmba.git && cd goodreadsmba
git checkout feature/mba-pipeline            # until it is merged into main
conda env create -f environment.yml          # creates the "gmba" environment (Python 3.12)
conda activate gmba
```

If you already created the environment before scikit-learn was added to `environment.yml`, update it:

```bash
conda env update -f environment.yml
```

## Option 1: use a teammate's saved models

1. **Teammate who has the models:** zip the folder and share it (for example on Google Drive):
   ```bash
   cd artifacts/sample && zip -r model_w34.zip model_w34
   ```
2. **You:** unzip it so the files end up at `artifacts/sample/model_w34/`, alongside `model_a.joblib`, `model_b.joblib`, `ease_B.npy` and the other files:
   ```bash
   mkdir -p artifacts/sample && unzip model_w34.zip -d artifacts/sample/
   ```
3. Go to **Using the models** below.

Python's `pickle` can run code, so only load a bundle you got from a teammate you trust. Use the same repo commit and the same `environment.yml` versions as the person who saved it. A different scikit-learn version may refuse to load the models.

## Option 2: build the models from the raw data

1. Download the UCSD Goodreads files into `data/raw/`, as described in the README under *Dataset setup*.
2. Run:
   ```bash
   python -m gmba --profile sample all                        # Weeks 1-4 pipeline, ~1.5-2 h
   python -m gmba --profile sample w34save                    # fit + save the final models, ~10 min
   python -m gmba --profile sample w34verify                  # optional check, ~5 min
   ```

`w34verify` loads the saved models, scores the validation readers again, and should print numbers that match the reports:

| Check | Expected |
|---|---|
| `model_a_rmse_val_report` (Model A error in stars) | ≈ 0.763 |
| `ltr_recall@10_val_report_full` (Model B, best) | ≈ 0.444 |
| `ease_fitonly_recall@10_val_report_full` | ≈ 0.391 |

## Using the models

### From the command line, with a Goodreads export

To get the export: on Goodreads go to **My Books → Import and export → Export Library**, which downloads a CSV.

```bash
python -m gmba --profile sample predict goodreads_library_export.csv
python -m gmba --profile sample predict export.csv --model ease -k 20
python -m gmba --profile sample predict export.csv --book "The Martian" --book "Dune"
```

The output has three parts:
- **Model B:** your top-k unread books. The default `--model ltr` is the best model. You can also choose `ease`, `itemknn`, `rp3`, `ials`, `rules` or `popularity`.
- **Model A:** for every book on your *to-read* shelf, plus any `--book` titles, the predicted stars, the probability you'll like it, and the most similar book you rated.
- **Books outside the catalog** (books with fewer than 5 likes in the training sample) can't be scored, and the output says so.

### From Python or a notebook

```python
import sys; sys.path.insert(0, "src")
from gmba.config import load_config
from gmba.w34.bundle import load

m = load(load_config("sample"))
h = m.from_export("goodreads_library_export.csv")      # {'items', 'ratings', 'tbr', ...}

m.recommend(h["items"], h["ratings"], k=10)            # Model B (LTR re-ranker)
m.recommend(h["items"], h["ratings"], model="ease")    # any single Model B
m.find("hunger games")                                 # look up catalog books by title
m.score(h["items"], h["ratings"], targets=[12, 345])   # Model A for chosen item_idx values
```

`items` are catalog indices (`item_idx`), and `ratings` are stars, with 0 meaning read but unrated. You can build them by hand instead of loading an export.

## What is in the folder

| File | Contents |
|---|---|
| `model_a.joblib` | Model A's base models (bias, item-kNN, matrix factorisation, content kNN, book features) + the gradient-boosting star model + the P(like) classifier |
| `model_b.joblib` | EASE, RP3β, iALS, association rules, item-kNN, popularity, and the learning-to-rank (LTR) re-ranker |
| `ease_B.npy` | EASE's 20 k × 20 k item-weight matrix, stored as float16 to halve its size |
| `catalog.parquet`, `book2work.parquet` | the recommendable books, and the Goodreads book ID → book mapping used to read an export |
| `config.json` | every hyperparameter and training size |

All models are trained exactly as in the evaluated runs, so the numbers in `docs/WEEK3.md` and `docs/WEEK4.md` apply to them:
- **Seed 0, 3 % user sample.**
- **Base models and candidate generators:** trained on the 11,769 *fit* readers.
- **Model A's combiner and the LTR re-ranker:** trained on the 3,000 *stack* readers.

The standalone Model B options (`--model ease`, …) are the versions trained on fit readers only, because those are the ones the re-ranker uses. They score slightly below the Week 4 table, which trained them on fit + stack readers. For example, EASE scores 0.391 instead of 0.397.

## Memory and time

- **Loading:** about 3 GB of RAM, mostly EASE.
- **One reader:** about 1–3 s with `ltr`, under 1 s with the other models.
- **Fitting with `w34save`:** about 10 minutes on a laptop with 16 GB of RAM.

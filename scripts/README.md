# One-off analysis scripts (Nikolaos)

Run from the repo root with the project environment, after `python -m gmba --profile sample all`.
None of them touch the test set or change `selected.json`.

| Script | What it does | Output |
|---|---|---|
| `discovery_test.py` | Stricter "discovery hit": a hidden liked book counts only if it is not the next book of a series already on the reader's shelf. Compares confidence, lift, conviction, cosine, phi and the tiered ensemble (3 seeds, paired bootstrap). | `docs/results/sample/x7b_discovery_test.csv` |
| `x6_effects.py OUT_DIR` | Effect of each rule score vs confidence (recall, NDCG, popularity, tail recall), per seed. | `OUT_DIR/x6_effects_*.csv` |
| `x6_effects_plot.py OUT_DIR` | Plot of the above. | `OUT_DIR/x6_effects.png` |

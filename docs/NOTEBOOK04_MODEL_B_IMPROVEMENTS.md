# Notebook 04: improving Model B, "What should this reader read next?" (EASE+)

**Where we were after Week 4.** Model B ([WEEK4.md](WEEK4.md)) turns a reader's history into a ranked top-10 list.
- **EASE** is the best single model: **recall@10 0.397** with full-history input.
- The re-ranker (LTR) over the generators gets **0.408** with generator ranks only, and **0.444** with Model A's features (the best overall).

Week 4's EASE treats every book in the history the same. A 1★ read counts as much as a 5★ read, and the 1.5 M want-to-read rows are used only as an evaluation target, never as training data.

**This notebook** keeps Week 4's evaluation exactly as it was and tries three things:
1. **Star-weighted input** for EASE.
2. **Want-to-read shelves as a training signal**, plus a leakage check on the reader's *own* shelf.
3. **A bigger candidate pool and a ranking objective** (LambdaMART) for the re-ranker.

The improved EASE is called **EASE+**.

> **[S]**: 3 % user sample, seed 0. Every choice is made on **val-tune**; every reported number is on **val-report**. Notebook: [`notebooks/04_model_b_improvements.ipynb`](../notebooks/04_model_b_improvements.ipynb) (31 cells, ~15 min to run). It reuses `src/gmba/w34/` unchanged; charts are inside the notebook.

---

## 1. Evaluation design (unchanged from Week 4)

| | What | Why |
|---|---|---|
| **Target** | The Week 4 hold-out: 20 % of each validation reader's *liked* books hidden. **Recall@10**, NDCG@10, Hit@10, **TBR-hit@10**, coverage, sequel share. | Every number is directly comparable with [WEEK4.md](WEEK4.md) |
| **Input** | **full**: everything the reader read except the hidden books, with star ratings (Week 4 §4.2). Liked-only is also reported for EASE+. | Week 4's best setting |
| **Who is used for what** | EASE is fitted on all train users, as in Week 4. Re-ranker generators are fitted on **fit** users only. Settings are chosen on **val-tune** (2,159 readers) and reported on **val-report** (2,092). | No reported number was used to make a choice |
| **Reproduction check** | Re-fit Week 4's EASE (all-read, 20 k books, λ = 100) | **0.3973 on val-report, identical to Week 4.** Any later difference comes from the method, not the setup. |
| **Significance** | Paired bootstrap over readers, 95 % CI | Same as Week 4 |

**Windows note.** The team's code imports the Unix-only `resource` module, so the notebook adds a one-line stand-in. `pyfim` (association rules) needs a C compiler and can't be installed here, so **item-kNN replaces the rules generator** in the re-ranker. No file in `src/` was changed.

---

## 2. Data preparation

| Rubric idea | What we did | Result [S] (val-tune unless stated) |
|---|---|---|
| **Use features left out of the simpler models: star ratings** | Weight every book in the reader × book matrix by its rating instead of 1. Three schemes: *mild*, *strong*, *loved*. Applied to the reader's input only, or to training and input. | **Every scheme beats binary** (0.3927 → 0.403–0.407). The best is *loved* (table below). |
| **Data integration: want-to-read shelves** | Add **train readers'** shelved books (the 1.5 M rows dropped from baskets in Week 1, C5) to EASE's training matrix at a reduced weight | Weight 0.2: 0.4059. **Weight 0.5: 0.4084** (vs 0.4052 without). Kept. |
| **Data integration: the reader's own shelf** | Feed the evaluation reader's own want-to-read list as input | 0.455 on val-report, but **this is leakage** (§4) |
| **Regularisation** | Re-check λ after weighting | λ = 30: 0.4015 · **λ = 100: 0.4052** · λ = 300: 0.3929. Week 4's λ stays best. |

**The chosen star weights ("loved")**

| Rating | unrated read | 1★ | 2★ | 3★ | 4★ | 5★ |
|---|---|---|---|---|---|---|
| Weight | 0.7 | 0.2 | 0.4 | 0.6 | 1.0 | 1.3 |

**Weighting schemes, recall@10 on val-tune**

| Scheme | Weights on input only | Weights on training + input |
|---|---|---|
| binary (Week 4) | 0.3927 | 0.3927 |
| mild | 0.4036 | 0.4030 |
| strong | 0.4063 | 0.4029 |
| **loved** | **0.4065** | 0.4052 |

- **Most of the gain comes from weighting the reader's input.** Telling EASE which of *this reader's* books matter most is what helps. Re-weighting the training data adds little.
- **5★ above 4★ helps.** A favourite says more about taste than a book that was merely liked.
- **An unrated read is worth 0.7**, more than a 3★. Week 4 found that every read places a reader in a community (§4.2). An unrated read still does that, and it carries no negative signal.

**EASE+ = loved weights, training and input, + train readers' want-to-read shelves at 0.5, λ = 100, 20 k books.**

---

## 3. Models and tuning

| Model | Idea | Tuned on val-tune | Chosen |
|---|---|---|---|
| B3 EASE (Week 4) | Closed-form linear model on a binary reader × book matrix | (Week 4) | 20 k books, λ = 100 |
| **EASE+** | Same model, star-weighted matrix + other readers' shelves | scheme {mild, strong, loved} × {input, training + input}; λ {30, 100, 300}; shelf weight {0, 0.2, 0.5} | loved, training + input, λ = 100, shelf 0.5 |
| Generators for the LTR | EASE+, RP3β, **item-kNN** (instead of rules), iALS, fitted on fit users | (Week 4 settings) | — |
| **LTR classifier** | Week 4's gradient-boosted re-ranker on the generators' ranks + popularity | pool {top 50, 100, 200 per generator} | top 50 |
| **LTR LambdaMART** | LightGBM `LGBMRanker`: optimises the order of each reader's list directly | same pools | — |

---

## 4. Results (val-report)

### 4.1 EASE+ vs Week 4 EASE (full input)

| Model | Recall@10 | NDCG@10 | Hit@10 | **TBR-hit@10** | Coverage | Sequel share |
|---|---|---|---|---|---|---|
| B3 EASE (Week 4, re-fit) | 0.397 | 0.414 | 82.0 % | 56.7 % | 8.4 % | 43.0 % |
| **EASE+** | **0.416** | **0.435** | **83.5 %** | 57.5 % | 9.1 % | 43.6 % |

Paired bootstrap, recall@10:

| Comparison | Δ | 95 % CI |
|---|---|---|
| **EASE+ vs EASE** | **+0.019** | [+0.013, +0.024] |

- **EASE+ is better on every accuracy metric**, and it keeps EASE's want-to-read hit rate and coverage.
- With **liked-only input** (the Week 2 protocol), EASE+ also improves: 0.356 → **0.366**.

### 4.2 The reader's own shelf: a leakage artifact, not a gain

| Variant | Recall@10 | TBR-hit@10 |
|---|---|---|
| EASE+ | 0.416 | 57.5 % |
| EASE+ + own shelf (signal **and** removed from the list) | 0.455 | 0 % |
| EASE+, own shelf **only removed** from the list | 0.440 | 0 % |
| EASE+, own shelf **only used as signal** | 0.405 | 65.1 % |

- In this data **a shelf holds only books the reader never read** (`is_read = 0`). **The hidden books are books they did read.** So no shelf book can ever be a hit.
- Removing shelf books from the list frees up slots for books that *can* be hits. That alone gives +0.024, with no learning involved.
- Used honestly, as a signal only, the shelf makes recall **worse** (0.405). It pulls the list toward books the reader *plans* to read, which raises TBR-hit to 65 %, but those are by definition not the hidden books.
- **A fair test needs time order**: the shelf at time *t*, then the books read after *t*. The dataset has no such split (same limitation as Week 4 §10).

### 4.3 Who it works for

Recall@10 by the number of books the reader gave us:

| Model | 4–9 books (127 readers) | 10–49 (848) | 50–199 (835) | 200+ (282) |
|---|---|---|---|---|
| EASE (Week 4) | 0.358 | 0.322 | 0.412 | 0.599 |
| **EASE+** | 0.358 | **0.331** | **0.435** | **0.642** |

- **The gain grows with history length** (+0.009 → +0.023 → +0.043). Star weights only help when there are enough ratings to tell favourites from the rest.
- **Light readers (4–9 books) gain nothing.** They need a different fix (content or genre-aware popularity).

### 4.4 Re-ranker: pool size and objective

Generators alone (fitted on fit users):

| Generator | Recall@10 | NDCG@10 | TBR-hit@10 |
|---|---|---|---|
| **EASE+** | **0.408** | **0.427** | 57.6 % |
| Item-kNN | 0.343 | 0.350 | 54.4 % |
| iALS | 0.289 | 0.301 | 57.3 % |
| RP3β | 0.284 | 0.292 | 50.6 % |

LTR, recall@10:

| Candidates per generator | Pool (books per reader) | Ceiling (hidden books reachable) | Classifier | LambdaMART |
|---|---|---|---|---|
| **Top 50** | 125 | 75 % | **0.428** | 0.424 |
| Top 100 | 239 | 82 % | 0.428 | 0.427 |
| Top 200 | 482 | 87 % | 0.425 | 0.427 |

The best LTR (classifier, top 50) has NDCG@10 0.442, Hit@10 83.5 %, TBR-hit@10 56.7 %, coverage 12.6 % and sequel share 49.4 %.

### 4.5 What the comparison tells us

1. **Star ratings were the missing input.** Week 4 showed that the full history beats liked-only. Notebook 04 shows that *how much* the reader liked each book adds another +0.019. A 2★ read still says "this reader is in this community" (Week 4), but with less weight than a 5★.
2. **Other readers' want-to-read shelves are a useful training signal.** Shelving is evidence about which books belong together, even without a read. This is the first use of the 1.5 M shelf rows as *input* rather than as a target.
3. **The re-ranker is limited by its features, not its pool.**
   - A bigger pool raises the ceiling by 12 points (75 % → 87 %), but recall doesn't move.
   - With only ranks and popularity, the GBM can't tell a good 150th candidate from a bad one.
   - LambdaMART gives the same answer. The objective isn't the bottleneck either.
4. **EASE+ lifts the generators-only LTR from 0.408 to 0.428 (+0.020),** without Model A. That is still below Week 4's LTR + Model A (0.444), which adds the author, series and evidence-strength features. **Those features + EASE+ haven't been combined yet** (§6).

---

## 5. Summary: what worked, what didn't

| Idea | Result (recall@10, val-report) | Why |
|---|---|---|
| Star-weighted input (*loved*) | ✓ part of +0.019 | Favourites say more about taste than any read |
| Other readers' shelves in training (weight 0.5) | ✓ part of +0.019 | Shelving is co-interest evidence |
| **EASE+ (both)** | ✓✓ **+0.019** (CI [+0.013, +0.024]) | Best single model so far |
| Different λ | ✗ λ = 100 stays best | Week 4's tuning still holds |
| Reader's own shelf as input | ✗ **leakage** (0.455 is an artifact; honest use 0.405) | Shelf books are never read, so they can never be hits |
| Bigger candidate pool (50 → 200) | = no gain (≈ 0.425–0.428) | Ceiling rises, but the features can't use it |
| LambdaMART vs classifier | = no gain | The bottleneck is features, not the objective |
| LTR with EASE+ (no Model A) | ✓ +0.020 over Week 4's generators-only LTR | Better best generator |

## 6. Limitations and what's next
- **One seed.** Re-run on seeds 1 and 2 (as Week 4 §6.1 did) before quoting +0.019 as final.
- **Item-kNN instead of rules in the LTR.** The re-ranker numbers aren't a like-for-like comparison with Week 4's generator set on Windows.
- **No time order.** The own-shelf idea can't be tested fairly without "shelved before, read after" data.
- **Next: EASE+ + Model A features in the LTR** (notebook 06, not built). This is the most likely way to beat 0.444. Notebook 05 also adds new Model A features ([NOTEBOOK05_MODEL_A_IMPROVEMENTS.md](NOTEBOOK05_MODEL_A_IMPROVEMENTS.md)).
- **Light readers.** Nothing so far helps readers with < 10 books. Content or genre-aware popularity is the next thing to try.

# X8: item2vec-style embeddings (PPMI + SVD) vs conviction, plain and tiered

Sample profile, val readers, seeds 0–2 (about 4,200–4,300 readers per seed). Code:
`src/gmba/recommend/ppmi_svd.py`, `src/gmba/x8_ppmi.py`, test `tests/test_ppmi_svd.py`.
Results: `docs/results/sample/x8_*.csv`, figures `docs/figures/sample/x8_*.png`.

## Question

Conviction only has an opinion about books that are the consequent of a mined rule (about 10.9k of
the 38.7k catalog books). Item embeddings give every catalog book a score. Do embeddings reach more
long-tail books, and what do they cost in hit rate, inside the same popular/mid/niche quotas?

## Why PPMI + SVD instead of item2vec

Training item2vec with the whole shelf as the window was estimated at about 20 days on the full data.
Skip-gram with negative sampling implicitly factorises a shifted PMI matrix of item–context pairs
(Levy & Goldberg 2014), so we factorise the positive PMI matrix directly:

* `C = XᵀX` without the diagonal: pair counts over the train baskets (whole shelf = context, as in item2vec)
* `PMI_ij = log(C_ij · Σ_k r_k^0.75 / (r_i · r_j^0.75))`, `r_i = Σ_j C_ij`. The 0.75 is word2vec's
  context smoothing: it damps the huge PMI a single chance co-occurrence of two rare books would get
* `PPMI = max(PMI, 0)`, truncated SVD `PPMI ≈ U S Vᵀ`, book vector = row of `U S^0.5`, unit length
* reader score = cosine similarity to the reader's liked books, summed (`sum`) or best single match (`max`)

Settings were fixed before running, from the word2vec literature, not tuned on val: dim 128, smoothing
0.75, eigenvalue weight 0.5. Cost on 2 CPU cores: about 20 s for the PPMI matrix (159–173 M co-occurring
pairs, 139–151 M positive), 2–4 min for the rank-128 SVD (7 min at rank 256), peak about 5.4 GB RAM.

## Setup (identical to X7, minus the series slot)

Same selected rule configuration, train baskets, val readers and hidden books per seed; same tiers
(tertiles of train read counts over the rule-recommendable books), quotas (4/3/3), "already read"
exclusion and popularity backfill. The embedding is fitted on the same baskets the rules were mined
from. The `conviction` and `tiered` rows reproduce X7 exactly (checked list by list in the code).

## Result 1: pre-set comparison, `sum` scoring (seeds 0–2, means)

| variant | what fills the slots | hit@10 | recall@10 | tail recall | pop. percentile | coverage |
|:--|:--|--:|--:|--:|--:|--:|
| conviction | conviction top-10 | **0.759** | **0.351** | 0.023 | 0.972 | 0.107 |
| tiered | conviction in all 3 tiers | 0.733 | 0.285 | **0.054** | 0.886 | 0.177 |
| ppmi | PPMI-SVD top-10 | 0.577 | 0.163 | 0.012 | 0.869 | 0.150 |
| ppmi_tiered | PPMI-SVD in all 3 tiers | 0.481 | 0.118 | 0.012 | 0.767 | 0.163 |
| hybrid_tiered | conviction popular+mid, PPMI-SVD niche | 0.712 | 0.257 | 0.016 | 0.779 | 0.184 |

Tail recall = share of hidden books in the bottom 80 % of the catalog that were recommended.
With `sum` scoring the embeddings lose on everything: −17 to −19 points of hit@10 against conviction
and −4 points of tail recall against tiered (every paired-bootstrap 95 % CI excludes 0, all seeds).
Dim 64/128/256 on seed 0 (`x8_ppmi_svd_dim_sensitivity.csv`) moves hit@10 from 0.47 to 0.64 but tail
recall stays at 0.013–0.014, so model size isn't the problem.

## Diagnosis (seed 0, after the main run)

* The embeddings are sensible: the nearest neighbours of *Harry Potter #1* are Harry Potter #2–#7, of
  *A Game of Thrones* the rest of the series, *The Hobbit* and *Fellowship of the Ring*, of *Pride and
  Prejudice* *Jane Eyre*, *Wuthering Heights* and *The Great Gatsby*.
* Restricting PPMI-SVD to the rule-recommendable books doesn't help (hit@10 0.604), so the problem is
  the score, not the larger candidate pool.
* Summing cosines over a whole shelf (median 32 liked books, mean 60) collapses the reader into one
  average direction. Taking the **max** (closest to any one liked book, the same aggregation the rules
  use, which won in X3/X6) raised hit@10 from 0.577 to 0.639 and tail recall from 0.013 to 0.066.

Because `max` was found on seed 0, it was tested only on seeds 1 and 2, which played no part in finding it.

## Result 2: `max` scoring, confirmation on seeds 1–2 (means)

| variant | hit@10 | recall@10 | tail recall | pop. percentile | coverage |
|:--|--:|--:|--:|--:|--:|
| conviction | **0.755** | **0.348** | 0.023 | 0.972 | 0.107 |
| tiered | 0.729 | 0.282 | 0.054 | 0.886 | 0.177 |
| ppmi (sum) | 0.578 | 0.163 | 0.011 | 0.873 | 0.149 |
| ppmi_max | 0.635 | 0.230 | **0.065** | 0.799 | 0.188 |
| ppmi_max_tiered | 0.604 | 0.194 | 0.053 | 0.761 | 0.221 |
| hybrid_max_tiered | 0.717 | 0.272 | 0.056 | 0.767 | **0.249** |

Paired bootstrap against `tiered`, per seed (95 % CI):

* `ppmi_max`: tail recall **+1.0 / +1.3 points** (CI excludes 0 on both seeds), hit@10 −9.5 / −9.4 points.
  Highest tail recall of any variant, at a large accuracy cost.
* `hybrid_max_tiered`: tail recall +0.1 / +0.3 points (CI includes 0), hit@10 −1.6 / −0.9 points
  (CI excludes 0), catalog coverage 24.9 % vs 17.7 %. No better on the tail, slightly worse on hits,
  but spreads recommendations over 40 % more distinct books.

## Takeaways

1. Tiered conviction remains the best balance of hit rate and long-tail recall.
2. Embeddings are a working route to the long tail that rules can't take: with `max` scoring they
   recommend the most tail books of any variant, a quarter of them books no rule can reach.
3. How a reader's books are combined matters more than embedding size: `max` beat `sum` by 6 points of
   hit@10 and 5–6× the tail recall, the same lesson X3/X6 found for rules.
4. PPMI + SVD made the item2vec experiment feasible: minutes on a laptop-class CPU instead of an
   estimated 20 days of SGD.

## Run

```bash
python -m gmba.x8_ppmi --profile sample                 # Result 1 (seeds 0-2, plus dim sensitivity on seed 0)
python -m gmba.x8_ppmi --profile sample --max-followup  # Result 2 (seeds 1-2)
pytest tests/test_ppmi_svd.py
```

Needs the sample profile's processed data and the selected rules (`runs/sample/mining/s*_read_cap1_f1.0/`).
About 20 min (Result 1) and 11 min (Result 2) on 2 cores.

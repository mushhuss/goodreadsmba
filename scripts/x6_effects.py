"""How much did the popularity-penalising measures change the selected AR model?

Baseline = the selected model (confidence, max aggregation, selected rules).
Each alternative is compared with it on the SAME validation readers: paired bootstrap
(1,000 resamples over readers) for Recall@10, nDCG@10, popularity percentile and tail recall,
repeated on the three train/val seeds. Also prints top-5 lists for one example reader.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gmba.config import load_config
from gmba.evaluate.runner import evaluate
from gmba.experiments import Lab, _zmax
from gmba.recommend.rules_rec import RulesRec

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = 1000
RUNS = [("confidence", "conf", 0.0), ("conviction", "conviction", 0.0),
        ("cosine", "cosine", 0.0), ("jaccard", "jaccard", 0.0), ("lift", "conf", 1.0)]

cfg = load_config("sample")
lab = Lab(cfg)
sel = lab.selected()
variant, k = sel["variant"], lab.k


def per_user(rec, es, cat):
    pu = evaluate(rec, es, cat, k, backfill=True)["backfill"][1]
    tier = cat.pop_tier.to_numpy()
    th, tn = [], []
    for obs, hid in zip(es.observed, es.hidden):
        recs, _ = rec.recommend(obs, k)
        tail = hid[tier[hid] == "tail"]
        tn.append(len(tail))
        th.append(int(np.isin(tail, recs[recs >= 0]).sum()))
    pu["tail_hits"], pu["n_tail"] = th, tn
    return pu


def boot(a, b, seed):
    """Paired bootstrap over readers: mean differences and micro tail recall difference."""
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    out = {}
    for col in ("recall", "ndcg", "pop_pct"):
        d = (a[col].to_numpy() - b[col].to_numpy())
        d = np.nan_to_num(d)
        bs = d[idx].mean(axis=1)
        out[col] = (d.mean(), *np.percentile(bs, [2.5, 97.5]))
    dh = (a.tail_hits - b.tail_hits).to_numpy()
    nt = a.n_tail.to_numpy()
    bs = dh[idx].sum(axis=1) / nt[idx].sum(axis=1)
    out["tail_recall"] = (dh.sum() / nt.sum(), *np.percentile(bs, [2.5, 97.5]))
    return out


rows, example = [], None
for seed in cfg["seeds"]:
    c = lab.ctx(seed, variant, sel["cap"])
    rules = lab.rules(seed, variant=variant, cap=sel["cap"], s=sel["support"], zmax=_zmax(sel))
    es = lab.es("val", seed)
    models = {lab_: RulesRec(rules, beta=b, agg="max", max_ante=sel["max_ante"], measure=m,
                             name=f"AR_{lab_}").fit(c) for lab_, m, b in RUNS}
    pus = {name: per_user(m, es, c.catalog) for name, m in models.items()}
    base = pus["confidence"]
    for name, pu in pus.items():
        r = {"seed": seed, "measure": name, "n_users": len(pu),
             "recall@10": pu.recall.mean(), "ndcg@10": pu.ndcg.mean(), "pop_pct": pu.pop_pct.mean(),
             "tail_recall": pu.tail_hits.sum() / pu.n_tail.sum()}
        if name != "confidence":
            for col, (d, lo, hi) in boot(pu, base, 1000 + seed).items():
                r[f"d_{col}"], r[f"d_{col}_lo"], r[f"d_{col}_hi"] = d, lo, hi
        rows.append(r)
        print(f"seed {seed} {name:11s} R@10={r['recall@10']:.4f}", flush=True)
    if seed == 0:  # one example reader where the lists differ
        cat = c.catalog
        for obs in es.observed:
            if not 6 <= len(obs) <= 12:
                continue
            lists = {n: m.recommend(obs, k)[0][:5] for n, m in models.items()}
            if len({tuple(v) for v in lists.values()}) >= 4:
                example = (obs, lists, cat)
                break

df = pd.DataFrame(rows)
df.to_csv(OUT / "x6_effects_by_seed.csv", index=False)

# seed-averaged table + how many seeds have a CI excluding zero, in the same direction
cols = ["recall@10", "ndcg@10", "pop_pct", "tail_recall"]
alt = df[df.measure != "confidence"]
summary = df.groupby("measure", sort=False)[cols].mean()
for col in ("recall", "ndcg", "pop_pct", "tail_recall"):
    summary[f"Δ{col}"] = alt.groupby("measure", sort=False)[f"d_{col}"].mean()
    sig = alt.assign(s=np.sign(alt[f"d_{col}_lo"]) == np.sign(alt[f"d_{col}_hi"]))
    summary[f"sig_{col}"] = sig.groupby("measure", sort=False).s.sum().astype("Int64")
summary.to_csv(OUT / "x6_effects_summary.csv")
pd.set_option("display.width", 250)
print("\n== seed-averaged; Δ vs confidence-max; sig_* = seeds (of 3) whose 95% CI excludes 0")
print(summary.round(4).to_string())
print("\n== per-seed deltas with 95% CI")
for _, r in alt.iterrows():
    print(f"s{r.seed} {r.measure:10s} " + "  ".join(
        f"{c}={r[f'd_{c}']:+.4f} [{r[f'd_{c}_lo']:+.4f},{r[f'd_{c}_hi']:+.4f}]"
        for c in ("recall", "ndcg", "pop_pct", "tail_recall")))

if example:
    obs, lists, cat = example
    t = cat.set_index("item_idx")
    lines = ["# Example validation reader (seed 0)", "", "**History:**", ""]
    lines += [f"- {t.title[i]}" for i in obs]
    for n, li in lists.items():
        lines += ["", f"**{n}** top-5:", ""]
        lines += [f"{j+1}. {t.title[i]}  (pop rank {i+1}, {t.pop_tier[i]})" for j, i in enumerate(li) if i >= 0]
    (OUT / "x6_example.md").write_text("\n".join(lines))
    print("\n" + "\n".join(lines))

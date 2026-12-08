"""The ONE sealed-test evaluation of the X7/X8 finalists (popularity-penalising recommenders). Refuses to run twice.

Finalists, fixed from validation results BEFORE the test set was opened (X7, X8/X8b, discovery test):
  tiered              conviction fills 4 popular / 3 mid / 3 niche slots (X7, no series slot)
  hybrid_max_tiered   conviction fills popular + mid, PPMI-SVD (max over liked books) fills niche (X8b)
References (not candidates):
  conviction          plain smoothed-conviction top-10 (the score the finalists build on)
  confidence          plain confidence top-10 = the group's AR_best rules, here with the same
                      "exclude everything already read" rule as the finalists
Not tested, because they already lost on validation: the series slot, lift, cosine/phi, summed embeddings.

Setup mirrors `gmba final` (experiments.final_test): seed-0 training readers and rules, the selected rule
configuration, the sealed test hold-out (seed 0). PPMI-SVD settings are the X8 pre-set ones (dim 128,
smoothing 0.75, eigenvalue weight 0.5), fitted on the same seed-0 training baskets.

Metrics: hit@10, recall@10, tail recall (pooled, bottom 80 % of the catalog), recommended-book popularity
percentile, catalog coverage, and the stricter discovery hit (hidden liked books that are the next book of a
series already on the shelf are removed; readers left with no targets are excluded).
Paired bootstrap over readers (1,000 resamples): tiered vs conviction, hybrid vs conviction, hybrid vs tiered.

Dry run:   python -m gmba.final_x7x8 --profile sample --check   (validation readers; must reproduce X7/X8)
Run once:  python -m gmba.final_x7x8 --profile sample
Writes:    docs/results/<profile>/final_x7x8.csv, final_x7x8_vs.csv, FINAL_TEST_X7X8_LOCK.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time

import numpy as np
import pandas as pd

from .config import META, ROOT, load_config
from .evaluate.runner import EvalSet
from .evaluate.stats import paired_bootstrap
from .experiments import Lab, _zmax
from .recommend.ppmi_svd import PPMISVD
from .recommend.rules_rec import RulesRec
from .recommend.tiered import TieredConviction, reader_histories
from .split import load_holdout
from .x8_ppmi import _boot_diff, slot_fill

FINALISTS = {  # name: (tiers on?, scorer per tier (popular, mid, niche), scorer for leftover slots)
    "confidence": (False, None, "conf"),
    "conviction": (False, None, "conv"),
    "tiered": (True, ("conv", "conv", "conv"), "conv"),
    "hybrid_max_tiered": (True, ("conv", "conv", "ppmi_max"), "conv"),
}
COMPARISONS = [("tiered", "conviction"), ("hybrid_max_tiered", "conviction"), ("hybrid_max_tiered", "tiered")]
N_BOOT = 1000


def _embedding(lab: Lab, c, seed: int) -> PPMISVD:
    """PPMI-SVD on the seed's TRAIN baskets, cached so the dry run and the test run share one fit."""
    cache = lab.P.runs / f"final_x7x8_ppmi_s{seed}.npz"
    m = PPMISVD(dim=128, agg="max", seed=seed)
    if cache.exists():
        z = np.load(cache)
        m.U, m.S, m.info = z["U"], z["S"], {"cached": str(cache)}
        return m.set_factors(m.U, m.S)
    m.fit(c)
    np.savez(cache, U=m.U, S=m.S)
    return m


def final_x7x8(lab: Lab, force: bool = False, check: bool = False) -> pd.DataFrame:
    """check=True: dry run on the seed-0 validation readers (no test data, no lock) to confirm the code
    reproduces X7/X8 before the one test run."""
    lock = lab.P.reports / "FINAL_TEST_X7X8_LOCK.json"
    if not check and lock.exists() and not force:
        raise SystemExit(f"X7/X8 final test already run ({lock}). Use --force only with a logged reason.")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "src/gmba"], capture_output=True, text=True, cwd=ROOT).stdout
    if dirty.strip() and not check:
        raise SystemExit("Commit src/gmba first: the lock must name the exact code that produced the test numbers.")
    sel = lab.selected()
    if not check:
        lock.write_text(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "git_sha": sha, "selected": sel,
                                    "finalists": list(FINALISTS), "comparisons": COMPARISONS}, indent=2))
    t0 = time.perf_counter()
    variant, seed, k = sel.get("variant", "pos"), 0, lab.k
    c = lab.ctx(seed, variant, sel["cap"])
    cat = c.catalog
    rules = lab.rules(seed, variant=variant, cap=sel["cap"], s=sel["support"], zmax=_zmax(sel))
    reads = np.asarray(lab.ctx(seed, "read", False).baskets.X.sum(axis=0)).ravel()
    conv = RulesRec(rules, agg="max", max_ante=sel["max_ante"], measure="conviction").fit(c)
    conf = RulesRec(rules, agg="max", max_ante=sel["max_ante"], measure="conf").fit(c)
    ref = TieredConviction(conv, reads, tiers=True)
    ppmi = _embedding(lab, c, seed)
    print(f"fitted in {time.perf_counter() - t0:.0f}s {ppmi.info}", flush=True)
    scorers = {"conv": conv, "conf": conf, "ppmi_max": ppmi}

    es = lab.es("val", seed) if check else EvalSet.from_holdout(load_holdout(lab.cfg, "test", seed, final=True))
    split = "val" if check else "test"
    uw = pd.read_parquet(lab.P.processed / "user_work.parquet", columns=["user_id", "work_key", "is_read", "rating"])
    uw = uw[uw.is_read == 1]
    wm = pd.read_parquet(META / "works_meta.parquet", columns=["work_key", "title", "author_id"])
    nxt, readers = reader_histories(uw, wm, cat, es)
    tail = (cat.pop_tier == "tail").to_numpy()
    n_cat = len(cat)
    cols = ("hit", "recall", "tail_hits", "n_tail", "pop_pct", "has_t", "disc", "easy_hit")
    rows = {v: {m: [] for m in cols} for v in FINALISTS}
    recs_all = {v: [] for v in FINALISTS}
    for obs, hid, (read, shist) in zip(es.observed, es.hidden, readers):
        shelf = {}
        for sid, pos, _ in shist:
            shelf.setdefault(sid, set()).add(pos)
        easy = np.array([bool(shelf.get(nxt.item_sid.get(h))) and (nxt.item_pos.get(h, 0) - 1) in shelf.get(nxt.item_sid.get(h), set())
                         for h in hid.tolist()], dtype=bool)
        targets = hid[~easy]
        S = {n_: m.scores(obs) for n_, m in scorers.items()}
        for s in S.values():
            s[read] = 0.0
        for v, (tiers, per_tier, rest) in FINALISTS.items():
            recs = slot_fill(S, ref, tiers, per_tier, rest, read, k)
            inl = np.isin(recs, hid)
            r = rows[v]
            r["hit"].append(float(inl.any()))
            r["recall"].append(inl.sum() / min(k, len(hid)))
            r["tail_hits"].append(int((inl & tail[recs]).sum()))
            r["n_tail"].append(int(tail[hid].sum()))
            r["pop_pct"].append(float((1 - recs / n_cat).mean()))
            r["has_t"].append(len(targets) > 0)
            r["disc"].append(float(np.isin(recs, targets).any()))
            r["easy_hit"].append(float(np.isin(recs, hid[easy]).any()))
            recs_all[v].append(recs)
    rows = {v: {m: np.asarray(x) for m, x in r.items()} for v, r in rows.items()}

    summary = []
    for v, r in rows.items():
        t = r["has_t"]
        summary.append({"model": v, "split": split, "n_users": len(r["hit"]), "hit@10": r["hit"].mean(),
                        "recall@10": r["recall"].mean(), "tail_recall": r["tail_hits"].sum() / r["n_tail"].sum(),
                        "rec_pop_percentile": r["pop_pct"].mean(),
                        "coverage": len(np.unique(np.concatenate(recs_all[v]))) / n_cat,
                        "discovery_hit": r["disc"][t].mean(), "discovery_users": int(t.sum()),
                        "easy_book_hit": r["easy_hit"].mean()})
    df = pd.DataFrame(summary)
    vs = []
    for a, b in COMPARISONS:
        d = _boot_diff(rows[a], rows[b], N_BOOT, seed)
        t = rows[a]["has_t"]
        dd = paired_bootstrap(rows[a]["disc"][t], rows[b]["disc"][t], N_BOOT, seed)
        d["discovery_hit"] = (dd["diff"], dd["ci_lo"], dd["ci_hi"])
        for m, (pt, lo, hi) in d.items():
            vs.append({"model": a, "vs": b, "metric": m, "diff": pt, "ci_lo": lo, "ci_hi": hi})
    vs = pd.DataFrame(vs)
    tag = "_check" if check else ""
    df.to_csv(lab.P.reports / f"final_x7x8{tag}.csv", index=False)
    vs.to_csv(lab.P.reports / f"final_x7x8{tag}_vs.csv", index=False)
    if not check:
        meta = json.loads(lock.read_text())
        meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        lock.write_text(json.dumps(meta, indent=2))
    print(f"done in {time.perf_counter() - t0:.0f}s", flush=True)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", default="sample")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", action="store_true", help="dry run on validation readers; no test data, no lock")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    df = final_x7x8(Lab(load_config(a.profile)), a.force, a.check)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

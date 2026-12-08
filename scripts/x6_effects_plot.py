"""Forest plot: change vs the selected confidence-max model, 95% paired bootstrap CI, one line per seed."""
import sys
from pathlib import Path

import pandas as pd

from gmba import viz
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
df = pd.read_csv(out / "x6_effects_by_seed.csv")
df = df[df.measure != "confidence"]
# same colours as x6_measures.png; lift sits apart with a gap (its hue is close to the others)
rows = [("conviction", 2), ("cosine", 3), ("jaccard", 4), ("lift", 1)]
ypos = {"conviction": 3.6, "cosine": 2.6, "jaccard": 1.6, "lift": 0}
panels = [("recall", "Δ Recall@10"), ("ndcg", "Δ nDCG@10"),
          ("pop_pct", "Δ popularity percentile\n(lower = less popular lists)"),
          ("tail_recall", "Δ tail recall\n(bottom 80 % of catalog)")]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
for ax, (col, title) in zip(axes, panels):
    ax.axvline(0, color=viz.INK2, lw=1, ls="--", zorder=1)
    for name, ci in rows:
        d = df[df.measure == name].sort_values("seed")
        for j, (_, r) in enumerate(d.iterrows()):
            y = ypos[name] + (1 - j) * 0.22
            ax.hlines(y, r[f"d_{col}_lo"], r[f"d_{col}_hi"], color=viz.SERIES[ci], lw=2, zorder=2)
            ax.plot(r[f"d_{col}"], y, "o", ms=6, color=viz.SERIES[ci], mec=viz.SURFACE, mew=1.5, zorder=3)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(list(ypos.values()), list(ypos.keys()))
axes[0].set_ylim(-0.6, 4.2)
fig.suptitle("Change vs. confidence (the selected model): 95 % paired bootstrap CI, one line per seed",
             fontsize=11, color=viz.INK2, y=1.04)
viz.save(fig, out / "x6_effects.png")
print(out / "x6_effects.png")

"""Small helpers shared by every submission notebook.

They do three things, so the notebooks can stay short:
  1. find the project folder and make the project code (src/gmba) importable,
  2. load the saved experiment results (docs/results/sample/*.csv),
  3. draw the same few kinds of chart in the same style.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Where things are
# ---------------------------------------------------------------------------
def find_project_root() -> Path:
    """Walk up from the current folder until we find the one that contains src/gmba."""
    folder = Path.cwd()
    while not (folder / "src" / "gmba").exists():
        if folder == folder.parent:
            raise FileNotFoundError("Could not find the project folder (the one containing src/gmba).")
        folder = folder.parent
    # muslim/src is a link to the real project's src folder, so follow it back to the real project
    return (folder / "src").resolve().parent


ROOT = find_project_root()
sys.path.insert(0, str(ROOT / "src"))                # lets the notebooks do `from gmba... import ...`
RESULTS = ROOT / "docs" / "results" / "sample"       # every experiment saved its results here
DATA = ROOT / "data" / "processed" / "sample"        # cleaned data for the 3% sample


def load_result(file_name: str) -> pd.DataFrame:
    """Read one saved results table, e.g. load_result('w3_models.csv')."""
    return pd.read_csv(RESULTS / file_name)


# ---------------------------------------------------------------------------
# 2. How tables are shown
# ---------------------------------------------------------------------------
pd.set_option("display.float_format", "{:,.3f}".format)   # 3 decimals is enough for every score here
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)


# ---------------------------------------------------------------------------
# 3. Charts
# ---------------------------------------------------------------------------
BLUE = "#2a78d6"     # what we kept / the best result
ORANGE = "#eb6834"   # what we tried and dropped
GREY = "#a8a6a0"     # reference points (baselines, validation next to test, ...)

plt.rcParams.update({
    "figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "axes.titleweight": "bold", "font.size": 11,
})


def bar_chart(labels, values, title, xlabel, colors=None, number_format="{:.3f}"):
    """Horizontal bars, one per label, with the value written at the end of each bar."""
    if colors is None:
        colors = [BLUE] * len(values)
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(values) + 1.2))
    bars = ax.barh(labels, values, color=colors)
    for bar, value in zip(bars, values):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, " " + number_format.format(value), va="center")
    ax.invert_yaxis()                                  # first label at the top
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    plt.show()


def two_bar_chart(labels, first, second, first_name, second_name, title, ylabel, ylim=None):
    """Two bars per label side by side (for example training vs validation, or validation vs test)."""
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - 0.2, first, width=0.4, color=GREY, label=first_name)
    bars = ax.bar(x + 0.2, second, width=0.4, color=BLUE, label=second_name)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.3f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels, rotation=20, ha="right")
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    plt.show()


def kept_or_dropped(names, kept):
    """Colour list for bar_chart: blue for the names in `kept`, orange for everything else."""
    return [BLUE if name in kept else ORANGE for name in names]

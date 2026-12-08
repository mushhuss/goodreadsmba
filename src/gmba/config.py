"""Configuration, paths and DuckDB connection factory.

Two profiles share all code: ``full`` (the complete dataset) and ``sample``
(a fixed random subset of users for fast development). Each profile writes
to its own interim/processed/runs folders so they never mix.
"""
from __future__ import annotations

import copy
import shutil
from dataclasses import dataclass
from pathlib import Path

import duckdb
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
META = ROOT / "data" / "interim" / "meta"  # metadata is profile-independent

RAW_FILES = {
    "interactions": RAW / "goodreads_interactions.csv",
    "book_id_map": RAW / "book_id_map.csv",
    "user_id_map": RAW / "user_id_map.csv",
    "books": RAW / "goodreads_books.json.gz",
    "works": RAW / "goodreads_book_works.json.gz",
    "genres": RAW / "goodreads_book_genres_initial.json.gz",
    "series": RAW / "goodreads_book_series.json.gz",
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@dataclass
class Paths:
    profile: str

    @property
    def interim(self) -> Path:
        return ROOT / "data" / "interim" / self.profile

    @property
    def processed(self) -> Path:
        return ROOT / "data" / "processed" / self.profile

    @property
    def sealed(self) -> Path:
        return self.processed / "sealed"

    @property
    def runs(self) -> Path:
        return ROOT / "runs" / self.profile

    @property
    def reports(self) -> Path:
        # committed evidence: docs/results (full) and docs/results/sample
        return ROOT / "docs" / "results" if self.profile == "full" else ROOT / "docs" / "results" / self.profile

    @property
    def figures(self) -> Path:
        return ROOT / "docs" / "figures" if self.profile == "full" else ROOT / "docs" / "figures" / self.profile

    @property
    def artifacts(self) -> Path:
        return ROOT / "artifacts" / self.profile

    def ensure(self) -> "Paths":
        for p in (META, self.interim, self.processed, self.sealed, self.runs,
                  self.reports, self.figures, self.artifacts):
            p.mkdir(parents=True, exist_ok=True)
        return self


def load_config(profile: str = "full") -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    if profile != "full":
        cfg = _merge(cfg, yaml.safe_load((ROOT / "configs" / f"{profile}.yaml").read_text()))
    cfg["profile"] = profile
    cfg["paths"] = Paths(profile).ensure()
    return cfg


def connect(cfg: dict) -> duckdb.DuckDBPyConnection:
    tmp = ROOT / "data" / "duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{cfg['duckdb']['memory_limit']}'")
    con.execute(f"SET threads={cfg['duckdb']['threads']}")
    con.execute(f"SET temp_directory='{tmp}'")
    con.execute("SET preserve_insertion_order=false")
    try:
        con.execute("SET enable_progress_bar=false")
    except duckdb.Error:          # inside Jupyter without ipywidgets DuckDB refuses this setting; harmless
        pass
    return con


def require_free_disk(gb: float) -> None:
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < gb:
        raise SystemExit(
            f"Only {free:.1f} GB free disk; this stage needs ~{gb:.0f} GB. "
            "Free space (e.g. ~/Library/Caches) and re-run."
        )

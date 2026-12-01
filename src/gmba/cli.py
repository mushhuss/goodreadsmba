"""Command line: python -m gmba [--profile sample|full] <stage> [...]

Stages in order: ingest inspect metadata preprocess split eda x0 x1 x2 x3 x4 x5 interp w34data w3 w4 final bundle
`all` runs everything up to (not including) `final`.
  w34data  Weeks 3-4 data: integrated book metadata, histories, want-to-read shelves, rating hold-outs
  w3       Model A (rating prediction) experiments + robustness over seeds
  w4       Model B (top-N) experiments, rank fusion, learning-to-rank + robustness over seeds
"""
from __future__ import annotations

import argparse
import json
import time

from .config import load_config

PIPELINE = ["ingest", "metadata", "inspect", "preprocess", "split", "eda",
            "x0", "x1", "x2", "x3", "x4", "x5", "interp", "w34data", "w3", "w4"]


def run_stage(cfg: dict, stage: str, lab=None, force: bool = False):
    from . import catalog, eda, ingest, inspect_data, metadata, preprocess, split
    from .experiments import EXPERIMENTS, Lab, final_test
    if stage == "ingest":
        return ingest.run(cfg)
    if stage == "inspect":
        return inspect_data.run(cfg)
    if stage == "metadata":
        return metadata.run(cfg)
    if stage == "preprocess":
        return preprocess.run(cfg)
    if stage == "split":
        rep = {"partition": split.partition_users(cfg)}
        for s in cfg["seeds"]:
            rep[f"catalog_s{s}"] = catalog.build_catalog(cfg, s)
            rep[f"holdouts_s{s}"] = split.build_holdouts(cfg, s)
        return rep
    if stage == "eda":
        return eda.run(cfg)
    if stage == "w34data":
        from .w34 import bookmeta, data
        return {"integration": bookmeta.build(cfg), **{f"s{s}": data.build(cfg, s) for s in cfg["seeds"]}}
    if stage == "w3":
        from .w34 import exp_w3
        rep = exp_w3.run(cfg, cfg["seeds"][0])
        exp_w3.robustness(cfg, cfg["seeds"][1:])
        return rep
    if stage == "w4":
        from .w34 import exp_w4
        rep = exp_w4.run(cfg, cfg["seeds"][0])
        exp_w4.robustness(cfg, cfg["seeds"][1:])
        return rep
    lab = lab or Lab(cfg)
    if stage in EXPERIMENTS:
        res = EXPERIMENTS[stage](lab)
        return res if isinstance(res, dict) else f"{len(res)} rows"
    if stage == "final":
        return f"{len(final_test(lab, force))} rows"
    if stage == "bundle":
        from .artifacts import build_bundle
        return str(build_bundle(lab))
    raise SystemExit(f"unknown stage {stage}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gmba")
    ap.add_argument("--profile", default="full")
    ap.add_argument("--force", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for s in PIPELINE + ["final", "bundle", "all"]:
        sub.add_parser(s)
    r = sub.add_parser("recommend", help="recommend from a Goodreads library export CSV")
    r.add_argument("export_csv")
    r.add_argument("-k", type=int, default=10)
    r.add_argument("--no-sequels", action="store_true", help="hide books from series you already read")
    args = ap.parse_args(argv)
    cfg = load_config(args.profile)
    if args.cmd == "recommend":
        from .artifacts import recommend_from_export
        for line in recommend_from_export(cfg, args.export_csv, args.k, args.no_sequels):
            print(line)
        return
    stages = PIPELINE if args.cmd == "all" else [args.cmd]
    lab = None
    for st in stages:
        t0 = time.perf_counter()
        if st.startswith("x") or st == "interp":
            from .experiments import Lab
            lab = lab or Lab(cfg)
        res = run_stage(cfg, st, lab, args.force)
        log = {"stage": st, "seconds": round(time.perf_counter() - t0, 1)}
        print(json.dumps(log), flush=True)
        (cfg["paths"].runs / "stage_log.jsonl").open("a").write(json.dumps({**log, "time": time.strftime("%F %T")}) + "\n")
        if isinstance(res, dict):
            print(json.dumps(res, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()

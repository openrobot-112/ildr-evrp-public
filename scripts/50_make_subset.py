# -*- coding: utf-8 -*-
"""Build a documented, deterministically selected subset of instances (and,
optionally, their per-decision log rows) for release alongside the paper.

Why a subset rather than everything: the complete instance set and the full
logs are retained by the authors for ongoing work and provided on request.
What is released is a sample large enough to inspect the format, the scale and
the event structure, plus a manifest that pins exactly which instances were
taken and how they were chosen.

Selection is deterministic and content-addressed: instances are ordered by
sha256(instance_id) and the first N per dataset are taken. This prevents
cherry-picking, and it lets a reviewer verify that the subset is a fair sample
rather than a flattering one.

Usage
-----
    python scripts/50_make_subset.py --instances data/instances \
        --per-dataset 4 --out data/subset
    python scripts/50_make_subset.py --instances data/instances \
        --logs results/per_decision_logs/lade.csv --max-log-rows 5000

The output directory is self-contained: instances/, logs/, MANIFEST.json.
The manifest records the selection rule, so a recipient can check that the sample was not cherry-picked.
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import sha256_file

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load_instance(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_instance(inst, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(inst, fh, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default=os.path.join(ROOT, "data", "instances"),
                    help="directory searched recursively for *.json or *.json.gz")
    ap.add_argument("--logs", default=None, help="optional per-decision log CSV")
    ap.add_argument("--per-dataset", type=int, default=4)
    ap.add_argument("--no-stratify", action="store_true",
                    help="disable severity/setting stratification and take a plain hash-ordered slice")
    ap.add_argument("--max-log-rows", type=int, default=5000)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "subset"))
    ap.add_argument("--seed", type=int, default=20261020)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.instances, "**", "*.json"), recursive=True)
                   + glob.glob(os.path.join(args.instances, "**", "*.json.gz"), recursive=True))
    if not paths:
        sys.exit("no instances found under %s (run 10_/20_/30_ first)" % args.instances)

    # group by dataset, order by content hash, take the first N per dataset
    by_ds = {}
    for p in paths:
        inst = load_instance(p)
        by_ds.setdefault(inst["dataset"], []).append((p, inst))
    picked = []
    for ds in sorted(by_ds):
        items = by_ds[ds]
        items.sort(key=lambda x: hashlib.sha256(x[1]["instance_id"].encode()).hexdigest())
        if args.no_stratify:
            picked.extend(items[:args.per_dataset])
            continue
        # stratify so that the pack covers every severity (and event setting, if recorded)
        strata = {}
        for it in items:
            key = (it[1].get("severity", "na"), it[1].get("event_setting", "na"))
            strata.setdefault(key, []).append(it)
        quota = max(1, args.per_dataset // max(1, len(strata)))
        chosen, rest = [], []
        for key in sorted(strata):
            chosen.extend(strata[key][:quota])
            rest.extend(strata[key][quota:])
        # top up to the per-dataset budget, still in hash order
        short = args.per_dataset - len(chosen)
        if short > 0:
            chosen.extend(rest[:short])
        picked.extend(chosen[:args.per_dataset])
    picked.sort(key=lambda x: x[1]["instance_id"])

    os.makedirs(args.out, exist_ok=True)
    manifest = {"selection_rule": ("sha256(instance_id) ascending within each severity stratum, "
                                   "quota = per_dataset / strata"),
                "per_dataset": args.per_dataset, "generator_seed": args.seed,
                "stratified": not args.no_stratify, "instances": [], "logs": None}

    for path, inst in picked:
        name = inst["dataset"] + "__" + inst["instance_id"].replace("/", "_") + ".json.gz"
        out = os.path.join(args.out, "instances", name)
        write_instance(inst, out)
        manifest["instances"].append({
            "instance_id": inst["instance_id"],
            "dataset": inst["dataset"],
            "source": inst.get("source", "unknown"),
            "severity": inst.get("severity"),
            "summary": inst.get("summary"),
            "file": os.path.relpath(out, args.out),
            "sha256": sha256_file(out),
        })
        print("picked %-58s %s" % (inst["instance_id"], inst.get("summary")))

    if args.logs:
        ids = {d["instance_id"] for d in manifest["instances"]}
        out_csv = os.path.join(args.out, "logs", "subset_per_decision_log.csv")
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        kept = 0
        with open(args.logs, newline="", encoding="utf-8") as fh, \
                open(out_csv, "w", newline="", encoding="utf-8") as gh:
            r = csv.DictReader(fh)
            w = csv.DictWriter(gh, fieldnames=r.fieldnames)
            w.writeheader()
            for row in r:
                if row.get("instance_id") in ids and kept < args.max_log_rows:
                    w.writerow(row)
                    kept += 1
        manifest["logs"] = {"file": os.path.relpath(out_csv, args.out),
                            "rows": kept, "max_rows": args.max_log_rows,
                            "sha256": sha256_file(out_csv)}
        print("log rows kept:", kept)
    else:
        print("no --logs given: the bundle carries instances only; logs stay request-only")

    with open(os.path.join(args.out, "MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)

    readme = """# Instance subset

{k} instances, taken from the full set by hashing the instance id and keeping the first
{n} per dataset. Sorting by hash means the sample is not curated: anyone can re-run the
selection and get the same files.

`MANIFEST.json` has the id, source, summary, sha256 and file name of every instance. The
"source" field says whether the instance came from the licensed data or from the bundled
demo source.

The complete instance set and the per-decision logs are not part of this subset; they are
available on reasonable request for non-commercial research.
""".format(n=args.per_dataset, k=len(manifest["instances"]),
           logs=("`logs/subset_per_decision_log.csv`" if manifest["logs"] else "no logs (request only)"))
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(readme)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

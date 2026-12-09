# -*- coding: utf-8 -*-
"""Step 3: add the event stream and write the final instance files.

Rules implemented (Section 4.1.1):
  * dynamic orders are withheld from the initial plan and released uniformly
    during the first 70% of an 8 h horizon;
  * road events follow a Poisson process (1 / 3 / 6 per hour for low / medium /
    high severity), last 10-30 min, multiply travel time by 1.2-1.5 / 1.5-2.0 /
    2.0-3.0, and spread over 5% / 15% / 40% of the network by breadth-first
    expansion from a seeded arc;
  * SOC anomalies occur at 0.5 / 1 / 2 events per vehicle-day with drops of
    0.02-0.05 / 0.05-0.10 / 0.10-0.20.

Usage: python scripts/30_generate_events.py [--severity high]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bfs_arcs, dump_json, load_json, rng, sha256_file

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "instance_generation.json"))
    ap.add_argument("--partial", default=os.path.join(ROOT, "data", "instances_partial"))
    ap.add_argument("--graphs", default=os.path.join(ROOT, "data", "graphs"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "data", "instances"))
    ap.add_argument("--representative", default=os.path.join(ROOT, "data", "representative"))
    ap.add_argument("--severity", default="high", choices=["low", "medium", "high"])
    args = ap.parse_args()

    cfg = load_json(args.config)
    ev = cfg["events"]
    horizon_s = int(ev["horizon_h"] * 3600)
    sev = args.severity

    for name in sorted(os.listdir(args.partial)):
        if not name.endswith(".json"):
            continue
        inst = load_json(os.path.join(args.partial, name))
        dataset = inst["dataset"]
        route_day = inst["route_day"]
        dcfg = cfg["datasets"][dataset]
        r = rng(cfg["generator_seed"] + 7)

        g = np.load(os.path.join(args.graphs, route_day + ".npz"))
        a, b, km = g["edge_a"], g["edge_b"], g["edge_km"]
        adj = {}
        for i, j in zip(a.tolist(), b.tolist()):
            adj.setdefault(int(i), []).append(int(j))
            adj.setdefault(int(j), []).append(int(i))
        edge_index = {n: k for k, n in enumerate(inst["nodes"])}

        # dynamic orders
        n_dyn = int(round(dcfg["dynamic_order_ratio"] * len(inst["orders"])))
        dyn_idx = r.choice(len(inst["orders"]), size=max(1, n_dyn), replace=False)
        for k, oi in enumerate(dyn_idx):
            inst["orders"][int(oi)]["dynamic"] = True
            inst["orders"][int(oi)]["release_s"] = int(round(
                r.uniform(0, ev["dynamic_release_window_fraction"] * horizon_s)))

        # road events
        rate = ev["traffic_events_per_hour"][sev]
        n_ev = int(r.poisson(rate * ev["horizon_h"]))
        events = []
        for e in range(n_ev):
            t0 = int(r.integers(0, max(1, int(0.9 * horizon_s))))
            dur = int(round(r.uniform(*ev["traffic_duration_min_uniform"]) * 60))
            mult = float(r.uniform(*ev["traffic_multiplier_by_severity"][sev]))
            seed_node = int(r.integers(0, len(inst["nodes"])))
            arcs = bfs_arcs(adj, [seed_node], ev["traffic_arc_share_by_severity"][sev])
            arc_pairs = sorted({(inst["nodes"][u], inst["nodes"][v]) for u, v in arcs})
            events.append({"t_s": t0, "type": "traffic", "duration_s": dur,
                           "multiplier": round(mult, 3), "arcs": arc_pairs})

        # SOC anomalies
        per_vd = ev["soc_events_per_vehicle_day"][sev]
        for veh in inst["vehicles"]:
            for _ in range(int(r.poisson(per_vd))):
                t0 = int(r.integers(0, horizon_s))
                drop = float(r.uniform(*ev["soc_drop_abs_by_severity"][sev]))
                events.append({"t_s": t0, "type": "soc", "vehicle": veh["id"],
                               "drop": round(drop, 4)})

        events.sort(key=lambda x: x["t_s"])
        inst["events"] = events
        inst["severity"] = sev
        inst["horizon_s"] = horizon_s
        inst["network"] = {
            "nodes": inst["nodes"],
            "edges": [{"u": inst["nodes"][int(i)], "v": inst["nodes"][int(j)], "km": round(float(w), 4)}
                      for i, j, w in zip(a, b, km)],
            "circuity_factor": cfg["network"]["circuity_factor"],
            "nominal_speed_km_h": cfg["network"]["nominal_speed_km_h"],
        }
        inst["summary"] = {
            "orders_total": len(inst["orders"]),
            "orders_dynamic": int(sum(1 for o in inst["orders"] if o["dynamic"])),
            "vehicles": len(inst["vehicles"]),
            "stations": len(inst["stations"]),
            "traffic_events": int(sum(1 for e in events if e["type"] == "traffic")),
            "soc_events": int(sum(1 for e in events if e["type"] == "soc")),
        }
        inst["instance_id"] = "%s/%s/%s" % (dataset, route_day, sev)
        out = os.path.join(args.outdir, dataset, route_day + "_" + sev + ".json")
        dump_json(inst, out)
        rep = os.path.join(args.representative, dataset + "_mixed_" + sev + ".json.gz")
        os.makedirs(args.representative, exist_ok=True)
        with gzip.open(rep, "wt", encoding="utf-8") as fh:
            json.dump(inst, fh, indent=1)
        print("%-26s %-5s orders=%d dyn=%d traffic=%d soc=%d -> %s"
              % (route_day, sev, inst["summary"]["orders_total"], inst["summary"]["orders_dynamic"],
                 inst["summary"]["traffic_events"], inst["summary"]["soc_events"], os.path.basename(out)))


if __name__ == "__main__":
    main()

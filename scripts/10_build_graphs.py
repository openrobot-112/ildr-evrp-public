# -*- coding: utf-8 -*-
"""Step 1: build the spatial proxy graph and the distance matrix.

Rules implemented (Section 4.1.1):
  * every node is joined to its 8 nearest neighbours by geodesic distance;
  * disconnected components are joined through the shortest inter-component link;
  * distances are multiplied by the circuity factor (1.25);
  * nominal speed 30 km/h converts distance to base travel time.

Usage: python scripts/10_build_graphs.py [--config configs/instance_generation.json]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import dump_json, haversine_matrix, knn_edges, load_json, shortest_paths

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def connect_components(n, a, b, d_km):
    """Join disconnected components through their shortest inter-component link."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in zip(a, b):
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[ri] = rj
    comps = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(i)
    keys = list(comps)
    if len(keys) == 1:
        return a, b
    ai = list(a)
    bi = list(b)
    while len(keys) > 1:
        best = None
        for x in range(len(keys)):
            for y in range(x + 1, len(keys)):
                gx, gy = comps[keys[x]], comps[keys[y]]
                sub = d_km[np.ix_(gx, gy)]
                k = int(np.argmin(sub))
                i, j = gx[k // len(gy)], gy[k % len(gy)]
                if best is None or sub.flat[k] < best[0]:
                    best = (float(sub.flat[k]), i, j, x, y)
        _, i, j, x, y = best
        ai.append(i)
        bi.append(j)
        parent[find(keys[y])] = find(keys[x])
        keys[x] = keys[x]
        merged = comps.pop(keys[y])
        comps[keys[x]].extend(merged)
        keys.pop(y)
        keys = list(comps)
    return np.asarray(ai), np.asarray(bi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "instance_generation.json"))
    ap.add_argument("--source", default=os.path.join(ROOT, "data", "demo", "source_routedays_demo.csv"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "data", "graphs"))
    args = ap.parse_args()

    cfg = load_json(args.config)
    net = cfg["network"]
    df = pd.read_csv(args.source)
    for route_day, g in df.groupby("route_day"):
        lat = np.concatenate([[g["lat"].mean()], g["lat"].to_numpy()])
        lon = np.concatenate([[g["lon"].mean()], g["lon"].to_numpy()])
        ids = ["DEPOT"] + g["stop_id"].tolist()
        d_geo = haversine_matrix(lat, lon)
        a, b, _ = knn_edges(d_geo, net["k_nearest"])
        a, b = connect_components(len(ids), a, b, d_geo)
        w = haversine_matrix(lat, lon)[a, b] * net["circuity_factor"]
        D = shortest_paths(len(ids), a, b, w)
        if not np.isfinite(D).all():
            raise RuntimeError("graph is not connected for %s" % route_day)
        out = os.path.join(args.outdir, route_day.replace("/", "_") + ".npz")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez_compressed(out, ids=np.array(ids), lat=lat, lon=lon,
                            edge_a=a, edge_b=b, edge_km=w, dist_km=D)
        dump_json({"route_day": route_day, "nodes": len(ids), "edges": int(len(a)),
                   "radius_km": float(np.percentile(D, 95))},
                  os.path.join(args.outdir, route_day.replace("/", "_") + ".meta.json"))
        print("graph %-22s nodes=%4d edges=%5d p95_radius=%.2f km"
              % (route_day, len(ids), len(a), np.percentile(D, 95)))


if __name__ == "__main__":
    main()

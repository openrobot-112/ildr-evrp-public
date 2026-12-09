"""Shared utilities for the instance-construction pipeline.

No dependency beyond numpy. Each function implements a rule from Section 4.1.1.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np

R_EARTH_KM = 6371.0088


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, sort_keys=False)


def rng(seed):
    return np.random.Generator(np.random.PCG64(int(seed)))


def haversine_matrix(lat, lon):
    """Pairwise great-circle distance in km."""
    lat = np.radians(np.asarray(lat, dtype=float))
    lon = np.radians(np.asarray(lon, dtype=float))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2.0) ** 2
    return 2.0 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def knn_edges(d_km, k):
    """Undirected k-nearest-neighbour edges, returned as (i, j, km) arrays."""
    n = d_km.shape[0]
    k = int(min(k, n - 1))
    ii, jj = [], []
    for i in range(n):
        order = np.argsort(d_km[i])
        picked = 0
        for j in order:
            if j == i:
                continue
            ii.append(i)
            jj.append(int(j))
            picked += 1
            if picked >= k:
                break
    ii = np.asarray(ii)
    jj = np.asarray(jj)
    # symmetrise
    a = np.concatenate([ii, jj])
    b = np.concatenate([jj, ii])
    key = a * n + b
    _, first = np.unique(key, return_index=True)
    a, b = a[first], b[first]
    return a, b, d_km[a, b]


def shortest_paths(n, a, b, w):
    """Dense all-pairs shortest paths (Floyd-Warshall, vectorised over k)."""
    INF = 1e18
    D = np.full((n, n), INF)
    np.fill_diagonal(D, 0.0)
    D[a, b] = np.minimum(D[a, b], w)
    D[b, a] = np.minimum(D[b, a], w)
    for k in range(n):
        D = np.minimum(D, D[:, k][:, None] + D[k, :][None, :])
    return D


def kmedoids(points, k, seed, n_iter=60):
    """Greedy PAM build followed by swap improvement; deterministic given the seed."""
    r = rng(seed)
    n = len(points)
    k = int(min(k, n))
    # PAM BUILD
    chosen = [int(r.integers(0, n))]
    dmin = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < k:
        idx = int(np.argmax(dmin))
        chosen.append(idx)
        dmin = np.minimum(dmin, np.linalg.norm(points - points[idx], axis=1))
    chosen = np.asarray(chosen)
    # SWAP
    for _ in range(n_iter):
        improved = False
        for pos in range(k):
            cur = chosen.copy()
            best = None
            for cand in range(n):
                if cand in chosen:
                    continue
                trial = cur.copy()
                trial[pos] = cand
                cost = np.min(np.linalg.norm(points[:, None, :] - points[trial][None, :, :], axis=2), axis=1).sum()
                if best is None or cost < best[0]:
                    best = (cost, cand)
            if best is not None:
                base_cost = np.min(
                    np.linalg.norm(points[:, None, :] - points[chosen][None, :, :], axis=2), axis=1).sum()
                if best[0] < base_cost - 1e-9:
                    chosen[pos] = best[1]
                    improved = True
        if not improved:
            break
    return np.sort(chosen)


def traction_energy_kwh(distance_km, payload_kg, cfg, congestion_excess=0.0):
    e = cfg["energy_model"]
    return float(e["a_kwh_per_km"] * distance_km
                 + e["b_kwh_per_km_kg"] * payload_kg * distance_km
                 + e["c_kwh_per_km"] * distance_km * (1.0 + congestion_excess))


def charging_duration_h(soc_from, soc_to, cfg):
    """Two-segment approximation of Section 3.1."""
    f = cfg["fleet"]
    cap = f["battery_kwh"]
    eff = f["charging_efficiency"]
    p = f["charger_kw"]
    brk = f["taper_breakpoint_soc"]
    mult = f["taper_power_multiplier"]
    energy = max(0.0, (soc_to - soc_from) * cap)
    lo_end = min(soc_to, brk)
    low = max(0.0, (lo_end - soc_from) * cap)
    high = max(0.0, energy - low)
    return low / (p * eff) + high / (p * mult * eff)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bfs_arcs(adj, seeds, share):
    """Breadth-first expansion from seeded nodes until `share` of arcs is covered."""
    seen_nodes = set(seeds)
    frontier = list(seeds)
    arcs = []
    while frontier:
        nxt = []
        for u in frontier:
            for v in adj.get(u, ()):
                arcs.append((u, v))
                if v not in seen_nodes:
                    seen_nodes.add(v)
                    nxt.append(v)
        frontier = nxt
    total = sum(len(v) for v in adj.values()) / 2.0
    want = max(1, int(round(share * total)))
    if len(arcs) <= want:
        return arcs
    return arcs[:want]

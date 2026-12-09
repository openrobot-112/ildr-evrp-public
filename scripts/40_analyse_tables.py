#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Revision analyses for the Response to Reviewer (Round 2).

Produces every daggered value in the response letter from per-decision logs.

Log schema (one row per online decision, per method, per seed)
-------------------------------------------------------------
Required columns (aliases accepted, see ALIASES):
    instance_id        test instance = source route-day + event stream
    seed               matched repetition seed (1001-1030)
    method             algorithm name; ILDR-EVRP must appear verbatim
    decision_id        decision index within the episode
    protocol           'D' (deadline-controlled) or 'U' (unrestricted)
    budget_s           wall-clock budget for this decision (3, 8, 6, 16, ...)
    elapsed_s          wall-clock time consumed by this decision
    validated          1 if a validated plan was released, else 0
    deadline_miss      1 if the budget expired without a validated plan
    fallback           1 if global fallback was invoked for this decision
    expansion          1 if scope expansion was invoked
    feasible           1 if the released plan satisfies all hard constraints
    score              composite rescheduling score of the released plan
    delay_min          realized service lateness (min)
    energy_kwh         modeled energy consumption (kWh)
    distance_km        realized travel distance (km)
    edge_change        changed unexecuted edges / original edges
    modified_vehicles  vehicles with modified remaining route
    deferred_count     orders deferred at this decision
    rejected_count     orders terminally unserved at this decision
    completed_orders   orders served within the episode to this point

Optional columns, used only when present:
    scenario           wide_area | sparse_charging | dense_orders | ...
    fallback_outcome   full | partial | fail
    fallback_gain      score(released) - score(retained)
    coef_perturb       identifier of the energy-coefficient perturbation

Usage
-----
    python revised_analyses.py --make-sample /tmp/demo.csv
    python revised_analyses.py --logs /tmp/demo.csv --dataset lade --table all
    python revised_analyses.py --logs logs.csv --dataset lade --table metric_stats \
        --metrics delay,energy,feasibility,response_time

Outputs: one CSV per table in --outdir plus a human-readable summary on stdout.
Only numpy and pandas are required; no scipy.
"""

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

ILDR = "ILDR-EVRP"
BASELINES = ["Event-Global-ALNS", "HKGRL-AVNS", "TD-EVRPTW-ALNS"]
METRICS = {
    "delay": ("delay_min", "min", "Delivery delay (min)"),
    "energy": ("energy_kwh", "min", "Modeled energy (kWh)"),
    "feasibility": ("feasible", "max", "Feasibility rate (%)"),
    "response_time": ("elapsed_s", "min", "Response time (s)"),
}

ALIASES = {
    "instance_id": ["instance_id", "instance", "route_day", "inst"],
    "seed": ["seed", "run_seed", "rep"],
    "method": ["method", "algorithm", "algo"],
    "decision_id": ["decision_id", "decision", "step"],
    "protocol": ["protocol", "mode"],
    "budget_s": ["budget_s", "budget", "deadline_s", "time_budget_s"],
    "elapsed_s": ["elapsed_s", "runtime_s", "time_s", "response_time_s"],
    "validated": ["validated", "valid_plan"],
    "deadline_miss": ["deadline_miss", "miss", "timeout"],
    "fallback": ["fallback", "global_fallback"],
    "expansion": ["expansion", "scope_expansion"],
    "feasible": ["feasible", "is_feasible", "feasible_rate"],
    "score": ["score", "composite_score", "operational_score"],
    "delay_min": ["delay_min", "delay", "lateness_min"],
    "energy_kwh": ["energy_kwh", "energy", "modeled_energy_kwh"],
    "distance_km": ["distance_km", "distance", "dist_km"],
    "edge_change": ["edge_change", "edge_change_rate", "edge_change_pct"],
    "modified_vehicles": ["modified_vehicles", "mod_vehicles"],
    "deferred_count": ["deferred_count", "deferred", "deferrals"],
    "rejected_count": ["rejected_count", "rejected", "terminal_unserved"],
    "completed_orders": ["completed_orders", "completed", "served"],
    "scenario": ["scenario", "case", "severe_scenario"],
    "fallback_outcome": ["fallback_outcome", "outcome"],
    "fallback_gain": ["fallback_gain", "gain"],
    "coef_perturb": ["coef_perturb", "perturbation", "coef_set"],
}


# ----------------------------------------------------------------- statistics
def _betacf(a, b, x, itmax=200, eps=3e-16):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_pvalue(t, df):
    """Two-sided p-value of Student t."""
    if df <= 0:
        return float("nan")
    x = df / (df + t * t)
    return _betai(df / 2.0, 0.5, x)


def paired_t(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 3:
        return float("nan"), float("nan"), n
    sd = d.std(ddof=1)
    if sd == 0:
        return float("nan"), float("nan"), n
    t = d.mean() / (sd / math.sqrt(n))
    return t, t_pvalue(t, n - 1), n


def wilcoxon(d):
    """Normal-approximation signed-rank test with tie correction."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    n = len(d)
    if n < 6:
        return float("nan")
    order = np.argsort(np.abs(d))
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    absd = np.abs(d)
    uniq, inv, counts = np.unique(absd, return_inverse=True, return_counts=True)
    for k, c in enumerate(counts):
        if c > 1:
            idx = np.where(inv == k)[0]
            ranks[idx] = ranks[idx].mean()
    wplus = ranks[d > 0].sum()
    mu = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0
    var -= (counts ** 3 - counts).sum() / 48.0
    if var <= 0:
        return float("nan")
    z = (wplus - mu - 0.5 * np.sign(wplus - mu)) / math.sqrt(var)
    return 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def bootstrap_ci(d, n_boot=10000, alpha=0.05, seed=20261020):
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def cohen_dz(d):
    d = np.asarray(d, dtype=float)
    sd = d.std(ddof=1)
    return float("nan") if sd == 0 else float(d.mean() / sd)


# ----------------------------------------------------------------- data prep
def load_logs(path):
    df = pd.read_csv(path)
    lower = {c.lower().strip(): c for c in df.columns}
    rename = {}
    for canon, cands in ALIASES.items():
        for cand in cands:
            if cand.lower() in lower:
                rename[lower[cand.lower()]] = canon
                break
    df = df.rename(columns=rename)
    missing = [c for c in ("instance_id", "seed", "method", "score") if c not in df.columns]
    if missing:
        sys.exit("Missing required columns after alias resolution: %s\nFound: %s"
                 % (", ".join(missing), ", ".join(df.columns)))
    for c in ("budget_s", "elapsed_s", "delay_min", "energy_kwh", "distance_km",
              "edge_change", "modified_vehicles", "deferred_count", "rejected_count",
              "completed_orders", "fallback_gain"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("validated", "deadline_miss", "fallback", "expansion", "feasible", "rejected_count"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    if "protocol" in df.columns:
        df["protocol"] = df["protocol"].astype(str).str.upper().str[0]
    return df


def instance_means(df, value_cols):
    cols = ["instance_id", "method"] + value_cols
    keep = [c for c in cols if c in df.columns]
    g = df.groupby(["instance_id", "method"], observed=True)[
        [c for c in keep if c not in ("instance_id", "method")]].mean()
    return g.reset_index()


def paired(df, metric_col, baseline, direction="min", higher_is_better=False):
    """Per-instance paired difference ILDR-EVRP minus baseline."""
    m = instance_means(df, [metric_col])
    piv = m.pivot_table(index="instance_id", columns="method", values=metric_col)
    if ILDR not in piv.columns or baseline not in piv.columns:
        return None
    sub = piv[[ILDR, baseline]].dropna()
    if sub.empty:
        return None
    return (sub[ILDR] - sub[baseline]).to_numpy()


# ----------------------------------------------------------------- tables
def table_protocol_summary(df, dataset, n_boot=10000):
    d = df[df.get("protocol", "D") == "D"] if "protocol" in df.columns else df
    rows = []
    for method, g in d.groupby("method", observed=True):
        per = g.groupby("instance_id")["elapsed_s"].mean() if "elapsed_s" in g.columns else None
        all_t = g["elapsed_s"].to_numpy() if "elapsed_s" in g.columns else np.array([np.nan])
        dec = g.groupby("instance_id")["deadline_miss"].mean() if "deadline_miss" in g.columns else None
        rows.append({
            "dataset": dataset,
            "method": method,
            "decisions": len(g),
            "runtime_mean_s": round(float(np.nanmean(all_t)), 3),
            "runtime_median_s": round(float(np.nanmedian(all_t)), 3),
            "runtime_p95_s": round(float(np.nanpercentile(all_t, 95)), 3),
            "runtime_max_s": round(float(np.nanmax(all_t)), 3),
            "budget_s": round(float(g["budget_s"].median()), 2) if "budget_s" in g.columns else np.nan,
            "deadline_miss_pct": round(100.0 * float(dec.mean()), 2) if dec is not None else np.nan,
            "validated_plan_pct": round(100.0 * float(g["validated"].mean()), 2) if "validated" in g.columns else np.nan,
            "feasible_pct": round(100.0 * float(g["feasible"].mean()), 2) if "feasible" in g.columns else np.nan,
            "score_mean": round(float(g["score"].mean()), 4),
            "delay_mean_min": round(float(g["delay_min"].mean()), 2) if "delay_min" in g.columns else np.nan,
            "energy_mean_kwh": round(float(g["energy_kwh"].mean()), 2) if "energy_kwh" in g.columns else np.nan,
        })
    out = pd.DataFrame(rows).sort_values("score_mean")
    return out


def table_metric_stats(df, dataset, metrics, baselines, n_boot=10000, alpha=0.05):
    rows = []
    for key in metrics:
        col, _, label = METRICS[key]
        if col not in df.columns:
            continue
        fam_p, fam_rows = [], []
        for b in baselines:
            if key == "response_time" and "elapsed_s" in df.columns:
                m = instance_means(df.assign(_x=np.log(df["elapsed_s"].clip(lower=1e-6))), ["_x"])
                piv = m.pivot_table(index="instance_id", columns="method", values="_x")
                if ILDR in piv.columns and b in piv.columns:
                    sub = piv[[ILDR, b]].dropna()
                    d = (sub[ILDR] - sub[b]).to_numpy()
                else:
                    d = None
            else:
                d = paired(df, col, b)
            if d is None or len(d) < 3:
                fam_rows.append(None)
                continue
            lo, hi = bootstrap_ci(d, n_boot=n_boot, alpha=alpha)
            t, _, n = paired_t(d)
            row = {
                "dataset": dataset,
                "metric": label,
                "comparison": "%s minus %s" % (ILDR, b),
                "n_instances": n,
                "mean_difference": round(float(d.mean()), 4),
                "ci_low": round(lo, 4),
                "ci_high": round(hi, 4),
                "paired_t": round(float(t), 3) if not math.isnan(t) else np.nan,
                "wilcoxon_p": round(float(wilcoxon(d)), 5),
                "cohen_dz": round(cohen_dz(d), 3),
            }
            fam_rows.append(row)
            fam_p.append(t_pvalue(t, n - 1) if not math.isnan(t) else np.nan)
        valid = [i for i, r in enumerate(fam_rows) if r is not None]
        if valid:
            adj = holm([fam_p[i] for i in valid])
            for k, i in enumerate(valid):
                fam_rows[i]["holm_p"] = float(adj[k])
        for r in fam_rows:
            if r is not None:
                for key2 in ("mean_difference", "ci_low", "ci_high"):
                    r[key2] = r[key2]
                rows.append(r)
    return pd.DataFrame(rows)


def table_fallback(df, scenarios):
    if "scenario" not in df.columns:
        sys.exit("scenario column required for the fallback table")
    d = df[df["scenario"].notna()]
    rows = []
    for sc in scenarios:
        g = d[d["scenario"] == sc]
        if g.empty:
            continue
        decid = g.groupby(["instance_id", "decision_id"]).first() if "decision_id" in g.columns else g
        fb = decid[decid.get("fallback", 0) == 1] if "fallback" in decid.columns else decid.iloc[0:0]
        n_fb = len(fb)
        rec = fb
        if "fallback_outcome" in fb.columns:
            full = (fb["fallback_outcome"] == "full").mean() if n_fb else np.nan
            part = (fb["fallback_outcome"] == "partial").mean() if n_fb else np.nan
            fail = (fb["fallback_outcome"] == "fail").mean() if n_fb else np.nan
        else:
            ok = fb["validated"].mean() if n_fb and "validated" in fb.columns else np.nan
            rec_rate = ok
            worse = (fb["rejected_count"] > 0).mean() if n_fb and "rejected_count" in fb.columns else np.nan
            full, part, fail = rec_rate * (1 - worse), rec_rate * worse, 1 - rec_rate
        rows.append({
            "scenario": sc,
            "triggered_decisions": len(decid),
            "fallback_invocations": n_fb,
            "fallback_pct": round(100.0 * n_fb / max(len(decid), 1), 2),
            "recovery_pct": round(100.0 * float(rec["validated"].mean()), 2) if n_fb and "validated" in rec.columns else np.nan,
            "full_restoration_pct": round(100.0 * float(full), 2) if n_fb else np.nan,
            "partial_restoration_pct": round(100.0 * float(part), 2) if n_fb else np.nan,
            "failure_pct": round(100.0 * float(fail), 2) if n_fb else np.nan,
            "deadline_miss_in_fallback_pct": round(100.0 * float(rec["deadline_miss"].mean()), 2) if n_fb and "deadline_miss" in rec.columns else np.nan,
            "unresolved_orders_per_invocation": round(float(rec["rejected_count"].sum() / n_fb), 3) if n_fb and "rejected_count" in rec.columns else np.nan,
            "fallback_gain_mean": round(float(rec["fallback_gain"].mean()), 4) if n_fb and "fallback_gain" in rec.columns else np.nan,
            "fallback_gain_ci_low": round(bootstrap_ci(rec["fallback_gain"].dropna())[0], 4) if n_fb and "fallback_gain" in rec.columns and rec["fallback_gain"].notna().sum() > 3 else np.nan,
            "fallback_gain_ci_high": round(bootstrap_ci(rec["fallback_gain"].dropna())[1], 4) if n_fb and "fallback_gain" in rec.columns and rec["fallback_gain"].notna().sum() > 3 else np.nan,
        })
    return pd.DataFrame(rows)


def table_completion_matched(df, baselines, threshold=1.0):
    """Zero-terminal-non-service subset plus completion bands."""
    if "rejected_count" not in df.columns:
        sys.exit("rejected_count column required for the completion-matched table")
    ep = (df.groupby(["instance_id", "method", "seed"], observed=True)
            .agg(rejected=("rejected_count", "sum"),
                 energy=("energy_kwh", "mean"),
                 delay=("delay_min", "mean"),
                 score=("score", "mean"))
            .reset_index())
    ep["completion"] = np.where(ep["rejected"] > 0, 0.0, 1.0)
    ep["band"] = np.where(ep["rejected"] == 0, "full",
                          np.where(ep["rejected"] <= 1, "1 order", ">=2 orders"))
    rows = []
    for b in baselines:
        for subset, label in ((ep[ep["band"] == "full"], "zero terminal non-service"),
                              (ep, "all runs")):
            piv_e = subset.pivot_table(index=["instance_id", "seed"], columns="method", values="energy")
            piv_d = subset.pivot_table(index=["instance_id", "seed"], columns="method", values="delay")
            if ILDR not in piv_e.columns or b not in piv_e.columns:
                continue
            de = (piv_e[ILDR] - piv_e[b]).dropna().to_numpy()
            dd = (piv_d[ILDR] - piv_d[b]).dropna().to_numpy()
            rows.append({
                "comparison": "%s minus %s" % (ILDR, b),
                "subset": label,
                "n_runs": len(de),
                "energy_diff_kwh": round(float(de.mean()), 3) if len(de) else np.nan,
                "energy_ci_low": round(bootstrap_ci(de)[0], 3) if len(de) > 3 else np.nan,
                "energy_ci_high": round(bootstrap_ci(de)[1], 3) if len(de) > 3 else np.nan,
                "delay_diff_min": round(float(dd.mean()), 2) if len(dd) else np.nan,
            })
    return pd.DataFrame(rows)


def table_energy_sensitivity(df, baselines):
    if "coef_perturb" not in df.columns:
        sys.exit("coef_perturb column required for the energy-sensitivity table")
    rows = []
    piv = df.pivot_table(index="coef_perturb", columns="method", values="energy_kwh")
    base = df[df["coef_perturb"].astype(str).str.lower().isin(["base", "0", "none"])]
    base_level = base.groupby("method", observed=True)["energy_kwh"].mean()
    for b in baselines:
        if b not in piv.columns or ILDR not in piv.columns:
            continue
        diff = piv[ILDR] - piv[b]
        rows.append({
            "comparison": "%s minus %s" % (ILDR, b),
            "perturbations": int(diff.notna().sum()),
            "reversals": int((diff > 0).sum()),
            "diff_min_kwh": round(float(diff.min()), 3),
            "diff_max_kwh": round(float(diff.max()), 3),
        })
    if not base_level.empty:
        spread = df.groupby("coef_perturb", observed=True)["energy_kwh"].mean()
        rows.append({
            "comparison": "absolute level across perturbations",
            "perturbations": int(len(spread)),
            "reversals": 0,
            "diff_min_kwh": round(float(spread.min()), 3),
            "diff_max_kwh": round(float(spread.max()), 3),
        })
    return pd.DataFrame(rows)


def table_fixed_effects(df, metrics):
    """Instance fixed-effects estimate of the ILDR-EVRP effect with cluster-robust SE."""
    rows = []
    for key in metrics:
        col, _, label = METRICS[key]
        if col not in df.columns:
            continue
        d = df[["instance_id", "method", col]].dropna().copy()
        d["y"] = pd.to_numeric(d[col], errors="coerce")
        d = d.dropna(subset=["y"])
        if d["method"].nunique() < 2:
            continue
        ybar = d.groupby("instance_id")["y"].transform("mean")
        d["yd"] = d["y"] - ybar
        X = pd.get_dummies(d["method"], prefix="m", drop_first=True).astype(float)
        X.insert(0, "const", 1.0)
        Xv = X.to_numpy()
        beta, *_ = np.linalg.lstsq(Xv, d["yd"].to_numpy(), rcond=None)
        resid = d["yd"].to_numpy() - Xv @ beta
        XtX_inv = np.linalg.pinv(Xv.T @ Xv)
        meat = np.zeros((Xv.shape[1], Xv.shape[1]))
        for _, idx in d.groupby("instance_id").indices.items():
            Xi, ui = Xv[idx], resid[idx]
            s = Xi.T @ ui
            meat += np.outer(s, s)
        V = XtX_inv @ meat @ XtX_inv
        se = np.sqrt(np.diag(V))
        name = "m_" + ILDR
        if name not in X.columns:
            continue
        j = list(X.columns).index(name)
        rows.append({
            "metric": label,
            "estimate_ILDR_effect": round(float(beta[j]), 4),
            "cluster_robust_se": round(float(se[j]), 4),
            "ci_low": round(float(beta[j] - 1.96 * se[j]), 4),
            "ci_high": round(float(beta[j] + 1.96 * se[j]), 4),
            "n_observations": int(len(d)),
            "n_instances": int(d["instance_id"].nunique()),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- sample log
def make_sample(path, n_inst=24, n_seeds=3, n_decisions=8):
    """Small synthetic log, purely for exercising the script."""
    rng = np.random.default_rng(7)
    methods = ["Greedy Feasible Insertion", "Periodic-Global-ALNS", "Event-Global-ALNS",
               "PR-ALNS", "DRL-ALNS", "KG-MARL-VNS", "HKGRL-AVNS", "TD-EVRPTW-ALNS", ILDR]
    base = {"Greedy Feasible Insertion": 1.12, "Periodic-Global-ALNS": 1.03, "Event-Global-ALNS": 1.02,
            "PR-ALNS": 1.06, "DRL-ALNS": 1.04, "KG-MARL-VNS": 1.03, "HKGRL-AVNS": 1.02,
            "TD-EVRPTW-ALNS": 1.02, ILDR: 1.00}
    time_mu = {"Greedy Feasible Insertion": 0.4, "Periodic-Global-ALNS": 2.9, "Event-Global-ALNS": 2.6,
               "PR-ALNS": 2.2, "DRL-ALNS": 1.9, "KG-MARL-VNS": 1.6, "HKGRL-AVNS": 1.5,
               "TD-EVRPTW-ALNS": 2.0, ILDR: 1.2}
    rows = []
    for i in range(n_inst):
        inst = "LADE-%03d" % i
        for s in range(n_seeds):
            seed = 1001 + s
            for m in methods:
                for k in range(n_decisions):
                    sc = base[m] + rng.normal(0, 0.02)
                    t = rng.lognormal(math.log(time_mu[m]), 0.25)
                    miss = int(t > 3.0)
                    rows.append({
                        "instance_id": inst, "seed": seed, "method": m, "decision_id": k,
                        "protocol": "D", "budget_s": 3, "elapsed_s": min(t, 3.0) if miss else t,
                        "validated": int(not miss), "deadline_miss": miss,
                        "fallback": int(rng.random() < 0.08),
                        "expansion": int(rng.random() < 0.12),
                        "feasible": int(rng.random() < 0.98),
                        "score": sc, "delay_min": 40 + 30 * (sc - 1.0) + rng.normal(0, 3),
                        "energy_kwh": 95 + 60 * (sc - 1.0) + rng.normal(0, 1.5),
                        "distance_km": 445 + 200 * (sc - 1.0) + rng.normal(0, 6),
                        "edge_change": 17 + 100 * (sc - 1.0) + rng.normal(0, 2),
                        "modified_vehicles": 28 + 200 * (sc - 1.0) + rng.normal(0, 3),
                        "deferred_count": int(rng.random() < 0.1),
                        "rejected_count": int(rng.random() < 0.02),
                        "completed_orders": 400 - int(rng.random() < 0.02),
                        "scenario": rng.choice(["wide_area", "sparse_charging", "dense_orders"]),
                        "fallback_outcome": rng.choice(["full", "partial", "fail"], p=[0.6, 0.3, 0.1]),
                        "fallback_gain": rng.normal(0.01, 0.02),
                    })
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs")
    ap.add_argument("--dataset", default="lade")
    ap.add_argument("--outdir", default="table_outputs")
    ap.add_argument("--table", default="all",
                    choices=["all", "protocol_summary", "fallback", "metric_stats",
                             "completion_matched", "energy_sensitivity", "fixed_effects"])
    ap.add_argument("--metrics", default="delay,energy,feasibility,response_time")
    ap.add_argument("--baselines", default=",".join(BASELINES))
    ap.add_argument("--scenarios", default="wide_area,sparse_charging,dense_orders")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--make-sample", metavar="PATH")
    args = ap.parse_args()

    if args.make_sample:
        print("sample log written to", make_sample(args.make_sample))
        return
    if not args.logs:
        ap.error("--logs is required unless --make-sample is used")

    os.makedirs(args.outdir, exist_ok=True)
    df = load_logs(args.logs)
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    baselines = [b.strip() for b in args.baselines.split(",") if b.strip()]
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    todo = ["protocol_summary", "fallback", "metric_stats",
            "completion_matched", "energy_sensitivity", "fixed_effects"] \
        if args.table == "all" else [args.table]

    for name in todo:
        try:
            if name == "protocol_summary":
                out = table_protocol_summary(df, args.dataset)
            elif name == "fallback":
                out = table_fallback(df, scenarios)
            elif name == "metric_stats":
                out = table_metric_stats(df, args.dataset, metrics, baselines, n_boot=args.n_boot)
            elif name == "completion_matched":
                out = table_completion_matched(df, baselines)
            elif name == "energy_sensitivity":
                out = table_energy_sensitivity(df, baselines)
            else:
                out = table_fixed_effects(df, metrics)
        except SystemExit as exc:
            print("[skip] %s: %s" % (name, exc))
            continue
        except Exception as exc:  # keep other tables running
            print("[skip] %s: %s: %s" % (name, type(exc).__name__, exc))
            continue
        path = os.path.join(args.outdir, "%s_%s.csv" % (args.dataset, name))
        out.to_csv(path, index=False)
        print("\n=== %s -> %s" % (name, path))
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(out.to_string(index=False))


if __name__ == "__main__":
    main()

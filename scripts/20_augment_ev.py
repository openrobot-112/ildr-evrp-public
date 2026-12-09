# -*- coding: utf-8 -*-
"""Step 2: add the electric-vehicle, charging, and order layers.

Rules implemented (Section 4.1.1):
  * payload 800 kg, battery 60 kWh, initial SOC ~ U[0.65, 0.95], minimum SOC 0.10;
  * chargers 50 kW, efficiency 0.92, power multiplied by 0.60 above 80% SOC,
    two plugs per station, first-come-first-served;
  * stations placed by k-medoids on customer coordinates with the generator seed;
  * each plug initially occupied with probability 0.25, remaining time U[5, 20] min;
  * demand lognormal, clipped to [1, 40] kg; service U[2, 5] min;
  * time-window width U[60, 120] min, centred on the pre-event arrival estimate.

Usage: python scripts/20_augment_ev.py
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import dump_json, kmedoids, load_json, rng

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "instance_generation.json"))
    ap.add_argument("--graphs", default=os.path.join(ROOT, "data", "graphs"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "data", "instances_partial"))
    args = ap.parse_args()

    cfg = load_json(args.config)
    gen = cfg["generator_seed"]
    fleet, orders_cfg, st_cfg = cfg["fleet"], cfg["orders"], cfg["stations"]
    speed = cfg["network"]["nominal_speed_km_h"]

    for name in sorted(os.listdir(args.graphs)):
        if not name.endswith(".npz"):
            continue
        route_day = name[:-4]
        dataset = route_day.split("-D")[0]
        dcfg = cfg["datasets"][dataset]
        g = np.load(os.path.join(args.graphs, name))
        ids, lat, lon, dist = g["ids"], g["lat"], g["lon"], g["dist_km"]
        n_orders = len(ids) - 1
        r = rng(gen + abs(hash(route_day)) % 100000)

        # vehicles
        n_veh = max(1, int(round(r.normal(dcfg["vehicles_mean"], max(1.0, dcfg["vehicles_sd"] / 2)))))
        vehicles = []
        for v in range(n_veh):
            vehicles.append({
                "id": "V%03d" % v,
                "start_node": ids[0],
                "capacity_kg": fleet["payload_kg"],
                "battery_kwh": fleet["battery_kwh"],
                "soc0": round(float(r.uniform(*fleet["soc_initial_uniform"])), 4),
                "soc_min": fleet["soc_min"],
            })

        # stations by k-medoids on customer coordinates
        n_st = max(1, int(round(r.normal(dcfg["stations_mean"], max(1.0, dcfg["stations_sd"] / 2)))))
        pts = np.column_stack([lat[1:], lon[1:]])
        med = kmedoids(pts, n_st, gen)
        stations = []
        for s, idx in enumerate(med):
            occ = []
            for p in range(fleet["plugs_per_station"]):
                busy = r.random() < st_cfg["initial_occupancy_probability"]
                occ.append({"busy": bool(busy),
                            "remaining_s": int(round(r.uniform(*st_cfg["initial_remaining_min_uniform"]) * 60)) if busy else 0})
            stations.append({"id": "S%02d" % s, "node": ids[int(idx) + 1],
                             "lat": float(lat[int(idx) + 1]), "lon": float(lon[int(idx) + 1]),
                             "plugs": fleet["plugs_per_station"], "power_kw": fleet["charger_kw"],
                             "efficiency": fleet["charging_efficiency"],
                             "taper_breakpoint_soc": fleet["taper_breakpoint_soc"],
                             "taper_power_multiplier": fleet["taper_power_multiplier"],
                             "initial_occupancy": occ})

        # orders
        mu, sigma = orders_cfg["demand_lognormal_log_scale"]
        lo, hi = orders_cfg["demand_clip_kg"]
        orders = []
        for o in range(n_orders):
            node = ids[o + 1]
            demand = float(np.clip(r.lognormal(mu, sigma), lo, hi))
            service_s = int(round(r.uniform(*orders_cfg["service_uniform_s"])))
            travel_min = float(dist[0, o + 1] / speed * 60.0)
            width = float(r.uniform(*orders_cfg["time_window_width_uniform_min"]))
            centre = travel_min + service_s / 60.0
            tw = [max(0.0, round(centre - width / 2.0, 2)), round(centre + width / 2.0, 2)]
            orders.append({
                "id": "O%04d" % o, "node": node,
                "lat": float(lat[o + 1]), "lon": float(lon[o + 1]),
                "demand_kg": round(demand, 2), "service_s": service_s,
                "tw_min": tw, "release_s": 0, "dynamic": False,
                "grace_min": orders_cfg["grace_period_min"],
            })

        dump_json({
            "instance_id": route_day,
            "dataset": dataset,
            "source": "demo",
            "generator_seed": gen,
            "route_day": route_day,
            "depot": {"id": ids[0], "lat": float(lat[0]), "lon": float(lon[0])},
            "nodes": ids.tolist(),
            "vehicles": vehicles,
            "stations": stations,
            "orders": orders,
        }, os.path.join(args.outdir, route_day + ".json"))
        print("augmented %-26s vehicles=%3d stations=%2d orders=%3d"
              % (route_day, n_veh, n_st, n_orders))


if __name__ == "__main__":
    main()

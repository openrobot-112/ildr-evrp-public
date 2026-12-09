"""Create the bundled synthetic source file used by the demo run.

The real pipeline reads the licensed LaDe / Amazon-LMRRC / LargeST records.
Those files cannot be redistributed, so this
script writes a stand-in with the same schema and comparable geometry, which
lets the construction scripts run end to end. Records produced here are
labelled `source=demo` in every instance they generate.
"""
from __future__ import annotations

import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "data", "demo", "source_routedays_demo.csv")

# city centres, delivery-route sizes taken from Table 4
CENTRES = {
    "LaDe-EV":            (30.5928, 114.3055, 420, 26),   # Wuhan-like
    "Amazon-LMRRC-EV":    (40.7128, -74.0060, 138, 12),   # metropolitan
    "LargeST-Traffic-EV": (34.0522, -118.2437, 760, 42),  # California sprawl
}


def main():
    rng = np.random.default_rng(20261020)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = []
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["route_day", "stop_id", "lat", "lon"])
        for dataset, (lat0, lon0, n_stops, _n_veh) in CENTRES.items():
            for day in (1, 2, 3):
                route_day = "%s-D%03d" % (dataset, day)
            # clustered stops around the centre, as in a real route-day
                n_clusters = 14
                centres = rng.normal([lat0, lon0], [0.020, 0.026], size=(n_clusters, 2))
                # route-days differ by about +-10% in the number of stops
                n_day = int(round(n_stops * rng.uniform(0.9, 1.1)))
                for s in range(n_day):
                    c = centres[s % n_clusters]
                    lat = float(rng.normal(c[0], 0.0028))
                    lon = float(rng.normal(c[1], 0.0036))
                    w.writerow([route_day, "C%04d" % s, "%.6f" % lat, "%.6f" % lon])
    print("wrote", OUT, "with", sum(v[2] for v in CENTRES.values()), "stops")


if __name__ == "__main__":
    main()

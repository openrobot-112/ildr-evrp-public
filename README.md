# ILDR-EVRP: instance generation and table scripts

Code for the paper "IoT-Driven Dynamic Scheduling and Energy Consumption Optimization for
Electric Vehicle Routing in Smart City Delivery".

Most of it builds the dynamic instances described in Section 4.1.1: the road graph, the
electric vehicle layer, the charging stations, and the event stream (dynamic orders, traffic
events, SOC drops). The configuration files hold the parameters and seeds we report, so the
construction can be checked against the paper line by line. There is also the script we use
to turn a per-decision log into the result tables.

## running it

    python scripts/05_make_demo_source.py
    python scripts/10_build_graphs.py
    python scripts/20_augment_ev.py
    python scripts/30_generate_events.py

Three route-days per dataset, about ten seconds on a laptop. The output goes to
`data/graphs/` and `data/instances/` (both ignored by git, they are large).

This runs on the bundled demo source, which is synthetic: the LaDe, Amazon-LMRRC and LargeST
records belong to their providers and we cannot redistribute them. To use the real data,
export a stop table with columns `route_day, stop_id, lat, lon` and pass it as
`--source` to `10_build_graphs.py`; everything downstream is unchanged.

## tables

`scripts/40_analyse_tables.py` rebuilds Tables 11, 12, 13, 16, 18 and A2 from a per-decision
log. The log format is in `schemas/per_decision_log.md`, one row per instance/seed/method/
decision. Run with `--help`; each table has its own switch. Tables 9, 10, 14, 15 and 17 are
plain aggregates over the same log and we did them in the harness, so they are not scripted
here.

## about the instances in data/examples

Nine of them, three per dataset, chosen by hashing the instance id rather than by hand. They
come from the demo source, so treat them as a format and scale reference, not as the exact
instances behind the paper. `MANIFEST.json` lists what is there.

## what is not here

The full instance set and the per-decision logs. They are tied to work still going on in the
group, but we are happy to hand them to anyone who asks, for non-commercial research.

## requirements

Python 3.12, numpy and pandas (see requirements.txt). Nothing else; the analysis script has
its own t distribution, signed-rank test and bootstrap because we did not want a scipy
dependency.

## license

MIT, see LICENSE. No warranty of any kind.

# Per-decision log schema

One row per (instance, seed, method, decision). CSV, UTF-8, header row.

| column | type | meaning |
|---|---|---|
| `instance_id` | string | test instance = source route-day + event stream |
| `seed` | int | matched repetition seed (1001-1030) |
| `method` | string | algorithm name; `ILDR-EVRP` must appear verbatim |
| `decision_id` | int | decision index within the episode |
| `protocol` | string | `unrestricted` for the reported comparisons |
| `budget_s` | float | response target for this scenario (3 or 8) |
| `elapsed_s` | float | wall-clock time consumed by the decision |
| `validated` | 0/1 | a validated plan was released |
| `deadline_miss` | 0/1 | the target was reached without a validated plan |
| `fallback` | 0/1 | global fallback was invoked |
| `expansion` | 0/1 | scope expansion was invoked |
| `feasible` | 0/1 | the released plan satisfies every hard constraint |
| `score` | float | composite rescheduling score of the released plan |
| `delay_min` | float | realized service lateness, minutes |
| `energy_kwh` | float | modeled energy, from Eq. (3) |
| `distance_km` | float | realized distance |
| `edge_change` | float | changed unexecuted edges / original edges |
| `modified_vehicles` | int | vehicles whose remaining route changed |
| `deferred_count` | int | orders deferred at this decision |
| `rejected_count` | int | orders terminally unserved at this decision |
| `completed_orders` | int | orders served so far in the episode |
| `scenario` | string | `wide_area`, `sparse_charging`, `dense_orders`, ... |
| `fallback_outcome` | string | `full`, `partial`, `fail` (fallback decisions only) |
| `fallback_gain` | float | score(released) - score(retained) |
| `coef_perturb` | string | identifier of an energy-coefficient perturbation, if any |

Optional columns may be added; `40_analyse_tables.py` resolves common aliases (see `ALIASES`).
Rows whose `synthetic` column is 1 must never be analysed as results.

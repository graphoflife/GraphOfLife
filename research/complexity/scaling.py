"""
Does a step of a world cost time in proportion to its size? Every lab run that
timed its iterations (`_seconds`, the wall time per iteration written with each
game's row of statistics) is read from its last 2,000 rows. Rows with the heavy
statistics are left out (their measuring, not the world, costs more).

Within each run whose size changed at least two-fold, the exponent b of
seconds ~ size^b is fitted by least squares on logarithms, once with size as
the agents alive and once as agents plus links. b = 1 is linear, b = 2 is
quadratic. Pooled over all runs, the seconds per iteration per 10,000 brain
weights are fitted against the agents in the same way, and the largest degree
is set beside the agents (a hub's look is the one place a step could grow
faster than its world).

    GOL_RUNS_DIR=... python3 research/complexity/scaling.py
writes research/complexity/scaling.json. Quoted on
book/pages/computational-complexity.md.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import gol_costs  # noqa: E402
from GraphOfLife import brain_shape  # noqa: E402
from gol_config import SimConfig  # noqa: E402


def slope(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    return float(np.polyfit(x, y, 1)[0])


def band(values):
    v = np.asarray(values, float)
    return {"runs": len(v), "median": round(float(np.median(v)), 3),
            "quartiles": [round(float(q), 3) for q in np.percentile(v, [25, 75])],
            "within_0.8_1.2": int(((v >= 0.8) & (v <= 1.2)).sum()),
            "above_1.2": int((v > 1.2).sum()), "below_0.8": int((v < 0.8).sum())}


def main() -> None:
    by_agents, by_size, pooled_n, pooled_t, hubs = [], [], [], [], []
    runs = 0
    for meta, _, rows in gol_costs.samples(2000):
        rows = [r for r in rows if not r.get("_heavy") and r.get("_seconds", 0) > 0
                and r.get("nodes", 0) > 0 and r.get("edges") is not None]
        if len(rows) < 20:
            continue
        runs += 1
        try:
            weights = brain_shape(SimConfig.from_dict(meta["config"]))["weights"]
        except Exception:
            continue
        n = [r["nodes"] for r in rows]
        t = [r["_seconds"] for r in rows]
        size = [r["nodes"] + r["edges"] for r in rows]
        step = max(1, len(rows) // 50)
        pooled_n += n[::step]
        pooled_t += [s / (weights / 1e4) for s in t[::step]]
        hubs += [(r["nodes"], r.get("maxDegree") or 0) for r in rows[::step]]
        if max(n) >= 2 * min(n):
            by_agents.append(slope(n, t))
            by_size.append(slope(size, t))
    pooled = slope(pooled_n, pooled_t)
    hub_n, hub_d = zip(*[(a, d) for a, d in hubs if d > 0])
    result = {
        "runs_read": runs,
        "within_a_run_by_agents": band(by_agents),
        "within_a_run_by_agents_and_links": band(by_size),
        "pooled_exponent_per_weight": round(pooled, 3),
        "pooled_points": len(pooled_n),
        "largest_degree_exponent": round(slope(hub_n, hub_d), 3),
        "largest_degree_max": int(max(hub_d)),
        "largest_degree_share_of_agents_median": round(float(np.median(np.array(hub_d) / np.array(hub_n))), 4),
    }
    print(json.dumps(result, indent=1))
    with open(os.path.join(HERE, "scaling.json"), "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()

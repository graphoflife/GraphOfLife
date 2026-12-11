"""
Experiment 84: which worlds its ecologies play in, and its trials. Writes book/experiments/E84.json's trials.

Step 3 of the plan of 10 December 2026 (Track B 5, the first tournament): the hundred rules of the grammar
(gol_strategies.GRAMMAR) dealt in equal numbers to every agent of a world, played until one is left or T
iterations have gone by. A panel of WORLDS worlds of round 3 (Experiment 40, every setting drawn at random), drawn
by lot with a fixed seed among those that lived their 3,000 iterations, so that the panel spans the drawn settings
without anyone choosing them. Each world is dealt at its last kept world, the world as evolution left it (749 to
13,772 agents in the panel drawn: 7 to 138 agents a rule). Each world gets two deals (DEAL_SEEDS).

A day's budget: an ecology costs T iterations at the speed the run had over its last T iterations (its own
statistics). If the panel would take more than BUDGET_HOURS on WORKERS workers, its slowest world is set aside and
the next by lot takes its place, until it fits.

    python3 research/strategies/e84_pick.py     prints the panel and writes the trials into book/experiments/E84.json
"""
from __future__ import annotations

import json
import os
import random
import sys
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import gol_plan  # noqa: E402
import gol_record  # noqa: E402
import gol_store  # noqa: E402

WORLDS, SEED = 12, 8400
T, WORKERS, BUDGET_HOURS = 500, 2, 11.0
DEAL_SEEDS = (8401, 8402)
EXPERIMENT = os.path.join(ROOT, "book", "experiments", "E84.json")


def seconds_before(run_id: str, end: int) -> float:
    """Seconds an iteration, both phases, over the run's last T iterations before `end`."""
    per: Dict[int, float] = {}
    for r in gol_record.read_stats(run_id):
        if end - T <= r["iteration"] < end:
            per[r["iteration"]] = per.get(r["iteration"], 0.0) + (r.get("_seconds") or 0.0)
    return sum(per.values()) / len(per) if per else float("inf")


def main() -> None:
    pool = []
    for spec in gol_plan.experiment_runs("E40"):
        meta = gol_store.load_meta(spec.run_id)
        kept = [a for a in gol_store.archived(spec.run_id) if a > 0]
        if meta.get("status") != "stopped" or int(meta.get("iteration") or 0) < 3000 or not kept:
            continue
        pool.append({"run": spec.run_id, "condition": spec.condition, "era": kept[-1]})
    pool.sort(key=lambda w: w["run"])
    random.Random(SEED).shuffle(pool)
    chosen: List[Dict[str, Any]] = []
    for w in pool:
        w["seconds"] = seconds_before(w["run"], w["era"])
        chosen.append(w)
        while len(chosen) >= WORLDS and sum(x["seconds"] for x in chosen) * len(DEAL_SEEDS) * T / 3600 / WORKERS \
                > BUDGET_HOURS:
            chosen.remove(max(chosen, key=lambda x: x["seconds"]))
        if len(chosen) >= WORLDS:
            break
    hours = sum(x["seconds"] for x in chosen) * len(DEAL_SEEDS) * T / 3600 / WORKERS
    sets = [{"name": f"{w['condition']} ({w['run']}), dealt at {w['era']:,}",
             "items": [{"run": w["run"], "era": w["era"], "strategies": "grammar", "seed": s} for s in DEAL_SEEDS]}
            for w in chosen]
    with open(EXPERIMENT) as f:
        exp = json.load(f)
    exp["trials"] = {"kind": "ecology", "T": T, "workers": WORKERS, "sets": sets}
    exp["panel"] = [{k: w[k] for k in ("run", "condition", "era")} for w in chosen]
    with open(EXPERIMENT, "w") as f:
        json.dump(exp, f, indent=1, ensure_ascii=False)
        f.write("\n")
    for w in chosen:
        print(f"{w['condition']:12s} {w['run']:28s} dealt at {w['era']:,}   {w['seconds']:.2f} s an iteration")
    print(f"{len(chosen)} worlds from a pool of {len(pool)}; about {hours:.1f} hours on {WORKERS} workers")


if __name__ == "__main__":
    main()

"""
Experiment 83: which worlds it plays, and its trials. Writes book/experiments/E83.json's trials.

Step 2 of the plan of 10 December 2026 (Track A 4): the notebook's claim "brains gain early, then stop" rests on
about twenty worlds. Here it is tested in worlds that were never used in a contest, drawn from everything the lab
recorded. A world can be drawn if it lived, has 10,000 tokens or more, played 1,000 iterations or more, kept three
worlds or more after iteration 0, and no trial of any experiment used it. At most two worlds are drawn from one
experiment, so that no kind of world fills the draw. The draw is by lot with a fixed seed.

Each world gets three eras from its kept worlds: early (the first kept at a tenth of its run or later), middle
(the kept world nearest half its run) and last (its last kept world). Two pairs: middle against early, last
against middle. Each pair gets two coins, one in each era's world; a coin is two contests with one deal, the two
sides in swapped places (the lab's contest trial, T iterations).

A day's budget: a contest costs T iterations at the speed the run had near that era (its own statistics). If the
draw would take more than BUDGET_HOURS on WORKERS workers, its slowest world is set aside and the next by lot takes
its place, until it fits.

    python3 research/atlas/e83_pick.py      prints the draw and writes the trials into book/experiments/E83.json
"""
from __future__ import annotations

import json
import os
import random
import sys
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import gol_plan  # noqa: E402
import gol_record  # noqa: E402
import gol_store  # noqa: E402

WORLDS, PER_EXPERIMENT, SEED = 30, 2, 8300
T, WORKERS, BUDGET_HOURS = 100, 2, 22.0
COIN_SEEDS = (8301, 8302)
EXPERIMENT = os.path.join(ROOT, "book", "experiments", "E83.json")


def contested() -> set:
    used = set()
    for name in gol_plan.experiments():
        if name == "E83":
            continue
        try:
            trials = gol_plan.trials_of(name)
        except Exception:  # an experiment whose plan no longer reads names no runs
            continue
        for t in trials:
            used.update(v for v in t["trial"].values() if isinstance(v, str) and v.startswith("B"))
    return used


def eras(run_id: str, played: int) -> Optional[Dict[str, int]]:
    kept = [a for a in gol_store.archived(run_id) if 0 < a <= played]
    if len(kept) < 3:
        return None
    early = next((a for a in kept if a >= played / 10), None)
    middle = min(kept, key=lambda a: abs(a - played / 2))
    last = kept[-1]
    if early is None or not early < middle < last:
        return None
    return {"early": early, "middle": middle, "last": last}


def seconds_near(run_id: str, at: List[int]) -> float:
    """Seconds an iteration, both phases, over the hundred iterations from each era."""
    per: Dict[int, float] = {}
    for r in gol_record.read_stats(run_id):
        t = r["iteration"]
        if any(a <= t < a + T for a in at):
            per[t] = per.get(t, 0.0) + (r.get("_seconds") or 0.0)
    return sum(per.values()) / len(per) if per else float("inf")


def main() -> None:
    with open(os.path.join(HERE, "scorecard.json")) as f:
        cards = {c["run"]: c for c in json.load(f)["worlds"]}
    named = {}
    for name in gol_plan.experiments():
        try:
            for spec in gol_plan.experiment_runs(name):
                named.setdefault(spec.run_id, name)
        except Exception:
            continue
    used = contested()
    pool = []
    for run, c in sorted(cards.items()):
        if (c["fate"] != "lived" or (c.get("tokens") or 0) < 10000 or c["played"] < 1000 or run in used
                or run not in named or named[run] in ("E82", "E83")):
            continue
        e = eras(run, c["played"])
        if e:
            pool.append({"run": run, "experiment": named[run], "played": c["played"], **e})
    rng = random.Random(SEED)
    rng.shuffle(pool)
    chosen: List[Dict[str, Any]] = []
    per: Dict[str, int] = {}
    for w in pool:
        if per.get(w["experiment"], 0) >= PER_EXPERIMENT:
            continue
        w["seconds"] = seconds_near(w["run"], [w["early"], w["middle"], w["last"]])
        chosen.append(w)
        per[w["experiment"]] = per.get(w["experiment"], 0) + 1
        # 2 pairs x 2 coins x 2 contests of T iterations
        while len(chosen) >= WORLDS and sum(x["seconds"] for x in chosen) * 8 * T / 3600 / WORKERS > BUDGET_HOURS:
            slowest = max(chosen, key=lambda x: x["seconds"])
            chosen.remove(slowest)
            per[slowest["experiment"]] -= 1
        if len(chosen) >= WORLDS:
            break
    hours = sum(x["seconds"] for x in chosen) * 8 * T / 3600 / WORKERS
    sets = []
    for w in chosen:
        for later, earlier, label in (("middle", "early", "middle against early"), ("last", "middle", "last against middle")):
            items = []
            for home, seed in zip((earlier, later), COIN_SEEDS):
                for a, b in ((w[earlier], w[later]), (w[later], w[earlier])):
                    items.append({"run": w["run"], "home": w[home], "a": a, "b": b, "seed": seed})
            sets.append({"name": f"{w['run']}: {label} ({w[later]:,} against {w[earlier]:,})", "items": items})
    with open(EXPERIMENT) as f:
        exp = json.load(f)
    exp["trials"] = {"kind": "contest", "T": T, "workers": WORKERS, "sets": sets}
    exp["draw"] = [{k: w[k] for k in ("run", "experiment", "played", "early", "middle", "last")} for w in chosen]
    with open(EXPERIMENT, "w") as f:
        json.dump(exp, f, indent=1, ensure_ascii=False)
        f.write("\n")
    for w in chosen:
        print(f"{w['experiment']:4s} {w['run']:45s} {w['played']:>7,}  eras {w['early']:,} / {w['middle']:,} / "
              f"{w['last']:,}   {w['seconds']:.2f} s an iteration")
    print(f"{len(chosen)} worlds from {len(per)} experiments, pool {len(pool)}; about {hours:.1f} hours on {WORKERS} workers")


if __name__ == "__main__":
    main()

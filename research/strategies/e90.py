"""
Experiment 90's reader: why does a frozen rule lose ground? (book/experiments/E90.json,
book/pages/why-does-a-frozen-rule-lose-ground.md)

The raider frozen, planted in a twentieth of worlds 2 and 3 of Experiment 16 at iteration 2,000, in the same ten
places each as Experiment 89, with one change: no brain mutates (mutation_probability 0). Each plays 1,000
iterations and is read beside Experiment 89's frozen raider in the same place, where brains mutate as always.

By the thesis's lines, written before any trial was played:
    fell        the raider's share of the world's tokens at iteration 1,000 is below its share at 500 (a raider
                gone by then holds none)
    holds       of the places where the raider is alive at 500 it fell in no more than half, and its share at
                1,000 is above Experiment 89's in the same place in at least three quarters of the places where
                the two differ
    fails       it fell in three quarters or more of the places where it is alive at 500
    not shown   anything between, or the raider alive at 500 in fewer than three quarters of the places

The control, read first: the same reading of Experiment 89's frozen raider must find what that experiment's
reader found (research/strategies/e89.json): a fall in 18 of the 18 places where it was alive at 500.

Reported beside it, with no line: both experiments' shares of the tokens and of the agents every 50 iterations
(the median over the places, a raider gone counted as none), and the iteration at which each planting held
the most tokens.

    python3 research/strategies/e90.py      prints the reading and writes research/strategies/e90.json
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from typing import Any, Dict, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "method"))

import gol_plan  # noqa: E402
import gol_store  # noqa: E402
import stats  # noqa: E402

NAME, CONTROL = "E90", "E89"
AT = 500        # the thesis's first reading: where Experiment 89's frozen raider held about the most it ever held
EVERY = 50      # iterations between the points of the curves reported beside the reading

Planting = Dict[str, Any]
Plantings = Dict[Tuple[str, int], Optional[Planting]]


def frozen_raiders(name: str) -> Plantings:
    """
    A plan's frozen raiders: (world, place) to the raider's share of the world's tokens and of its agents after
    every iteration, None while unplayed. Read from each trial's own record, so the worlds they were planted in
    need not be on this machine.
    """
    out: Plantings = {}
    for found in gol_plan.trials_of(name):
        trial = found["trial"]
        if trial["strategy"] != "raider-weights" or trial.get("evolve"):
            continue
        run_id = gol_plan.trial_id_for(trial)
        path = os.path.join(gol_store.run_dir(run_id), "result.json")
        key = (trial["run"], int(trial["place"]))
        if not os.path.exists(path):
            out[key] = None
            continue
        with open(path) as f:
            series = json.load(f)["result"]["series"]
        assert [row["t"] for row in series] == list(range(len(series))), f"{run_id}: a series with a gap"
        total = int(gol_store.load_meta(run_id)["config"]["total_tokens"])
        out[key] = {"T": int(trial["T"]),
                    "tokens": [row["tokens"] / total for row in series],
                    "agents": [row["mine"] / row["agents"] if row["agents"] else 0.0 for row in series]}
    return out


def share_at(planting: Planting, t: int, of: str = "tokens") -> float:
    """A planting's share at iteration t: none once it is gone (its series stops where it died out)."""
    values = planting[of]
    return values[t] if t < len(values) else 0.0


def median(values) -> Optional[float]:
    values = list(values)
    return statistics.median(values) if values else None


def fall(plantings: Plantings) -> Dict[str, Any]:
    """In how many places the raider fell from iteration AT to the end, of those where it was alive at AT."""
    played = {k: v for k, v in plantings.items() if v is not None}
    alive = {k: v for k, v in played.items() if share_at(v, AT) > 0}
    ends = {k: v["T"] for k, v in alive.items()}
    fell = [k for k, v in alive.items() if share_at(v, ends[k]) < share_at(v, AT)]
    return {"places": len(plantings), "played": len(played), "alive": len(alive), "fell": len(fell),
            "chance": stats.at_least_by_chance(len(fell), len(alive)) if alive else None,
            "tokens_at": median(share_at(v, AT) for v in alive.values()),
            "tokens_end": median(share_at(v, ends[k]) for k, v in alive.items()),
            "agents_at": median(share_at(v, AT, "agents") for v in alive.values()),
            "agents_end": median(share_at(v, ends[k], "agents") for k, v in alive.items())}


def paired(test: Plantings, control: Plantings) -> Dict[str, Any]:
    """Each place's share of the tokens at the end, against the control's in the same place."""
    both = [k for k, v in test.items() if v is not None and control.get(k) is not None]
    end = {k: (share_at(test[k], test[k]["T"]), share_at(control[k], control[k]["T"])) for k in both}
    above = sum(a > b for a, b in end.values())
    below = sum(a < b for a, b in end.values())
    return {"pairs": len(both), "above": above, "below": below,
            "chance": stats.at_least_by_chance(above, above + below) if above + below else None,
            "difference": median(a - b for a, b in end.values())}


def verdict(own: Dict[str, Any], pairs: Dict[str, Any]) -> str:
    """The thesis's three outcomes, once every place is played."""
    if own["played"] < own["places"]:
        return f"not read yet: {own['played']} of {own['places']} places played"
    if 4 * own["alive"] < 3 * own["places"]:
        return "not shown"
    if 4 * own["fell"] >= 3 * own["alive"]:
        return "fails"
    if 2 * own["fell"] <= own["alive"] and 4 * pairs["above"] >= 3 * (pairs["above"] + pairs["below"]):
        return "holds"
    return "not shown"


def control_check(control: Dict[str, Any]) -> None:
    """The control's reading must be what Experiment 89's own reader found."""
    with open(os.path.join(HERE, "e89.json")) as f:
        theirs = json.load(f)["reading"]["after_the_peak"]["frozen"]
    mine = (control["alive"], control["fell"], round(control["tokens_at"], 6), round(control["tokens_end"], 6))
    found = (theirs["alive"], theirs["tokens_fell"], round(theirs["tokens_500"], 6), round(theirs["tokens_end"], 6))
    if mine != found:
        raise AssertionError(f"the control reads {mine}, where Experiment 89's reader found {found}")


def curves(plantings: Plantings) -> Dict[str, Dict[int, Optional[float]]]:
    """The median share over the played places every EVERY iterations, a raider gone counted as none."""
    played = [v for v in plantings.values() if v is not None]
    if not played:
        return {"tokens": {}, "agents": {}}
    T = max(v["T"] for v in played)
    return {of: {t: median(share_at(v, t, of) for v in played) for t in range(0, T + 1, EVERY)}
            for of in ("tokens", "agents")}


def per_place(plantings: Plantings) -> Dict[str, Optional[Dict[str, Any]]]:
    out: Dict[str, Optional[Dict[str, Any]]] = {}
    for (world, place), v in sorted(plantings.items()):
        if v is None:
            out[f"{world} {place}"] = None
            continue
        out[f"{world} {place}"] = {
            "tokens_at": share_at(v, AT), "tokens_end": share_at(v, v["T"]),
            "agents_at": share_at(v, AT, "agents"), "agents_end": share_at(v, v["T"], "agents"),
            "most_at": max(range(len(v["tokens"])), key=lambda t: v["tokens"][t]),
            "died_at": None if len(v["tokens"]) > v["T"] and v["tokens"][-1] > 0 else len(v["tokens"]) - 1}
    return out


def main() -> Dict[str, Any]:
    test, control = frozen_raiders(NAME), frozen_raiders(CONTROL)
    theirs = fall(control)
    control_check(theirs)
    own, pairs = fall(test), paired(test, control)
    out = {"experiment": NAME, "control": CONTROL,
           "reading": {"verdict": verdict(own, pairs), "fall": own, "control_fall": theirs, "paired": pairs},
           "over_time": {NAME: curves(test), CONTROL: curves(control)},
           "plantings": {NAME: per_place(test), CONTROL: per_place(control)}}
    with open(os.path.join(HERE, "e90.json"), "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    return out


if __name__ == "__main__":
    got = main()
    r = got["reading"]
    for label, x in (("Experiment 90, no brain mutates", r["fall"]), ("Experiment 89, the control", r["control_fall"])):
        print(f"{label}: played {x['played']} of {x['places']}, alive at {AT} in {x['alive']}, fell in {x['fell']}"
              + (f" (a fair coin: {x['chance']:.2g}); tokens {x['tokens_at']:.3f} at {AT}, {x['tokens_end']:.3f} at the end"
                 if x["alive"] else ""))
    p = r["paired"]
    if p["pairs"]:
        print(f"paired with Experiment 89: above in {p['above']}, below in {p['below']} of {p['pairs']} places"
              + (f" (a fair coin: {p['chance']:.2g}); median difference {p['difference']:+.3f}" if p["chance"] else ""))
    print("verdict:", r["verdict"])

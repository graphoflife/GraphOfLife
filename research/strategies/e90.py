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

Read after the trials were seen (17 December 2026), also with no line: the paired line read the other way;
in how many places each raider died out; the world around the raider while each trial lasted (its agents, the
residents', its links and its richest holding); the two worlds with their brains mutating and no raider over
the 1,000 iterations before the planting; and whether the trials first played on another Python by mistake
(GraphOfLifeRuns/.archive/2026-12-17-python3.11) have the same records as when played again.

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


def _frozen_trials(name: str, chance: Optional[float] = None):
    """
    A plan's frozen raiders: (world, place), the trial's run id and the trial. With a `chance`, only those played
    where a copied brain mutates with that chance (Experiment 92 plants the raider at two).
    """
    for found in gol_plan.trials_of(name):
        trial = found["trial"]
        if trial["strategy"] != "raider-weights" or trial.get("evolve"):
            continue
        if chance is not None and trial.get("rules", {}).get("mutation_probability") != chance:
            continue
        yield (trial["run"], int(trial["place"])), gol_plan.trial_id_for(trial), trial


def planting(run_id: str, trial: Dict[str, Any]) -> Optional[Planting]:
    """
    A trial's raider: its share of the world's tokens and of its agents after every iteration, None while
    unplayed. Read from the trial's own record, so the world it was planted in need not be on this machine.
    """
    path = os.path.join(gol_store.run_dir(run_id), "result.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        series = json.load(f)["result"]["series"]
    assert [row["t"] for row in series] == list(range(len(series))), f"{run_id}: a series with a gap"
    total = int(gol_store.load_meta(run_id)["config"]["total_tokens"])
    return {"T": int(trial["T"]),
            "tokens": [row["tokens"] / total for row in series],
            "agents": [row["mine"] / row["agents"] if row["agents"] else 0.0 for row in series]}


def frozen_raiders(name: str, chance: Optional[float] = None) -> Plantings:
    """A plan's frozen raiders (at one chance of a mutation, if given): (world, place) to each one's planting."""
    return {key: planting(run_id, trial) for key, run_id, trial in _frozen_trials(name, chance)}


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


# --------------------------------------------------------------------------------------------------------------
# Read after the trials were seen (17 December 2026), with no line drawn
# --------------------------------------------------------------------------------------------------------------

ERA = 2000      # the iteration the raider was planted at, in both plans
SOURCES = ("B2-10000-s002", "B2-10000-s003")
#: Where the trials first played by mistake on another Python were set aside (the folder's NOTE.txt says why).
ARCHIVE = os.path.join(gol_store.BASE_DIR, ".archive", "2026-12-17-python3.11")


def worlds_beside(name: str, every: int = 250, chance: Optional[float] = None) -> Dict[int, Optional[Dict[str, Any]]]:
    """
    The world around the raider every `every` iterations: the medians, over the places still played then, of
    the world's agents, of the residents' (every agent that is not the raider's), of its links and of its
    richest holding. A trial stops when its raider is gone, so a place counts only while it lasted (`places`).
    """
    played = []
    for _key, run_id, _trial in _frozen_trials(name, chance):
        path = os.path.join(gol_store.run_dir(run_id), "result.json")
        if os.path.exists(path):
            with open(path) as f:
                played.append(json.load(f)["result"]["series"])
    T = max((len(s) - 1 for s in played), default=0)
    out: Dict[int, Optional[Dict[str, Any]]] = {}
    for t in range(0, T + 1, every):
        rows = [s[t] for s in played if t < len(s)]
        out[t] = {"places": len(rows),
                  "agents": median(r["agents"] for r in rows),
                  "residents": median(r["agents"] - r["mine"] for r in rows),
                  "links": median(r["links"] for r in rows),
                  "richest": median(r["richest"] for r in rows)} if rows else None
    return out


def worlds_at_the_end(name: str, chance: Optional[float] = None) -> Dict[str, Dict[str, int]]:
    """Each place played to its last iteration (its raider still alive): the world's agents, the residents' and
    its richest holding then."""
    out: Dict[str, Dict[str, int]] = {}
    for (world, place), run_id, trial in _frozen_trials(name, chance):
        path = os.path.join(gol_store.run_dir(run_id), "result.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            series = json.load(f)["result"]["series"]
        if len(series) > int(trial["T"]):
            last = series[int(trial["T"])]
            out[f"{world} {place}"] = {"agents": last["agents"], "residents": last["agents"] - last["mine"],
                                       "richest": last["richest"]}
    return dict(sorted(out.items()))


def sources_before() -> Optional[Dict[str, Dict[str, Any]]]:
    """
    The two worlds the raider was planted in, with their brains mutating and no raider, over the last 1,000
    iterations their runs played before it was planted: their agents (least, median, most) and the median of
    their richest holding, at the end of each iteration. None if a run's record is not on this machine.
    """
    import gol_record
    out: Dict[str, Dict[str, Any]] = {}
    for run in SOURCES:
        try:
            rows = gol_record.read_stats(run)
        except (OSError, ValueError):
            return None
        last = {}
        for row in rows:
            last[row["iteration"]] = row
        span = [last[t] for t in sorted(last) if ERA - 1000 <= t < ERA]
        agents = [row["nodes"] for row in span]
        out[run] = {"from": span[0]["iteration"], "to": span[-1]["iteration"], "least": min(agents),
                    "median": median(agents), "most": max(agents),
                    "richest": median(row["maxTokens"] for row in span)}
    return out


def same_on_another_python(name: str) -> Optional[Dict[str, Any]]:
    """
    Sixteen of this plan's trials were first played on another Python by mistake and set aside in ARCHIVE, and
    the lab then played every trial again on its own. How many of those set aside have the same record, row
    for row, as the trial played again, and on which Pythons and numpys each set was played. None if the
    folder is not on this machine.
    """
    if not os.path.isdir(ARCHIVE):
        return None

    def environment(result: Dict[str, Any]) -> str:
        env = result.get("environment") or {}
        return f"python {env.get('python')}, numpy {env.get('numpy')}"

    same, differ, old_envs, new_envs = 0, 0, set(), set()
    for _key, run_id, _trial in _frozen_trials(name):
        old, new = os.path.join(ARCHIVE, run_id, "result.json"), os.path.join(gol_store.run_dir(run_id), "result.json")
        if not (os.path.exists(old) and os.path.exists(new)):
            continue
        with open(old) as f:
            a = json.load(f)
        with open(new) as f:
            b = json.load(f)
        old_envs.add(environment(a))
        new_envs.add(environment(b))
        if a["result"]["series"] == b["result"]["series"]:
            same += 1
        else:
            differ += 1
    return {"same": same, "differ": differ, "first": sorted(old_envs), "again": sorted(new_envs)}


def afterwards(test: Plantings, control: Plantings, pairs: Dict[str, Any]) -> Dict[str, Any]:
    places = {NAME: per_place(test), CONTROL: per_place(control)}
    return {
        # The paired line read the other way, since every place that differs ended below the control.
        "below_by_chance": (stats.at_least_by_chance(pairs["below"], pairs["above"] + pairs["below"])
                            if pairs["above"] + pairs["below"] else None),
        "died_out": {n: sum(v is not None and v["died_at"] is not None for v in p.values()) for n, p in places.items()},
        "most_at": {n: median(v["most_at"] for v in p.values() if v is not None) for n, p in places.items()},
        "worlds_beside": {NAME: worlds_beside(NAME), CONTROL: worlds_beside(CONTROL)},
        "worlds_at_the_end": {NAME: worlds_at_the_end(NAME), CONTROL: worlds_at_the_end(CONTROL)},
        "sources_before": sources_before(),
        "same_on_another_python": same_on_another_python(NAME)}


def main() -> Dict[str, Any]:
    test, control = frozen_raiders(NAME), frozen_raiders(CONTROL)
    theirs = fall(control)
    control_check(theirs)
    own, pairs = fall(test), paired(test, control)
    out = {"experiment": NAME, "control": CONTROL,
           "reading": {"verdict": verdict(own, pairs), "fall": own, "control_fall": theirs, "paired": pairs},
           "over_time": {NAME: curves(test), CONTROL: curves(control)},
           "plantings": {NAME: per_place(test), CONTROL: per_place(control)},
           "afterwards": afterwards(test, control, pairs)}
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
    a = got["afterwards"]
    print(f"read afterwards: below the control in {p['below']} of {p['above'] + p['below']} places that differ "
          f"(a fair coin: {a['below_by_chance']:.2g}); died out in {a['died_out'][NAME]} places "
          f"({a['died_out'][CONTROL]} in Experiment 89); the most tokens held at iteration {a['most_at'][NAME]:g} "
          f"(Experiment 89: {a['most_at'][CONTROL]:g}), medians")
    for name in (NAME, CONTROL):
        print(f"the world beside the raider, {name}:")
        for t, w in a["worlds_beside"][name].items():
            if w:
                print(f"  {t:5}: {w['places']:2} places, agents {w['agents']:g}, residents {w['residents']:g}, "
                      f"links {w['links']:g}, richest {w['richest']:g}")
    for run, s in (a["sources_before"] or {}).items():
        print(f"{run} from {s['from']} to {s['to']}, mutating, no raider: agents {s['least']} to {s['most']} "
              f"(median {s['median']:g}), richest {s['richest']:g} (median)")
    same = a["same_on_another_python"]
    if same:
        print(f"played on {', '.join(same['first'])} and again on {', '.join(same['again'])}: "
              f"the same record in {same['same']} of {same['same'] + same['differ']}")

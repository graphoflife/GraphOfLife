"""
Experiment 91's reader: does the world grow when no brain mutates? (book/experiments/E91.json,
book/pages/does-mutation-hold-the-residents-back.md)

Worlds 2 and 3 of Experiment 16 (B2-10000-s002 and -s003) as their archives keep them at iteration 2,000, each
played on for 1,000 iterations with nothing planted, ten seeds each, two ways: no brain mutates, and brains mutate
as in B2 (its own chance, 0.2).

By the thesis's lines, written before any trial was played:
    size        a world's agents averaged over iterations 501 to 1,000 of the trial (a world that died counts as
                none from then on)
    pair        the same world with the same seed, played both ways
    holds       the world where no brain mutates is the larger in at least three quarters of the 20 pairs
    fails       it is the larger in half of them or fewer
    not shown   anything between

The control, read first: the same measure on Experiments 90 and 89, the frozen raider with no brain mutating and
with B2's chance, where the world with no brain mutating grew around the raider. In the places played to
iteration 1,000 in both, it must find Experiment 90's world the larger in at least three quarters.

Reported beside it, with no line: each world's pairs on their own; the medians of each way's agents, links and
richest holding every 50 iterations in each world; the sizes at iteration 1,000; and the two worlds over the
1,000 iterations their runs played before iteration 2,000, with their brains mutating and no raider, in windows
of 250 iterations.

    python3 research/strategies/e91.py      prints the reading and writes research/strategies/e91.json
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "method"))

import gol_plan  # noqa: E402
import gol_store  # noqa: E402
import stats  # noqa: E402

NAME = "E91"
FROM = 500          # a world's size is its agents averaged over the iterations after this one, to the end
EVERY = 50          # iterations between the points of the curves reported beside the reading
ERA = 2000          # the iteration the worlds are played on from
SOURCES = ("B2-10000-s002", "B2-10000-s003")
WINDOW = 250        # the windows the worlds' own records are read in, before iteration 2,000
OFF, ON = "no brain mutates", "brains mutate as in B2"

Series = List[Dict[str, int]]


def median(values) -> Optional[float]:
    values = list(values)
    return statistics.median(values) if values else None


def result(run_id: str) -> Optional[Series]:
    """A trial's series, one row after every iteration, None while unplayed."""
    path = os.path.join(gol_store.run_dir(run_id), "result.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        series = json.load(f)["result"]["series"]
    assert [row["t"] for row in series] == list(range(len(series))), f"{run_id}: a series with a gap"
    return series


def size(series: Series, T: int) -> float:
    """The world's agents averaged over iterations FROM + 1 to T; a world that died counts as none from then on."""
    values = [series[t]["agents"] if t < len(series) else 0 for t in range(FROM + 1, T + 1)]
    return sum(values) / len(values)


def sequels(name: str) -> Dict[Tuple[str, int, str], Optional[Series]]:
    """A plan's sequels: (world, seed, way) to the trial's series, None while unplayed."""
    out: Dict[Tuple[str, int, str], Optional[Series]] = {}
    for found in gol_plan.trials_of(name):
        trial = found["trial"]
        chance = (trial.get("rules") or {}).get("mutation_probability")
        way = OFF if chance == 0 else ON if chance is None else f"chance {chance:g}"
        out[(trial["run"], int(trial["seed"]), way)] = result(gol_plan.trial_id_for(trial))
    return out


def pairs(played: Dict[Tuple[str, int, str], Optional[Series]], T: int) -> Dict[Tuple[str, int], Tuple[float, float]]:
    """Each world and seed played both ways: (its size where no brain mutates, its size where brains mutate)."""
    out = {}
    for (world, seed, way), series in played.items():
        other = played.get((world, seed, ON))
        if way == OFF and series is not None and other is not None:
            out[(world, seed)] = (size(series, T), size(other, T))
    return dict(sorted(out.items()))


def count(both: Dict[Any, Tuple[float, float]]) -> Dict[str, Any]:
    """In how many pairs the first is the larger, and how likely that many or more is for a fair coin."""
    larger = sum(a > b for a, b in both.values())
    smaller = sum(a < b for a, b in both.values())
    return {"pairs": len(both), "larger": larger, "smaller": smaller,
            "chance": stats.at_least_by_chance(larger, len(both)) if both else None,
            "difference": median(a - b for a, b in both.values())}


def verdict(reading: Dict[str, Any], expected: int) -> str:
    """The thesis's three outcomes, once every pair is played."""
    if reading["pairs"] < expected:
        return f"not read yet: {reading['pairs']} of {expected} pairs played"
    if 4 * reading["larger"] >= 3 * reading["pairs"]:
        return "holds"
    if 2 * reading["larger"] <= reading["pairs"]:
        return "fails"
    return "not shown"


def control() -> Dict[str, Any]:
    """
    The positive control: the same measure on Experiments 90 (no brain mutates) and 89 (B2's chance), the frozen
    raider in the same places, where the world with no brain mutating grew around the raider. A trial there stops
    when its raider is gone, so only the places played to iteration 1,000 in both are compared.
    """
    import e90
    ends = {}
    for name in ("E90", "E89"):
        for key, run_id, trial in e90._frozen_trials(name):
            series = result(run_id)
            if series is not None and len(series) > int(trial["T"]):
                ends.setdefault(key, {})[name] = size(series, int(trial["T"]))
    both = {f"{world} {place}": (v["E90"], v["E89"]) for (world, place), v in sorted(ends.items())
            if "E90" in v and "E89" in v}
    out = count(both)
    out["places"] = {k: {"E90": round(a, 1), "E89": round(b, 1)} for k, (a, b) in both.items()}
    return out


def control_check(found: Dict[str, Any]) -> None:
    if not (found["pairs"] and 4 * found["larger"] >= 3 * found["pairs"]):
        raise AssertionError(f"the measure does not find the growth Experiment 90 showed: {found}")


def curves(played: Dict[Tuple[str, int, str], Optional[Series]]) -> Dict[str, Dict[str, Dict[int, Any]]]:
    """Each world and way: the medians over its played seeds of the agents, links and richest holding every
    EVERY iterations (a world that died counts as none)."""
    out: Dict[str, Dict[str, Dict[int, Any]]] = {}
    for world in SOURCES:
        for way in (OFF, ON):
            runs = [s for (w, _seed, v), s in played.items() if w == world and v == way and s is not None]
            if not runs:
                continue
            T = max(len(s) - 1 for s in runs)
            out.setdefault(world, {})[way] = {
                t: {of: median(s[t][of] if t < len(s) else 0 for s in runs) for of in ("agents", "links", "richest")}
                for t in range(0, T + 1, EVERY)}
    return out


def at_the_end(played: Dict[Tuple[str, int, str], Optional[Series]], T: int) -> Dict[str, Dict[str, Any]]:
    """Each played trial's size (the line's measure), and its agents and richest holding at its last iteration."""
    out = {}
    for (world, seed, way), s in sorted(played.items()):
        if s is not None:
            last = s[T] if T < len(s) else {"agents": 0, "richest": 0}
            out[f"{world} seed {seed}, {way}"] = {"size": round(size(s, T), 1), "agents": last["agents"],
                                                  "richest": last["richest"]}
    return out


def sources_before() -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """
    The two worlds over the 1,000 iterations their runs played before iteration 2,000, with their brains mutating
    and no raider: their agents averaged over each window of WINDOW iterations, with the least and the most, and
    the median of their richest holding, at the end of each iteration. None if a run's record is not on this
    machine.
    """
    import gol_record
    out: Dict[str, List[Dict[str, Any]]] = {}
    for run in SOURCES:
        try:
            rows = gol_record.read_stats(run)
        except (OSError, ValueError):
            return None
        last = {}
        for row in rows:
            last[row["iteration"]] = row
        windows = []
        for start in range(ERA - 1000, ERA, WINDOW):
            span = [last[t] for t in range(start, start + WINDOW) if t in last]
            agents = [row["nodes"] for row in span]
            windows.append({"from": start, "to": start + WINDOW - 1, "mean": round(sum(agents) / len(agents)),
                            "least": min(agents), "most": max(agents),
                            "richest": median(row["maxTokens"] for row in span)})
        out[run] = windows
    return out


def main() -> Dict[str, Any]:
    found = control()
    control_check(found)
    played = sequels(NAME)
    T = gol_plan.read_plan(NAME)["trials"]["T"]
    both = pairs(played, T)
    expected = sum(1 for (_w, _s, way) in played if way == OFF)
    reading = count(both)
    out = {"experiment": NAME,
           "reading": {"verdict": verdict(reading, expected), "played": sum(s is not None for s in played.values()),
                       "trials": len(played), **reading,
                       "by_world": {world: count({k: v for k, v in both.items() if k[0] == world}) for world in SOURCES}},
           "control": found,
           "beside": {"over_time": curves(played), "at_the_end": at_the_end(played, T),
                      "sources_before": sources_before()}}
    with open(os.path.join(HERE, "e91.json"), "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    return out


if __name__ == "__main__":
    got = main()
    c = got["control"]
    print(f"control, Experiments 90 against 89 in the {c['pairs']} places played to the end in both: "
          f"the world without mutation larger in {c['larger']} (a fair coin: {c['chance']:.2g}); "
          f"median difference {c['difference']:+.1f} agents")
    r = got["reading"]
    print(f"played {r['played']} of {r['trials']} trials; pairs {r['pairs']}: larger without mutation in "
          f"{r['larger']}, smaller in {r['smaller']}"
          + (f" (a fair coin: {r['chance']:.2g}); median difference {r['difference']:+.1f} agents" if r["pairs"] else ""))
    print("verdict:", r["verdict"])
    for run, windows in (got["beside"]["sources_before"] or {}).items():
        print(f"{run} before {ERA}, mutating, no raider: "
              + "; ".join(f"{w['from']}-{w['to']}: mean {w['mean']:g} ({w['least']} to {w['most']}), richest {w['richest']:g}"
                          for w in windows))

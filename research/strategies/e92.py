"""
Experiment 92's reader: does the frozen raider gain with the residents' chance of a mutation?
(book/experiments/E92.json, book/pages/does-mutation-hold-the-residents-back.md)

The raider frozen, planted in a twentieth of worlds 2 and 3 of Experiment 16 at iteration 2,000, in the same ten
places each as Experiments 89 and 90, with one change: a copied brain mutates with a chance of 0.1 (half B2's) in
one set and 0.4 (twice B2's) in the other. The raider's own brains never mutate, so only the residents' chance
differs. Each plays 1,000 iterations and is read beside Experiment 89's frozen raider in the same place, where
brains mutate with B2's own chance of 0.2.

By the thesis's lines, written before any trial was played:
    share       the raider's share of the world's tokens at iteration 1,000 (a raider gone by then holds none)
    holds       the share at 0.4 is above Experiment 89's in the same place in at least three quarters of the
                places where the two differ, and the share at 0.1 below Experiment 89's in at least three
                quarters of the places where those two differ
    fails       the share at 0.4 is below Experiment 89's in three quarters or more of the places where the two
                differ, or the share at 0.1 above it in three quarters or more
    not shown   anything between

The control, read first: the same reading of Experiments 89 and 90 must find, place by place, the shares at
iteration 1,000 that their reader found (research/strategies/e90.json).

Reported beside it, with no line: the four chances side by side in each place (none from Experiment 90, 0.1, 0.2
from Experiment 89, 0.4); the medians of the shares of the tokens and of the agents every 50 iterations (a raider
gone counted as none); the fall from iteration 500 to 1,000 at each chance; where and when the raider died out;
and the world around it every 250 iterations (its agents, the residents', its links and its richest holding).

    python3 research/strategies/e92.py      prints the reading and writes research/strategies/e92.json
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import e90  # noqa: E402  (puts the repository and research/method on the path)
import stats  # noqa: E402
from e90 import Plantings, curves, fall, median, paired, per_place, share_at  # noqa: E402

NAME, CONTROL, NONE = "E92", "E89", "E90"
HALF, TWICE = 0.1, 0.4      # the residents' chance of a mutation in this experiment's two sets
B2 = 0.2                    # B2's own chance, Experiment 89's; Experiment 90's is 0


def line(pairs: Dict[str, Any], way: str) -> bool:
    """Whether three quarters or more of the places where the two differ went `way` ("above" or "below")."""
    differ = pairs["above"] + pairs["below"]
    return differ > 0 and 4 * pairs[way] >= 3 * differ


def verdict(twice: Dict[str, Any], half: Dict[str, Any], played: int, places: int) -> str:
    """The thesis's three outcomes, once every trial is played."""
    if played < places:
        return f"not read yet: {played} of {places} trials played"
    if line(twice, "below") or line(half, "above"):
        return "fails"
    if line(twice, "above") and line(half, "below"):
        return "holds"
    return "not shown"


def control_check(control: Plantings, none: Plantings) -> None:
    """The two experiments already played must read, place by place, as their reader found them."""
    with open(os.path.join(HERE, "e90.json")) as f:
        theirs = json.load(f)["plantings"]
    for name, plantings in ((CONTROL, control), (NONE, none)):
        mine = {f"{world} {place}": round(share_at(v, v["T"]), 9) for (world, place), v in plantings.items()}
        found = {key: round(v["tokens_end"], 9) for key, v in theirs[name].items()}
        if mine != found:
            raise AssertionError(f"{name} reads {mine}, where Experiment 90's reader found {found}")


def side_by_side(by_chance: Dict[float, Plantings]) -> Dict[str, Dict[str, Optional[float]]]:
    """Each place's share of the tokens at iteration 1,000 at every chance, None while unplayed."""
    places = sorted(set().union(*by_chance.values()))
    return {f"{world} {place}": {f"{chance:g}": (share_at(p[(world, place)], p[(world, place)]["T"])
                                                if p.get((world, place)) is not None else None)
                                 for chance, p in sorted(by_chance.items())}
            for world, place in places}


def rising(table: Dict[str, Dict[str, Optional[float]]]) -> Dict[str, int]:
    """In how many places, of those played at every chance, the share rises at every step of the chance, never
    falls, or falls at least once."""
    out = {"places": 0, "rises_every_step": 0, "never_falls": 0, "falls_somewhere": 0}
    for shares in table.values():
        values = list(shares.values())
        if any(v is None for v in values):
            continue
        out["places"] += 1
        steps = [b - a for a, b in zip(values, values[1:])]
        out["rises_every_step"] += all(s > 0 for s in steps)
        out["never_falls"] += all(s >= 0 for s in steps)
        out["falls_somewhere"] += any(s < 0 for s in steps)
    return out


def main() -> Dict[str, Any]:
    control, none = e90.frozen_raiders(CONTROL), e90.frozen_raiders(NONE)
    control_check(control, none)
    half, twice = e90.frozen_raiders(NAME, HALF), e90.frozen_raiders(NAME, TWICE)
    by_chance = {0.0: none, HALF: half, B2: control, TWICE: twice}
    played = sum(v is not None for v in (*half.values(), *twice.values()))
    places = len(half) + len(twice)
    pairs_twice, pairs_half = paired(twice, control), paired(half, control)
    table = side_by_side(by_chance)
    named = {0.0: NONE, HALF: f"{NAME} at {HALF:g}", B2: CONTROL, TWICE: f"{NAME} at {TWICE:g}"}
    out = {"experiment": NAME, "control": CONTROL,
           "reading": {"verdict": verdict(pairs_twice, pairs_half, played, places), "played": played,
                       "places": places, "twice": pairs_twice, "half": pairs_half},
           "beside": {
               "shares": table,
               "rising": rising(table),
               "fall": {named[c]: fall(p) for c, p in by_chance.items()},
               "over_time": {named[c]: curves(p) for c, p in by_chance.items()},
               "plantings": {named[c]: per_place(p) for c, p in by_chance.items()},
               "died_out": {named[c]: sum(v is not None and v["died_at"] is not None for v in per_place(p).values())
                            for c, p in by_chance.items()},
               "median_share": {named[c]: median(share_at(v, v["T"]) for v in p.values() if v is not None)
                                for c, p in by_chance.items()},
               "worlds_beside": {named[HALF]: e90.worlds_beside(NAME, chance=HALF),
                                 named[TWICE]: e90.worlds_beside(NAME, chance=TWICE)}}}
    with open(os.path.join(HERE, "e92.json"), "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    return out


if __name__ == "__main__":
    got = main()
    r, b = got["reading"], got["beside"]
    print(f"played {r['played']} of {r['places']} trials")
    for label, p in ((f"at {TWICE:g} against Experiment 89 (0.2)", r["twice"]),
                     (f"at {HALF:g} against Experiment 89 (0.2)", r["half"])):
        print(f"{label}: above in {p['above']}, below in {p['below']} of {p['pairs']} places played in both"
              + (f" (a fair coin, the larger side: "
                 f"{stats.at_least_by_chance(max(p['above'], p['below']), p['above'] + p['below']):.2g}); "
                 f"median difference {p['difference']:+.3f}" if p["above"] + p["below"] else ""))
    print("verdict:", r["verdict"])
    for name, m in b["median_share"].items():
        print(f"  {name}: median share at the end {m if m is None else round(m, 4)}, died out in "
              f"{b['died_out'][name]}")
    print("rising with the chance, places played at all four:", b["rising"])

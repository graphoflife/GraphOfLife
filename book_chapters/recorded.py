# -*- coding: utf-8 -*-
"""
What the recorded worlds show: every run of the lab read the same way, without
a thesis (step 2 of the plan of 10 December 2026, Track A). Three cards per
run, joined by research/atlas/outliers.py into research/atlas/outliers.json:
the statistics (scorecard.py), the kept worlds (keptcard.py) and the lines of
descent counted from every frame (linecard.py); and five cards of the
evolution tests never run before (expressed, messages, kinds, roles, kin). Nothing is read here but that
file.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

import book_figures as F
from book_chapters.common import BLUE, GREEN, ORANGE, RED, VIOLET
from book_chapters.dynamics import spearman
from book_figures import chapter, dots, recipe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATLAS = os.path.join(ROOT, "research", "atlas")
TABLE = os.path.join(ATLAS, "outliers.json")

#: The experiments in five groups, by what they played (their numbers are the order they were planned in).
GROUPS = [("first experiments (1 to 39)", 1, 39, BLUE),
          ("round 3 (40 to 42)", 40, 42, ORANGE),
          ("long runs (43 to 48)", 43, 48, VIOLET),
          ("worlds of equals, head counts (49 to 78)", 49, 78, GREEN),
          ("since (79 on)", 79, 10 ** 6, RED)]
SHORT = ["1–39", "40–42", "43–48", "49–78", "79 on"]

RUNS = ("every run of the lab that played past iteration 100 (the statistics), that kept three worlds or more after "
        "the first (the kept worlds), or that kept every frame as well (the lines); for the evolution tests, every "
        "run with a kept world after the first, or with every frame")
DATA = ("`research/atlas/outliers.json`, which joins three cards a run: `scorecard.json` (`research/atlas/"
        "scorecard.py`, each run's `stats.jsonl`), `keptcard.json` (`keptcard.py`, the run's kept worlds in "
        "`archive/`) and `linecard.json` (`linecard.py`, every frame), and the cards of the evolution tests, "
        "`expressed.json`, `messages.json`, `kinds.json`, `roles.json` and `kin.json` (each by the script of its name)")


def group_of(experiment: str) -> Optional[int]:
    try:
        n = int(experiment[1:])
    except (TypeError, ValueError):
        return None
    return next((k for k, (_, lo, hi, _) in enumerate(GROUPS) if lo <= n <= hi), None)


def by_group(rows: List[Dict[str, Any]], key: str) -> List[List[float]]:
    out: List[List[float]] = [[] for _ in GROUPS]
    for r in rows:
        k = group_of(r["experiment"])
        if k is not None and r.get(key) is not None and np.isfinite(r[key]):
            out[k].append(float(r[key]))
    return out


def name(r: Dict[str, Any]) -> Dict[str, str]:
    return {"text": f"{r['experiment']}: {r['condition']}", "href": f"run:{r['run']}"}


def group_dots(ch: F.Chapter, figure: str, rows: List[Dict[str, Any]], key: str, *, title: str, label: str,
               caption: str, steps: List[str], log: bool = False, lo: Optional[float] = None,
               hi: Optional[float] = None) -> None:
    groups = by_group(rows, key)
    y: Dict[str, Any] = {"label": label}
    if log:
        y["log"] = True
    if lo is not None:
        y["min"] = lo
    if hi is not None:
        y["max"] = hi
    ch.figure(figure, title=title, x={"label": "experiments", "categories": SHORT}, y=y,
              series=dots(SHORT, groups, [g[3] for g in GROUPS]), legend=False, caption=caption,
              recipe=recipe(RUNS, DATA, steps))
    ch.number(figure, {SHORT[k]: F.describe(v) if v else None for k, v in enumerate(groups)})


@chapter
def recorded(ch: F.Chapter) -> None:
    with open(TABLE) as f:
        d = json.load(f)
    rows = [r for r in d["table"] if r.get("experiment")]
    ch.number("counts", {
        "runs": len(d["table"]), "named": len(rows),
        "statistics": sum("agents" in r for r in rows),
        "kept": sum("held_first_last" in r for r in rows),
        "lines": sum("share_of_chance" in r for r in rows),
        "groups": {SHORT[k]: sum(group_of(r["experiment"]) == k for r in rows) for k in range(len(GROUPS))}})

    kept = [r for r in rows if "held_first_last" in r]
    ch.number("never_below_half", {
        SHORT[k]: [sum(1 for r in kept if group_of(r["experiment"]) == k and "half_life" not in r),
                   sum(1 for r in kept if group_of(r["experiment"]) == k)] for k in range(len(GROUPS))})

    group_dots(ch, "held", kept, "held_first_last", title="How much of the mean brain lasts",
               label="the mean brain at the last kept world, against the first (cosine)", lo=-0.1, hi=1.05,
               caption="Each dot is a run with three kept worlds or more after the first, in the group of "
                       "experiments it was played in; the bar is the group's median. Up is how alike the average "
                       "brain of the run's last kept world is to that of its first: 1, the same weights; 0, "
                       "nothing in common. The runs are of different lengths, so the next figure reads the same "
                       "thing in a way that does not depend on that.",
               steps=["Average the brains of every agent alive in each kept world, weight by weight.",
                      "The cosine between the average of the first kept world after iteration 0 and that of the "
                      "last."])

    group_dots(ch, "halflife", kept, "half_life", log=True,
               title="How soon the mean brain is half replaced",
               label="iterations until the mean brain is less than half like it was",
               caption="Each dot is a run whose average brain, between two of its kept worlds, fell below one half "
                       "alike (cosine) at some lag; up is the shortest such lag, in iterations. Runs whose mean brain "
                       "never fell below half are left out; the page counts them.",
               steps=["For every pair of kept worlds, the cosine between their average brains.",
                      "Averaged over the pairs of each lag; the half-life is the first lag whose average is "
                      "below 0.5."])

    group_dots(ch, "alike", kept, "alike", lo=0, hi=1.02,
               title="How alike two agents of one world are",
               label="mean cosine between two living agents' brains",
               caption="Each dot is a run: the mean likeness (cosine) of two agents' brains within one kept world, "
                       "the median over the run's kept worlds.",
               steps=["In each kept world, the cosine between the brains of pairs of living agents, averaged.",
                      "The median over the run's kept worlds."])

    # Bodies against brains: how old the agents are, and how much of the mean brain lasts.
    pts = [(r["median_age"], r["held_first_last"], group_of(r["experiment"])) for r in kept
           if r.get("median_age") and group_of(r["experiment"]) is not None]
    ch.figure("bodies", title="Old bodies, young brains",
              x={"label": "median age of the living agents (iterations)", "log": True},
              y={"label": "the mean brain at the last kept world, against the first", "min": -0.1, "max": 1.05},
              series=[{"label": GROUPS[k][0], "x": [p[0] for p in pts if p[2] == k],
                       "y": [p[1] for p in pts if p[2] == k], "points": True, "size": 6, "colour": GROUPS[k][3],
                       "alpha": 0.8} for k in range(len(GROUPS))],
              caption="Each dot is a run with three kept worlds or more. Across, the median age of the agents "
                      "alive in its kept worlds (the median over the kept worlds). An agent's age is its node's: "
                      "a node taken in a game keeps its id and its age but gets the winner's brain, so a world can "
                      "have old bodies and young brains. Up, as in the first figure, how much of the average brain "
                      "lasts from the first kept world to the last.",
              recipe=recipe(RUNS, DATA, ["Read each run's median age and likeness from `keptcard.json`."]))
    ages = [p[0] for p in pts]
    helds = [p[1] for p in pts]
    ch.number("bodies", {"rho": spearman(np.array(ages), np.array(helds)), "runs": len(pts)})

    lines = [r for r in rows if r.get("share_of_chance") is not None]
    group_dots(ch, "lines", lines, "share_of_chance", log=True,
               title="Are the lines that last changed more or less than chance?",
               label="changes on the lines that last, over chance",
               caption="Each dot is a run that kept every frame and three worlds or more. Between two kept "
                       "worlds, every living agent's line of descent went through so many copies (births and "
                       "nodes won) and so many changes of brain. Chance is what those copies would bring if no "
                       "change were kept or lost for what it does: the line's births times the share of all "
                       "births in the world that were changed in the same stretch, plus its nodes won times the "
                       "same share of all nodes won. Up is the line's changes over chance, "
                       "averaged over the stretches after the first: below 1, the lines that last were changed "
                       "less often than chance gives, so changes cost; near 1, changes neither help nor cost; "
                       "above 1, changed brains were favoured.",
               steps=["One pass over the frames: every agent carries its line's copies and changes, and its "
                      "ancestor's counts at the last kept world.",
                      "At each kept world, the difference averaged over the living, and the whole world's share "
                      "of changed births and of changed nodes won in the same stretch.",
                      "The line's changes over its births and nodes won times those shares, averaged over the "
                      "stretches."])

    shares = np.array([r["share_of_chance"] for r in lines if np.isfinite(r["share_of_chance"])])
    ch.number("lines_summary", {
        "runs": int(len(shares)), "median": float(np.median(shares)),
        "quartiles": [float(np.quantile(shares, 0.25)), float(np.quantile(shares, 0.75))],
        "within_tenth": int(((shares >= 0.9) & (shares <= 1.1)).sum()), "above": int((shares > 1.1).sum()),
        "below": int((shares < 0.9).sum())})
    # Split by whether the world mixes brains at birth: there a mix with another genotype counts as a change.
    with open(os.path.join(ATLAS, "linecard.json")) as f:
        mixing = {c["run"]: c.get("mixing") for c in json.load(f)["worlds"]}
    split = {}
    for m, label in ((True, "mixing"), (False, "copying")):
        v = np.array([r["share_of_chance"] for r in lines if mixing.get(r["run"]) is m
                      and np.isfinite(r["share_of_chance"])])
        split[label] = {"runs": int(len(v)), "median": float(np.median(v)) if len(v) else None,
                        "above": int((v > 1.1).sum()), "below": int((v < 0.9).sum()),
                        "max": float(v.max()) if len(v) else None}
    ch.number("lines_by_mixing", split)

    # The evolution tests of did-evolution-happen.md never run before (Track A 5), one figure each.
    tests = [
        ("expressed", "spread_ratio", "Do changes that spread alter behaviour as chance does? (test 5)",
         "behaviour changed by a spread change, over a fresh one", True,
         "Each dot is a run with kept worlds that does not mix at birth. In each kept world, a genotype alive "
         "beside the genotype it changed from, and carried by two agents or more, is a change that was copied "
         "and lasted. Up is how often it makes its brain decide differently from its parent's, over how often "
         "fresh changes of the same parent by the world's own mutation do: below 1, behaviour is held in "
         "place; near 1, it drifts; above 1, new behaviour is favoured.",
         ["In up to five kept worlds, up to 60 pairs of parent and child genotypes alive together.",
          "Both shown 40 situations of that world; the share in which they decide differently (child's share, "
          "first stake).", "The same for four fresh changes of each parent; the ratio over the pairs whose "
          "child is carried by two agents or more (`research/atlas/expressed.py`)."]),
        ("messages", "heed", "Do brains make more of messages than of noise? (test 8)",
         "decisions changed by redrawn messages, over by redrawn noise", True,
         "Each dot is a run with messages and noise inputs and a kept world at iteration 0. Up is, at the last "
         "kept world, how often a brain decides differently when what it hears is drawn afresh, over how often "
         "it does when its noise inputs are: 1, it treats messages as noise; above 1, it listens to messages "
         "and has learned to ignore the noise. The founders' random brains are near 1.",
         ["30 brains and 30 situations of the kept world.", "Every heard bit, then every noise bit, drawn with "
          "chance one half; the share of situations in which the decision changes (`research/atlas/"
          "messages.py`)."]),
        ("kinds", "late_novelty", "Does a world keep making new kinds of behaviour? (test 10)",
         "an era's distance from the past, over from its own", True,
         "Each dot is a run with two kept worlds or more after the founders. Every brain is shown one set of "
         "situations from all the kept worlds read; an era's novelty is how far its brains are from the nearest "
         "brain of any earlier era, over how far from the nearest other of their own. Up is the novelty of the "
         "second half of the eras. A world where nothing is selected is above 1 too, since contemporaries share "
         "recent ancestors: read it across worlds, not against 1.",
         ["30 brains of distinct genotypes from up to eight kept worlds; eight situations from each.",
          "Distances: the share of situations in which two brains decide differently (`research/atlas/"
          "kinds.py`)."]),
        ("roles", "roles_over_chance", "Do hubs and leaves carry different brains? (test 11)",
         "hub against leaf, over the same with places shuffled", True,
         "Each dot is a run with kept worlds. In each, 20 brains of the agents with the most links (the top "
         "quarter) and 20 of those with the fewest are shown the same situations; up is how far a hub's brain is "
         "from a leaf's, over how far two of one group are, divided by the same with the places shuffled. Above "
         "1: roles.",
         ["Up to five kept worlds; 30 situations each; 200 shuffles (`research/atlas/roles.py`)."]),
        ("kin", "gifts_over_chance", "Do agents give to kin more than their place gives them? (test 9)",
         "kin share of stakes that took nothing, over kin share of neighbours", True,
         "Each dot is a run that kept every frame. A stake on a neighbour's node that took nothing went to its "
         "holder: a gift. Up is the share of such tokens that went to an agent of the giver's own genotype, in "
         "the run's last 200 iterations, over the share its kin make up among its neighbours: above 1, kin are "
         "helped.",
         ["Every game of the last 200 iterations: each staker's stakes on neighbours, the winners, the "
          "genotypes before the game (`research/atlas/kin.py`)."]),
        ("room", "shrinks", "Is there less room for a better reply as a run goes on? (test 7)",
         "best reply's gain at the last kept world, over at the first", True,
         "Each dot is one run of each condition whose game the check knows (all stakes at once, the largest "
         "stake wins, no pools, islands or guards). An agent's best reply to the others' stakes, from a handful "
         "tried, gains it so many nodes in one game; averaged over 60 agents and 4 draws of the others' random "
         "inputs, that is the era's exploitability. Up is the last kept world's over the first's: below 1, the "
         "population climbs towards a top; near 1, the room stays.",
         ["Three kept worlds a run: the first after the founders, the middle one, the last.",
          "Each played on one iteration in memory; replies scored by the engine's own rule "
          "(`research/atlas/room.py`, `research/oee/checks/exploitability.py`)."]),
    ]
    for card, key, title, label, log, caption, steps in tests:
        have = [r for r in rows if r.get(key) is not None and np.isfinite(r[key]) and r[key] > 0]
        if not have:
            continue
        group_dots(ch, f"test_{card}", have, key, log=log, title=title, label=label, caption=caption,
                   steps=steps)
        values = np.array([r[key] for r in have])
        ch.number(f"test_{card}_summary", {"runs": int(len(values)), "median": float(np.median(values)),
                                           "above_tenth": int((values > 1.1).sum()),
                                           "below_tenth": int((values < 0.9).sum())})

    # The other readings of the tests, quoted on the page: the median over the runs that have them.
    more = ("heed_founders", "listen_gain", "speak_gain", "listen_rises", "stakes_over_chance",
            "takeovers_over_chance", "gifts_rise", "spread", "from_founders", "single_ratio", "exploitability", "first", "last")
    ch.number("tests_more", {k: {"runs": len(v), "median": float(np.median(v))} for k in more
                             if (v := [r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])])})

    # The ends of each reading, for the page's table.
    ends = d["ends"]
    labels = {"genotypes": "kinds of brain an agent", "births": "births an agent",
              "culled": "agents culled an iteration", "half_life": "half-life of the mean brain",
              "held_first_last": "mean brain held, first to last", "alike": "two agents alike",
              "median_age": "median age", "share_of_chance": "line changes over chance",
              "change_agents": "agents, second half over first", "change_genotypes":
              "kinds of brain, second half over first", "spread_ratio": "spread changes over chance",
              "heed": "messages heeded over noise", "late_novelty": "late novelty",
              "roles_over_chance": "roles over chance", "gifts_over_chance": "gifts to kin over chance",
              "shrinks": "room for a better reply, last over first"}
    by_run = {r["run"]: r for r in d["table"]}
    table = []
    for key, text in labels.items():
        e = ends.get(key)
        if not e:
            continue
        for side in ("highest", "lowest"):
            for item in e[side][:3]:
                r = by_run.get(item["run"])
                if r and r.get("experiment"):
                    table.append([text, side, name(r), F.describe([item["value"]])["median"]])
    ch.number("table:ends", {"head": ["reading", "end", "world", "value"], "rows": table})

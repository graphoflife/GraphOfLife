"""
Experiment 48: three worlds for 100,000 iterations (A hundred thousand iterations).

The figures are drawn from `research/long/e48.json`, which `python3 research/long/e48.py` reads from the
readout's contests, the three runs' statistics and their kept worlds.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import book_figures as F
from book_chapters.common import BLUE, GREEN, GREY, ORANGE, VIOLET
from book_figures import chapter, recipe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT = os.path.join(ROOT, "research", "long", "e48.json")
WORLDS = (("s4003 strongest first", BLUE), ("s4002 weakest first", ORANGE), ("s4008 weakest first", GREEN))
KINDS = (("5,000 iterations before, checks 10,000 to 50,000", "5,000 iterations before, checks from 55,000 (the thesis)",
          BLUE, True),
         ("iteration 5,000, checks 15,000 to 50,000", "iteration 5,000, checks from 55,000", ORANGE, False),
         (None, "iteration 50,000, checks from 60,000", VIOLET, False))
RUNS = ("The three runs of Experiment 48 (`python3 gol_lab.py run E48`), each 100,000 iterations at 10,000 tokens, "
        "and the 1,128 contests of their readout.")
MADE = "`research/long/e48.json`, which `python3 research/long/e48.py` writes"


def scores(found: Dict[str, Any], early: Any, late: str) -> Dict[int, float]:
    """A run's checks of one kind over the whole run, by the iteration of the check."""
    both = {**(found[early]["scores"] if early else {}), **found[late]["scores"]}
    return {int(era): score for era, score in both.items()}


@chapter
def hundredthousand(ch: F.Chapter) -> None:
    if not os.path.exists(RESULT):
        return
    with open(RESULT, encoding="utf-8") as f:
        out = json.load(f)
    if out["readout"]["thesis"]["verdict"] == "undecided":
        return

    # ---- The readout: every check of every run
    panels: List[Dict[str, Any]] = []
    for name, _ in WORLDS:
        series = [F.area([52500, 100000], [0, 0], [1, 1], GREY, alpha=0.10)]
        for early, late, colour, joined in KINDS:
            s = scores(out["readout"]["runs"][name], early, late)
            if joined:
                series.append(F.line(list(s), list(s.values()), None, colour, width=1.4))
            series.append(F.line(list(s), list(s.values()), None, colour, points=True, size=5, alpha=0.9))
        panels.append({"title": name, "x": {"label": "iteration of the check", "min": 0, "max": 100000},
                       "y": {"label": "score of the later brains", "min": 0, "max": 1}, "series": series,
                       "guides": [{"axis": "y", "at": 0.5, "label": ""}], "legend": False, "height": 240})
    ch.grid("scores", panels, columns=3, title="Every check of the three runs",
            caption="One panel for each world. Each dot is one check: the share of the agents the later brains held "
                    "at the end, the mean of four coins. Blue, joined by a line: against the brains of 5,000 "
                    "iterations before. Orange: against the brains of iteration 5,000. Violet: against the brains "
                    "of iteration 50,000. The dashed line is a tie. The grey field holds the checks from 55,000 to "
                    "100,000; the thesis reads the blue dots in it.",
            recipe=recipe(RUNS, MADE, [
                "For each contest, the later era's share of the agents at its end; a coin is the mean of its two "
                "contests, which play one deal with the two sides in swapped places.",
                "A check's score against one earlier era is the mean of its four coins.",
                "Draw each run's scores against the iteration of the check, one colour for each kind of earlier era."]))

    # ---- How much of a brain lasts
    by_lag, steps = [], []
    for name, colour in WORLDS:
        h = out["held"][name]
        lags = sorted(int(k) for k in h["by_lag"])
        by_lag.append(F.line(lags, [h["by_lag"][str(k)]["mean"] for k in lags], name, colour, width=1.6))
        at = [k["at"] for k in out["kept"][name] if k["at"] >= 5000][1:]
        steps.append(F.line(at, h["steps"], name, colour, width=1.4))
        steps.append(F.line(at, h["steps"], None, colour, points=True, size=4, alpha=0.9))
    ch.grid("held", [
        {"title": "by how far apart two kept worlds are",
         "x": {"label": "iterations apart", "min": 0, "max": 85000},
         "y": {"label": "share of the mean brain still there", "min": -0.05, "max": 0.3},
         "series": by_lag, "guides": [{"axis": "y", "at": 0, "label": ""}], "height": 260},
        {"title": "each kept world against the one before",
         "x": {"label": "iteration", "min": 0, "max": 100000},
         "y": {"label": "share of the mean brain still there", "min": -0.05, "max": 1},
         "series": steps, "guides": [{"axis": "y", "at": 0, "label": ""}], "legend": False, "height": 260}],
        columns=2, title="How much of a brain lasts",
        caption="A world's mean brain is the average of every weight over its agents. How much of it is still there "
                "later is the cosine between the mean brains of two kept worlds: 1 for the same brain, 0 for two "
                "brains with nothing in common. Left: the mean over all pairs of kept worlds from iteration 5,000 "
                "on that lie so far apart; its scale ends at 0.3. Right: every kept world against the one 2,500 "
                "iterations before it. In s4003 one brain "
                "is held for a while, again and again, and then lost; in the other two little or nothing is left "
                "after 2,500 iterations.",
        recipe=recipe(RUNS, MADE, [
            "For each world kept (one every 2,500 iterations, from 5,000 on), write every agent's brain as one row "
            "of all its weights, and average the rows: the mean brain.",
            "The cosine between two mean brains is their inner product over the product of their lengths.",
            "Left: average the cosines of all pairs the same number of iterations apart (lags with fewer than four "
            "pairs are left out). Right: the cosine of each kept world with the one before."]))

    # ---- The course of the three worlds
    panels = []
    for name, colour in WORLDS:
        blocks = out["course"][name]
        x = [b["from"] + 5000 for b in blocks]
        panels.append({"title": name, "x": {"label": "iteration", "min": 0, "max": 100000},
                       "y": {"label": "agents", "min": 0, "max": 7000},
                       "series": [F.area(x, [b["fewest"] for b in blocks], [b["most"] for b in blocks], colour,
                                         alpha=0.15),
                                  F.line(x, [b["nodes"] for b in blocks], None, colour, width=1.6),
                                  F.line(x, [b["nodes"] for b in blocks], None, colour, points=True, size=4)],
                       "legend": False, "height": 220})
    ch.grid("course", panels, columns=3, title="The number of agents, in ten stretches of 10,000 iterations",
            caption="Each dot is a world's mean number of agents after the game over 10,000 iterations. The pale "
                    "band runs from the fewest to the most agents the world had in that stretch. Every stretch "
                    "has its booms and its busts, and no stretch differs from the others.",
            recipe=recipe(RUNS, MADE, [
                "From each run's `stats.jsonl`, the rows after the game (phase 2): `nodes`, the number of agents.",
                "Over each stretch of 10,000 iterations, the mean, the least and the most."]))

    ch.number("thesis", out["readout"]["thesis"])
    ch.number("pooled", out["readout"]["pooled"])

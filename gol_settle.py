"""
When a world of an open round has settled, so that it can end itself.

The author asked on 11 December 2026 for a round that runs for as long as they like, with worlds of 30,000 to
50,000 tokens, and for the length of a world to be chosen well, not fixed: long enough not to stop a world too
early, short enough not to waste the round on worlds where nothing goes on.

A world settles when the lines of descent that last no longer change faster than chance gives them: the reading
of the page "What the recorded worlds show" (research/atlas/linecard.py, version 3), counted by the engine
itself (record_lines), so it costs no contest and no pass over the frames. From the iteration a plan names on,
at every kept world, the changes the living lines went through are summed over the kept worlds of the second
half of the run so far, beside what chance gives them over the same eras; the world has settled when the
first is no more than the second (where nothing was copied, both are nothing: nothing goes on).

No number of the rule is tuned: chance is the world's own rate of changed births and changed nodes won (and,
where brains change in place, of changed brains a game), and the second half is a half. Every so many worlds
of a round play to the end anyway (the plan's audit), and say how often the rule stopped a world that would
have gone on to change faster than chance.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import os

import numpy as np

import gol_store as store
from GraphOfLife import LINE_COUNTS, LINE_WHOLE

#: How a run that settled ends (gol_run.advance returns it, the lab counts it done).
SETTLED = "settled"


def _kept_lines(run_id: str, at: int) -> Dict[str, np.ndarray]:
    """Only the counted lines of a kept world, not the whole world."""
    with np.load(store.archive_path(run_id, at)) as blob:
        return {"lines": blob["lines"], "line_whole": blob["line_whole"]}


def era(run_id: str, at: int, every: int, in_place: bool) -> Dict[str, float]:
    """
    What the living lines went through between the kept worlds of at - every and at: their changes, averaged
    over the living, and what chance gives them (research/atlas/linecard.py, version 3).
    """
    kept, prior = _kept_lines(run_id, at), _kept_lines(run_id, at - every)
    k = len(LINE_COUNTS)
    lines = np.asarray(kept["lines"], dtype=float).reshape(-1, 2 * k)
    if not len(lines):
        return {"changes": 0.0, "chance": 0.0}
    own = dict(zip(LINE_COUNTS, (lines[:, :k] - lines[:, k:]).mean(axis=0)))
    w = {name: float(a - b) for name, a, b in zip(LINE_WHOLE, kept["line_whole"], prior["line_whole"])}

    def rate(changed: float, of: float) -> float:
        return changed / of if of else 0.0

    birth = rate(w["birth_copies_changed"], w["birth_copies"])
    if in_place:
        chance = rate(w["brain_games_changed"], w["brain_games"]) * every + birth * own["births"]
    else:
        conquest = rate(w["copies_changed"] - w["birth_copies_changed"], w["copies"] - w["birth_copies"])
        chance = birth * own["births"] + conquest * own["conquests"]
    return {"changes": float(own["changes"]), "chance": float(chance)}


def reading(run_id: str, at: int, every: int, in_place: bool) -> Dict[str, float]:
    """The lines summed over the eras of the second half of the run so far, (at / 2, at]."""
    eras: List[Dict[str, float]] = [era(run_id, t, every, in_place) for t in range(at, at // 2, -every)
                                    if t - every >= 0]
    return {"eras": len(eras), "changes": sum(e["changes"] for e in eras),
            "chance": sum(e["chance"] for e in eras)}


def settled(run_id: str, iteration: int, after: int, every: int, in_place: bool) -> Optional[str]:
    """SETTLED if the run has settled at this iteration, a kept world from `after` on; else None."""
    if iteration < after or iteration % every:
        return None
    if not os.path.exists(store.archive_path(run_id, iteration)):
        return None
    got = reading(run_id, iteration, every, in_place)
    return SETTLED if got["changes"] <= got["chance"] else None

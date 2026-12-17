"""
Shared statistics for the readers: the band of a mean, rank correlation, the
spread between worlds, and how many worlds a question needs.

New readers import this module; older readers keep their own copies (e51.score,
e48.pooled, scorecard.rank_correlation), which give the same numbers.

The conventions here are the usual ones of statistics, not settings of a world:
a band is two standard errors either side, and a question is planned so that a
real effect of the stated size is seen four times in five (power 0.8) while no
effect is called one at most once in twenty (two-sided 0.05): the same
constants as `gol_analysis.seeds_needed`, which asks for a change as a share of the
mean; `worlds_needed` here asks for a change in the reading's own units (a share of
coins of 0.6 against 0.5, a ratio to chance of 1.1 against 1).
"""
import math
import os
import sys
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from gol_analysis import Z_ALPHA, Z_POWER  # noqa: E402

ALPHA = 0.05
POWER = 0.8


def band(values: Iterable[float], centre: Optional[float] = None) -> Optional[Dict[str, float]]:
    """The mean of independent values and its band, two standard errors either side; with a centre (0.5 for
    a share of coins, 1 for a ratio to chance) also how many values lie above and below it."""
    v = np.asarray(list(values), dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return None
    mean, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(v.size))
    out = {"n": int(v.size), "mean": mean, "low": mean - 2 * se, "high": mean + 2 * se, "sd": float(v.std(ddof=1))}
    if centre is not None:
        out["above"], out["below"] = int((v > centre).sum()), int((v < centre).sum())
    return out


def ranks(x: Sequence[float]) -> np.ndarray:
    """Ranks from 1, ties sharing their average rank."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Spearman's rank correlation with ties averaged; None when either side does not vary."""
    if len(x) != len(y) or len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def pooled_sd(groups: Iterable[Sequence[float]]) -> Optional[Dict[str, float]]:
    """The spread of values about their own group's mean, pooled over groups: each group is one condition,
    each value one world. Groups of one value add nothing."""
    squares, free, n = 0.0, 0, 0
    for g in groups:
        g = np.asarray([x for x in g if x is not None and np.isfinite(x)], dtype=float)
        if g.size < 2:
            continue
        squares += float(((g - g.mean()) ** 2).sum())
        free += g.size - 1
        n += g.size
    if free == 0:
        return None
    return {"sd": math.sqrt(squares / free), "worlds": n, "free": free}


def _z() -> float:
    return Z_ALPHA + Z_POWER


def worlds_needed(sd: float, effect: float, arms: int = 1) -> int:
    """Worlds needed to tell a mean `effect` away from a fixed value (arms=1: one group against 0.5 or 1), or
    two groups apart by `effect` (arms=2: the number for each group)."""
    if effect <= 0 or sd <= 0:
        raise ValueError("effect and spread must be positive")
    return math.ceil(arms * (_z() * sd / effect) ** 2)


def smallest_effect(sd: float, worlds: int, arms: int = 1) -> float:
    """The smallest effect `worlds` worlds (each group, for arms=2) see four times in five."""
    if worlds < 1:
        raise ValueError("at least one world")
    return _z() * sd * math.sqrt(arms / worlds)


def at_least_by_chance(k: int, n: int) -> float:
    """
    The chance that a fair coin comes up the same way at least k times in n tosses: the one-sided sign
    test, for n paired readings that differ (ties left out), k of them one way.
    """
    if not 0 <= k <= n:
        raise ValueError(f"{k} of {n} is not a count of tosses")
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n

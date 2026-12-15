"""
Standing claims: statements read on every recorded world that has the data for them,
not only on the worlds of the experiment that first asked them.

A world takes hours to play. Under the plan of 12 December 2026
(research/plan-2026-12-12.md) each world is read from many sides: every claim
below is checked on all worlds where it applies, from every experiment, and its
evidence grows with every world the lab plays.

A claim says:
    id, words           what is claimed, in a sentence
    source              where it comes from: a proven rung (Goal 1), a guess, or an earlier finding
    condition           the condition of open-ended evolution it bears on (the map page)
    where               which worlds it is about (a test on a world's facts)
    value               the reading of one world (None: this world cannot say)
    kind                "not above" (no more than `centre`), "above" (more than `centre`),
                        "higher in" (the reading higher in worlds where `group` is true than where it is false),
                        or "falls with" / "rises with" (rank correlation of the reading with `against`)
    since               optional, a date: a claim found by looking at the worlds is judged only on worlds
                        made after it was written; the worlds it was found on are shown beside, not judged
    centre              the value of no effect: 1 for a ratio to chance, 0.5 for a share of coins
    matters             the smallest effect the claim counts, stated before reading
    split               optional: read separately for each value of a world's fact (B1 and B2 differ)

Three outcomes, from the band of the mean (two standard errors either side):
    holds       the band says the effect is smaller than `matters` (or, for "above" and "higher in",
                that it is there)
    fails       the band says the opposite
    not shown   the band covers both: too few worlds, or worlds too unlike

The readings come from the tables the atlas and the simple readers have already written
(research/atlas/linecard.json, e83.json, research/simple/kingdoms.json); a world's facts from
its meta.json and the experiments that planned it.

    python3 research/standing/standing.py          prints every claim, writes standing.json
"""
from __future__ import annotations

import datetime
import glob
import json
import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "method"))
sys.path.insert(0, os.path.join(ROOT, "research", "atlas"))

import numpy as np  # noqa: E402

import gol_plan  # noqa: E402
import gol_store  # noqa: E402
import stats  # noqa: E402
from gol_config import SimConfig  # noqa: E402

OUT = os.path.join(HERE, "standing.json")


def load(path: str) -> Any:
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        return None
    with open(full) as f:
        return json.load(f)


def by_run(path: str, key: str = "worlds") -> Dict[str, dict]:
    table = load(path) or {}
    return {row["run"]: row for row in table.get(key, [])}


def experiments_of_runs() -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "book", "experiments", "E*.json"))):
        name = os.path.basename(path)[:-5]
        for spec in gol_plan.experiment_runs(name):
            out.setdefault(spec.run_id, []).append(name)
    return out


def facts(run: str, meta: dict, experiments: Dict[str, List[str]]) -> dict:
    """What a claim may ask of a world before reading it: its rules and its fate."""
    cfg = SimConfig.from_dict(meta.get("config") or {})
    status = meta.get("status")
    return {
        "run": run, "family": run.split("-")[0], "experiments": experiments.get(run, []),
        "game": bool(cfg.game), "contest": cfg.contest if cfg.game else "no game",
        "network": cfg.network, "revolts": bool(cfg.allow_revolutions), "pool": cfg.pool,
        "closed": cfg.source == "off" and cfg.sink == "off", "tokens": cfg.total_tokens,
        "played": int(meta.get("iteration") or 0),
        "died": status == "extinct", "lived": status not in ("extinct", "too_slow", "running"),
        "created": float(meta.get("created_at") or 0),
    }


def worlds() -> List[dict]:
    """Every recorded world with its facts and the readings the tables hold for it."""
    experiments = experiments_of_runs()
    lines = by_run("research/atlas/linecard.json")
    coins = by_run("research/atlas/e83.json")
    kingdoms = by_run("research/simple/kingdoms.json", key="runs")
    phase = by_run("research/critical/phase.json")
    activity = {c["run"]: c for c in (load("research/atlas/bedau.json") or {}).get("worlds", []) if "shuffled" in c}
    out = []
    base = gol_store.BASE_DIR
    for run in sorted(os.listdir(base)):
        if run.startswith((".", "trial-")) or not os.path.exists(os.path.join(base, run, "meta.json")):
            continue
        meta = gol_store.load_meta(run)
        w = facts(run, meta, experiments)
        line = lines.get(run) or {}
        w["lines"] = line.get("share_of_chance")
        coin = coins.get(run) or {}
        w["later_coins"] = (coin.get("last against middle") or {}).get("score")
        w["middle_coins"] = (coin.get("middle against early") or {}).get("score")
        k = kingdoms.get(run)
        w["kingdom"] = None if k is None else k["first"] is not None
        p = phase.get(run)
        w["turnover"] = None if p is None else p["settled"]["turnover"]
        w["frozen"] = None if p is None else p["end"]["turnover"] == 0
        a = (activity.get(run) or {}).get("shuffled") or {}
        w["activity"] = a.get("excess")
        w["activity_trend"] = a.get("trend")
        out.append(w)
    return out


def is_lottery(w):
    return w["game"] and w["contest"] == "lottery"


def is_largest(w):
    return w["game"] and w["contest"] == "largest"


CLAIMS: List[Dict[str, Any]] = [
    {"id": "lottery-lines-at-chance",
     "words": "Under the lottery, lasting lines change no faster than chance.",
     "source": "Goal 1, rung 'Under the lottery, staking is a fair bet' (can-open-ended-evolution-happen-here.md)",
     "condition": "selection sees differences",
     "where": is_lottery, "value": lambda w: w["lines"], "kind": "not above", "centre": 1.0, "matters": 0.1,
     "split": "family"},
    {"id": "largest-lines-at-chance",
     "words": "Under the largest stake too, lasting lines change no faster than chance.",
     "source": "the guess (can-open-ended-evolution-happen-here.md, 'The guess')",
     "condition": "selection sees differences",
     "where": is_largest, "value": lambda w: w["lines"], "kind": "not above", "centre": 1.0, "matters": 0.1,
     "split": "family"},
    {"id": "later-brains-stop-gaining",
     "words": "Late in a run, later brains beat earlier ones no more often than chance.",
     "source": "the guess; Experiment 83",
     "condition": "something left to gain",
     "where": lambda w: True, "value": lambda w: w["later_coins"], "kind": "not above", "centre": 0.5,
     "matters": 0.05, "split": "family"},
    {"id": "early-brains-gain",
     "words": "Early in a run, later brains beat earlier ones.",
     "source": "an earlier finding (did-evolution-happen.md; Experiment 83)",
     "condition": "heredity",
     "where": lambda w: True, "value": lambda w: w["middle_coins"], "kind": "above", "centre": 0.5,
     "matters": 0.05, "split": "family"},
    {"id": "kingdoms-end-in-death",
     "words": "Under the largest stake, a world that reaches a kingdom dies more often than one that does not.",
     "source": "an earlier finding (research/simple/kingdoms.py, 12 December 2026)",
     "condition": "no end state",
     "where": lambda w: is_largest(w) and w["closed"] and w["kingdom"] is not None,
     "value": lambda w: 1.0 if w["died"] else 0.0, "kind": "higher in", "group": lambda w: w["kingdom"],
     "centre": 0.0, "matters": 0.1},
    {"id": "frozen-only-under-the-largest-stake",
     "words": "A living world whose births and deaths have stopped by its end (its evolution over, while tokens still move) "
              "plays the largest stake, not the lottery.",
     "source": "found 12 December 2026 in the phase picture (research/critical/phase.py): 61 of 630 living worlds,"
               " all under the largest stake",
     "condition": "no end state", "since": "2026-12-12T12:00:00",
     "where": lambda w: w["game"] and w["closed"] and not w["died"] and w["frozen"] is not None,
     "value": lambda w: 1.0 if w["frozen"] else 0.0, "kind": "higher in", "group": is_largest,
     "centre": 0.0, "matters": 0.05},
    {"id": "lines-outlast-the-shuffled-shadow",
     "words": "Lines of descent hold more of the activity than in a shadow that keeps who bred how much at each "
              "moment but not along lines (Bedau's activity).",
     "source": "found 15 December 2026 in 728 worlds (research/atlas/bedau.py): 666 of them above the shadow,"
               " the 24 with no game among them",
     "condition": "heredity", "since": "2026-12-15T12:00:00",
     "where": lambda w: True, "value": lambda w: w["activity"], "kind": "above", "centre": 0.0, "matters": 0.05,
     "split": "family"},
    {"id": "activity-does-not-rise",
     "words": "How far lines outlast that shadow does not rise over a run (no world in Bedau's class 3).",
     "source": "found 15 December 2026 in 404 worlds with three eras or more (research/atlas/bedau.py):"
               " the rank correlation with time is 0.5 or more in 20, where chance gives about 30",
     "condition": "no end state", "since": "2026-12-15T12:00:00",
     "where": lambda w: True, "value": lambda w: w["activity_trend"], "kind": "not above", "centre": 0.0,
     "matters": 0.1, "split": "family"},
    {"id": "b1-lines-fall-with-turnover",
     "words": "In B1 worlds, lasting lines change more against chance where fewer agents are born and die.",
     "source": "found 12 December 2026 in the phase picture: rank correlation -0.42 over 161 B1 worlds",
     "condition": "selection sees differences", "since": "2026-12-12T12:00:00",
     "where": lambda w: w["family"] == "B1" and w["closed"], "value": lambda w: w["lines"],
     "against": lambda w: w["turnover"], "kind": "falls with", "centre": 0.0, "matters": 0.1},
]


def rank_band(x: List[float], y: List[float], draws: int = 1000) -> Optional[Dict[str, float]]:
    """Spearman's rank correlation and a 95% band by resampling worlds."""
    rho = stats.spearman(x, y)
    if rho is None:
        return None
    rng = np.random.default_rng(0)
    x, y = np.asarray(x, float), np.asarray(y, float)
    got = []
    for _ in range(draws):
        pick = rng.integers(0, len(x), len(x))
        r = stats.spearman(x[pick], y[pick])
        if r is not None:
            got.append(r)
    return {"rho": rho, "low": float(np.quantile(got, 0.025)), "high": float(np.quantile(got, 0.975))}


def judge(claim: dict, values: List[float], others: Optional[List[float]] = None) -> dict:
    """The band of a claim's reading and its outcome: holds, fails, or not shown."""
    c, m = claim["centre"], claim["matters"]
    if claim["kind"] in ("falls with", "rises with"):
        r = rank_band(values, others or [])
        if r is None or len(values) < 10:
            return {"worlds": len(values), "outcome": "not shown", "why": "too few worlds"}
        sign = -1 if claim["kind"] == "falls with" else 1
        low, high = sorted((sign * r["low"], sign * r["high"]))
        outcome = "holds" if low > 0 else "fails" if high < m else "not shown"
        return {**r, "worlds": len(values), "outcome": outcome}
    if claim["kind"] == "higher in":
        a, b = stats.band(values), stats.band(others or [])
        if a is None or b is None:
            return {"worlds": len(values) + len(others or []), "outcome": "not shown", "why": "too few worlds"}
        diff = a["mean"] - b["mean"]
        se = math.sqrt(a["sd"] ** 2 / a["n"] + b["sd"] ** 2 / b["n"])
        low, high = diff - 2 * se, diff + 2 * se
        outcome = "holds" if low > c else "fails" if high < c + m else "not shown"
        return {"worlds": a["n"] + b["n"], "in": a, "out": b, "difference": diff, "low": low, "high": high,
                "outcome": outcome}
    b = stats.band(values, centre=c)
    if b is None:
        return {"worlds": len(values), "outcome": "not shown", "why": "too few worlds"}
    if claim["kind"] == "not above":
        outcome = "fails" if b["low"] > c else "holds" if b["high"] < c + m else "not shown"
    else:
        outcome = "holds" if b["low"] > c else "fails" if b["high"] < c + m else "not shown"
    b["smallest_effect"] = stats.smallest_effect(b["sd"], b["n"]) if b["sd"] > 0 else 0.0
    return {**b, "worlds": b["n"], "outcome": outcome}


def read(claim: dict, all_worlds: List[dict]) -> List[dict]:
    """One reading of the claim for each value of its split (one only without a split)."""
    chosen = [w for w in all_worlds if claim["where"](w) and claim["value"](w) is not None
              and (claim.get("against") is None or claim["against"](w) is not None)]
    since, seen = claim.get("since"), []
    if since:
        cut = datetime.datetime.fromisoformat(since).timestamp()
        found = [w for w in chosen if w["created"] < cut]
        chosen = [w for w in chosen if w["created"] >= cut]
        if found:
            seen = read({k: v for k, v in claim.items() if k != "since"}, found)
            for p in seen:
                p["part"] = f"{p['part']}, as found (not judged)"
    split: Callable[[dict], str] = (lambda w: w[claim["split"]]) if claim.get("split") else (lambda w: "all")
    out = []
    for part in sorted({split(w) for w in chosen}):
        ws = [w for w in chosen if split(w) == part]
        if claim["kind"] == "higher in":
            verdict = judge(claim, [claim["value"](w) for w in ws if claim["group"](w)],
                            [claim["value"](w) for w in ws if not claim["group"](w)])
        elif claim["kind"] in ("falls with", "rises with"):
            verdict = judge(claim, [claim["value"](w) for w in ws], [claim["against"](w) for w in ws])
        else:
            verdict = judge(claim, [claim["value"](w) for w in ws])
        verdict["part"] = part
        verdict["experiments"] = sorted({e for w in ws for e in w["experiments"]})
        out.append(verdict)
    if since and not out:
        out.append({"part": "new worlds", "worlds": 0, "outcome": "not shown", "why": "no world made since",
                    "experiments": []})
    return out + seen


def main() -> dict:
    every = worlds()
    report = {"worlds": len(every), "claims": []}
    print(f"{len(every)} recorded worlds\n")
    for claim in CLAIMS:
        parts = read(claim, every)
        report["claims"].append({k: v for k, v in claim.items() if not callable(v)} | {"readings": parts})
        print(f"{claim['id']}: {claim['words']}")
        for p in parts:
            if "mean" in p:
                show = f"mean {p['mean']:.3f} ({p['low']:.3f} to {p['high']:.3f})"
            elif "rho" in p:
                show = f"rank correlation {p['rho']:.3f} ({p['low']:.3f} to {p['high']:.3f})"
            elif "difference" in p:
                show = (f"{p['in']['mean']:.3f} of {p['in']['n']} against {p['out']['mean']:.3f} of {p['out']['n']},"
                        f" difference {p['difference']:.3f} ({p['low']:.3f} to {p['high']:.3f})")
            else:
                show = p.get("why", "")
            print(f"    {p['part']:<5} {p['outcome'] if 'as found' not in p['part'] else '':<9} {p['worlds']:>4} worlds from {len(p['experiments'])}"
                  f" experiments: {show}")
        print()
    with open(OUT, "w") as f:
        json.dump(report, f, indent=1)
    return report


if __name__ == "__main__":
    main()

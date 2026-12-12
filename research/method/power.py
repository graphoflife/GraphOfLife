"""
How many worlds a question needs, from how far worlds already played differ.

Two readings carry most theses:
  - coins: later brains against earlier ones in the same world, a share around 0.5
    (readers e51/e83/e78: one score per world of origin);
  - lines: changes on the lasting lines over what chance gives, a ratio around 1
    (research/atlas/linecard.json: one ratio per world).

For each reading and each family of worlds it measures the spread between worlds
(pooled about each condition's own mean, so conditions that differ do not count
as spread), the spread of single contests within one world, how many worlds a
stated effect needs, and, for experiments already read, the smallest effect
their worlds could see.

    python3 research/method/power.py        # prints the tables, writes power.json
"""
import json
import os
import re
import sys
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import stats  # noqa: E402

OUT = os.path.join(HERE, "power.json")
EFFECTS = {"coins": (0.05, 0.1, 0.2), "lines": (0.05, 0.1, 0.2)}

# Per-world coins written by readers, one file each; *_tokens.json repeat them in another unit.
COIN_FILES = {
    "worlds of equals (E50 to E77)": ["research/efficient/E50/e51.json", "research/efficient/E50/e54.json",
                                      "research/efficient/E50/e59.json", "research/efficient/E50/e72.json",
                                      "research/efficient/E50/e74.json"],
    "family pools (E78)": ["research/efficient/pools/e78.json"],
}

# Experiments read on these two readings: worlds of origin in each group, as their plans give them. A
# contest experiment counts worlds of origin, not contests: contests in one world are not independent.
PAST = [
    {"experiment": "E48", "reading": "coins", "family": "B1", "worlds": 3, "arms": 1,
     "what": "later brains against earlier, 20,000 iterations apart"},
    {"experiment": "E48", "reading": "lines", "family": "B1", "worlds": 3, "arms": 1,
     "what": "lasting lines against chance"},
    {"experiment": "E72", "reading": "coins", "family": "worlds of equals (E50 to E77)", "worlds": 4, "arms": 1,
     "what": "later brains against earlier"},
    {"experiment": "E74", "reading": "coins", "family": "worlds of equals (E50 to E77)", "worlds": 3, "arms": 1,
     "what": "home advantage where a world changed"},
    {"experiment": "E75", "reading": "coins", "family": "worlds of equals (E50 to E77)", "worlds": 1, "arms": 1,
     "what": "37,500 against 30,000"},
    {"experiment": "E76", "reading": "coins", "family": "worlds of equals (E50 to E77)", "worlds": 2, "arms": 1,
     "what": "the gain is a way to live in a thin world"},
    {"experiment": "E78", "reading": "coins", "family": "family pools (E78)", "worlds": 3, "arms": 1,
     "what": "20,000 against 10,000 under family pools"},
    {"experiment": "E83", "reading": "coins", "family": "B2", "worlds": 19, "arms": 1,
     "what": "last against middle, B2 worlds"},
    {"experiment": "E83", "reading": "coins", "family": "B1", "worlds": 11, "arms": 1,
     "what": "last against middle, B1 worlds"},
    {"experiment": "E87", "reading": "lines", "family": "B2", "worlds": 4, "arms": 2,
     "what": "locks against no locks, under each contest"},
]


def load(path: str):
    with open(os.path.join(ROOT, path)) as f:
        return json.load(f)


def family_of(run: str) -> str:
    return run.split("-")[0]


def coin_groups() -> Dict[str, Dict[str, list]]:
    """Per family: groups of per-world scores (one group a condition) and the within-world spread of single
    contests (a world's band is two standard errors of its contests' mean)."""
    out: Dict[str, Dict[str, list]] = {}
    e83 = load("research/atlas/e83.json")
    for reading in ("middle against early", "last against middle"):
        by: Dict[str, list] = {}
        for w in e83["worlds"]:
            r = w.get(reading)
            if r:
                by.setdefault(family_of(w["run"]), []).append(r)
        for fam, rs in by.items():
            slot = out.setdefault(fam, {"groups": [], "within": []})
            slot["groups"].append([r["score"] for r in rs])
            slot["within"] += [within(r) for r in rs]
    for fam, files in COIN_FILES.items():
        slot = out.setdefault(fam, {"groups": [], "within": []})
        for path in files:
            groups: Dict[str, list] = {}
            for key, r in load(path).items():
                if isinstance(r, dict) and "score" in r and re.search(r"seed \d+", key):
                    groups.setdefault(re.sub(r"seed \d+", "seed", key).strip(), []).append(r)
            for rs in groups.values():
                slot["groups"].append([r["score"] for r in rs])
                slot["within"] += [within(r) for r in rs]
    for slot in out.values():
        slot["within"] = [x for x in slot["within"] if x is not None]
    return out


def within(r: dict):
    """The spread of single contests in one world, from its band and number of contests."""
    if r.get("coins", 0) < 2 or r.get("high") is None:
        return None
    return (r["high"] - r["low"]) / 4 * r["coins"] ** 0.5


def line_groups() -> Dict[str, List[float]]:
    by: Dict[str, List[float]] = {}
    for w in load("research/atlas/linecard.json")["worlds"]:
        if w.get("share_of_chance") is not None:
            by.setdefault(family_of(w["run"]), []).append(w["share_of_chance"])
    return by


def median(xs):
    xs = sorted(xs)
    return None if not xs else (xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2)


def main() -> dict:
    spread: Dict[str, Dict[str, dict]] = {"coins": {}, "lines": {}}
    for fam, slot in coin_groups().items():
        p = stats.pooled_sd(slot["groups"])
        if p:
            spread["coins"][fam] = {**p, "within_world": median(slot["within"])}
    for fam, values in line_groups().items():
        p = stats.pooled_sd([values])
        if p:
            spread["lines"][fam] = {**p, "within_world": None}

    print("SPREAD BETWEEN WORLDS, and worlds needed for an effect (one group against 0.5 or 1; two groups: each)")
    for reading, fams in spread.items():
        for fam, s in sorted(fams.items()):
            s["needed"] = {str(e): {"one group": stats.worlds_needed(s["sd"], e),
                                    "two groups, each": stats.worlds_needed(s["sd"], e, arms=2)}
                           for e in EFFECTS[reading]}
            need = ", ".join(f"{e}: {v['one group']} ({v['two groups, each']})" for e, v in s["needed"].items())
            inside = "" if s["within_world"] is None else f"; one contest in a world spreads {s['within_world']:.3f}"
            print(f"  {reading:<6} {fam:<32} sd {s['sd']:.3f} over {s['worlds']} worlds{inside}")
            print(f"         worlds needed for an effect of {need}")

    print("\nEXPERIMENTS ALREADY READ: the smallest effect their worlds could see (four times in five)")
    past = []
    for p in PAST:
        s = spread[p["reading"]].get(p["family"])
        seen = None if s is None else stats.smallest_effect(s["sd"], p["worlds"], arms=p["arms"])
        past.append({**p, "sd": None if s is None else s["sd"], "smallest_effect": seen})
        show = "no spread known" if seen is None else f"{seen:.3f}"
        print(f"  {p['experiment']} {p['reading']:<6} {p['family']:<32} {p['worlds']:>2} worlds"
              f"{' in each of two groups' if p['arms'] == 2 else ''}: {show}  ({p['what']})")

    out = {"alpha": stats.ALPHA, "power": stats.POWER, "effects": EFFECTS, "spread": spread, "past": past}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    main()

"""
Is a frozen population for good? (the first question on the map of 12 December 2026)

In 61 of 630 living recorded worlds, births and deaths had stopped by the end while tokens
still moved (research/critical/phase.py). If a world, once frozen, never starts again, the
frozen population is an end state of evolution: nothing is born, so nothing is selected.

For every recorded world this finds its still spells: stretches of iterations with no birth
and no death in either phase. A spell either ended (a birth or a death came after it) or
lasted to the end of what the world played. If spells of every length sometimes end, a frozen
population is not for good; if no spell longer than some length ever ended, that length is
where the recorded worlds stop telling the two apart.

    python3 research/critical/frozen_spells.py     writes research/critical/frozen_spells.json
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "atlas"))

import gol_store  # noqa: E402
from gol_config import SimConfig  # noqa: E402
from phase import iterations  # noqa: E402
from scorecard import fate, runs  # noqa: E402

OUT = os.path.join(HERE, "frozen_spells.json")
CACHE = os.path.join(gol_store.BASE_DIR, ".pilots", "critical", "spells")
VERSION = 1


def spells(rows: List[Dict[str, float]]) -> List[Dict[str, Any]]:
    """Every stretch of iterations with no birth and no death: where it began, how long, whether it ended."""
    out, start = [], None
    for k, r in enumerate(rows):
        still = r["births"] == 0 and r["deaths"] == 0
        if still and start is None:
            start = k
        if not still and start is not None:
            out.append({"from": rows[start]["iteration"], "length": k - start, "ended": True,
                        "moved": sum(x["moved"] for x in rows[start:k])})
            start = None
    if start is not None:
        out.append({"from": rows[start]["iteration"], "length": len(rows) - start, "ended": False,
                    "moved": sum(x["moved"] for x in rows[start:])})
    return out


def card(run_id: str) -> Optional[Dict[str, Any]]:
    meta = gol_store.load_meta(run_id)
    cfg = SimConfig.from_dict(meta.get("config") or {})
    rows = iterations(run_id)
    if not rows:
        return None
    s = spells(rows)
    return {"run": run_id, "fate": fate(meta), "played": len(rows),
            "contest": cfg.contest if cfg.game else "no game", "closed": cfg.source == "off" and cfg.sink == "off",
            "network": cfg.network, "revolts": bool(cfg.allow_revolutions), "wealth_guard": cfg.wealth_guard,
            "longest_ended": max((x["length"] for x in s if x["ended"]), default=0),
            "open_spell": next((x for x in s if not x["ended"]), None),
            "spells": [x for x in s if x["length"] >= 2]}


def cached(run_id: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(CACHE, f"{run_id}.json")
    stamp = os.path.getmtime(os.path.join(gol_store.BASE_DIR, run_id, "meta.json"))
    if os.path.exists(path):
        with open(path) as f:
            got = json.load(f)
        if got.get("version") == VERSION and got.get("stamp") == stamp:
            return got["card"]
    c = card(run_id)
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"version": VERSION, "stamp": stamp, "card": c}, f)
    return c


def main() -> None:
    cards = [c for c in (cached(r) for r in runs()) if c]
    ended_by_length: Dict[int, int] = defaultdict(int)
    for c in cards:
        for x in c["spells"]:
            if x["ended"]:
                ended_by_length[x["length"]] += 1
    longest = max(ended_by_length, default=0)
    frozen = [c for c in cards if c["open_spell"] and c["open_spell"]["length"] >= 10 and c["fate"] != "died"]
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for c in frozen:
        groups[(c["contest"], c["network"], c["revolts"], c["wealth_guard"])].append(c)
    print(f"{len(cards)} worlds read")
    print(f"the longest still spell that ever ended: {longest} iterations "
          f"({ended_by_length.get(longest, 0)} such); spells of 10 or more that ended: "
          f"{sum(v for k, v in ended_by_length.items() if k >= 10)}")
    print(f"living worlds whose last spell, still open, is 10 iterations or more: {len(frozen)}")
    for key, g in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        lengths = sorted(c["open_spell"]["length"] for c in g)
        print(f"   contest {key[0]}, network {key[1]}, revolts {key[2]}, wealth guard {key[3]}: {len(g)} worlds,"
              f" open spells {lengths[0]} to {lengths[-1]} iterations")
    with open(OUT, "w") as f:
        json.dump({"longest_ended": longest, "ended_by_length": dict(sorted(ended_by_length.items())),
                   "frozen": [{k: c[k] for k in ("run", "contest", "network", "revolts", "wealth_guard", "played",
                                                 "open_spell", "longest_ended")} for c in frozen]}, f, indent=1)


if __name__ == "__main__":
    main()

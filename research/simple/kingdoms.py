"""
How often does a world reach a kingdom: one agent holding more than half of all tokens?

Track C of the plan of 10 December 2026 (book/pages/can-open-ended-evolution-happen-here.md): on a fixed
network under the largest stake, a kingdom that stays home is forever. The page left open how often a world of
brains that evolve reaches a kingdom at all. This reads it from every recorded run's statistics, without playing
anything: after each game, the largest agent's tokens over the world's tokens.

For every run with a stats.jsonl:

    contest, revolts, network   the rules the rung depends on
    first                       the first iteration after which one agent held more than half (None: never)
    held                        the share of the games from `first` on in which an agent held more than half
    at_end                      whether one did after the last game played
    fall                        the first time a kingdom was lost: by how much the largest share fell between
                                two recorded games (the statistics of some runs are kept every game, of others
                                every few)
    fate                        died, too slow, playing, or lived

A world whose tokens are not all its own (a source or a sink) is left out: "half of all tokens" moves there.
Rows with phase 1 are the reproduction phase and are skipped: the game is what the rung is about.

    python3 research/simple/kingdoms.py      writes research/simple/kingdoms.json and prints the table
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "atlas"))

import gol_record  # noqa: E402
import gol_store  # noqa: E402
from gol_config import SimConfig  # noqa: E402
from scorecard import fate, runs  # noqa: E402


def reading(run_id: str) -> Optional[Dict[str, Any]]:
    meta = gol_store.load_meta(run_id)
    cfg = SimConfig.from_dict(meta.get("config") or {})
    if cfg.source != "off" or cfg.sink != "off":
        return None
    total = cfg.total_tokens
    shares: List[tuple] = []
    for r in gol_record.read_stats(run_id):
        if r.get("phase") == 1 or r.get("maxTokens") is None:
            continue
        shares.append((int(r["iteration"]), r["maxTokens"] / total))
    if not shares:
        return None
    over = [t for t, s in shares if s > 0.5]
    first = over[0] if over else None
    after = [s for t, s in shares if first is not None and t >= first]
    fall = next((a - b for (_, a), (_, b) in zip(shares, shares[1:]) if a > 0.5 >= b), None)
    return {"run": run_id, "fate": fate(meta), "played": int(meta.get("iteration") or 0),
            "contest": cfg.contest, "revolts": bool(cfg.allow_revolutions), "network": cfg.network,
            "game": bool(cfg.game), "first": first,
            "held": (sum(s > 0.5 for s in after) / len(after)) if after else None,
            "at_end": shares[-1][1] > 0.5, "fall": fall, "largest_end": round(shares[-1][1], 4)}


def main() -> None:
    rows = [r for r in (reading(name) for name in runs()) if r]
    groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["contest"] if r["game"] else "no game", "revolts" if r["revolts"] else "no revolts",
                r["network"])].append(r)
    table = []
    for key in sorted(groups):
        g = groups[key]
        reached = [r for r in g if r["first"] is not None]
        table.append({
            "contest": key[0], "revolts": key[1], "network": key[2], "runs": len(g),
            "reached": len(reached),
            "kept_to_end": sum(r["at_end"] for r in reached),
            "died_after": sum(r["fate"] == "died" for r in reached),
            "died_without": sum(r["fate"] == "died" for r in g if r["first"] is None),
            "median_first": (sorted(r["first"] for r in reached)[len(reached) // 2] if reached else None),
            "median_held": (sorted(r["held"] for r in reached)[len(reached) // 2] if reached else None),
        })
    largest = [r for r in rows if r["game"] and r["contest"] == "largest"]
    reached = [r for r in largest if r["first"] is not None]
    others = [r for r in largest if r["first"] is None]
    summary = {
        "runs": len(rows), "reached": sum(r["first"] is not None for r in rows),
        "largest_runs": len(largest), "largest_reached": len(reached),
        "largest_kept_to_end": sum(r["at_end"] for r in reached),
        "largest_died_after": sum(r["fate"] == "died" for r in reached),
        "largest_median_held": (sorted(r["held"] for r in reached)[len(reached) // 2] if reached else None),
        "largest_fell": sum(r["fall"] is not None for r in reached),
        "largest_fell_by_a_quarter": sum((r["fall"] or 0) > 0.25 for r in reached),
        "no_revolts_reached": sum(not r["revolts"] for r in reached),
        "no_revolts_fell_by_a_quarter": sum(not r["revolts"] and (r["fall"] or 0) > 0.25 for r in reached),
        "died_share_with": (sum(r["fate"] == "died" for r in reached) / len(reached)) if reached else None,
        "died_share_without": (sum(r["fate"] == "died" for r in others) / len(others)) if others else None,
    }
    with open(os.path.join(HERE, "kingdoms.json"), "w") as f:
        json.dump({"summary": summary, "table": table, "runs": rows}, f, indent=0)
    print(f"{len(rows)} runs read")
    print(json.dumps(summary, indent=1))
    print(f"{'contest':10} {'revolts':10} {'network':7} {'runs':>5} {'reached':>7} {'to end':>6} "
          f"{'died after':>10} {'died w/o':>8} {'first':>6} {'held':>5}")
    for t in table:
        print(f"{t['contest']:10} {t['revolts']:10} {t['network']:7} {t['runs']:5} {t['reached']:7} "
              f"{t['kept_to_end']:6} {t['died_after']:10} {t['died_without']:8} "
              f"{t['median_first'] if t['median_first'] is not None else '-':>6} "
              f"{round(t['median_held'], 2) if t['median_held'] is not None else '-':>5}")


if __name__ == "__main__":
    main()

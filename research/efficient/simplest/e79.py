"""Experiment 79: the simplest world, with a raffle or with the highest bidder; and a raffle where the rich inherit.

The thesis counts collapsed worlds: a world has collapsed if it dies out before iteration 3,000 (20 agents or fewer).
It holds if at least five of the six worlds of the highest bidder collapse and at most one of the six raffle worlds.
Beside it, for every world: its agents, its links to an agent, the share of all tokens its richest agent holds, the
Gini coefficient of its tokens and the share of its agents with one link, over its last 500 iterations or the 500
before it died. Reads the runs' statistics (the rows after a game); plays nothing.

    python3 research/efficient/simplest/e79.py        prints the table and writes e79.json beside this file
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
import gol_plan                              # noqa: E402
import gol_record                            # noqa: E402
import gol_store as store                    # noqa: E402

DEAD, LENGTH, WINDOW = 20, 3000, 500


def mean(values):
    return sum(values) / len(values) if values else None


def read(spec):
    """One world: whether and when it collapsed, and its last window."""
    meta = store.load_meta(spec.run_id)
    rows = [r for r in gol_record.read_stats(spec.run_id) if r["phase"] == 2]
    low = next((r["iteration"] for r in rows if r["nodes"] <= DEAD), None)
    ended = rows[-1]["iteration"]
    collapsed = meta.get("status") == "extinct" or (low is not None and low < LENGTH)
    last = [r for r in rows if r["iteration"] > (low if low is not None else ended) - WINDOW
            and (low is None or r["iteration"] < low)]
    share = [r["maxTokens"] / r["tokens"] for r in rows if r["tokens"]]
    return {"condition": spec.condition, "seed": spec.config["seed"], "run": spec.run_id, "status": meta.get("status"),
            "ended": ended, "collapsed": bool(collapsed), "low_at": low,
            "agents": mean([r["nodes"] for r in last]), "links": mean([r["meanDegree"] for r in last]),
            "richest": mean([r["maxTokens"] / r["tokens"] for r in last]), "gini": mean([r["gini"] for r in last]),
            "one_link": mean([r["leaves"] / r["nodes"] for r in last]),
            "richest_most": max(share), "richest_most_at": rows[share.index(max(share))]["iteration"],
            "agents_least": min(r["nodes"] for r in rows), "agents_most": max(r["nodes"] for r in rows)}


if __name__ == "__main__":
    worlds = [read(spec) for spec in gol_plan.experiment_runs("E79")]
    for w in worlds:
        print(f"{w['condition'][:50]:50s} s{w['seed']} "
              + (f"died at {w['ended']:5d}" if w["collapsed"] else "lived        ")
              + f" | last {WINDOW}: {w['agents']:6.0f} agents, {w['links']:5.1f} links, richest {w['richest']:6.1%}, "
                f"Gini {w['gini']:.2f}, one link {w['one_link']:4.0%} | richest ever {w['richest_most']:5.1%} "
                f"at {w['richest_most_at']}, agents {w['agents_least']} to {w['agents_most']}")

    def collapsed(words, without=""):
        mine = [w for w in worlds if words in w["condition"] and (not without or without not in w["condition"])]
        return sum(w["collapsed"] for w in mine), len(mine)

    bidder, raffle, inherit = collapsed("highest bidder"), collapsed("a raffle", "inherit"), collapsed("inherit")
    holds = bidder[0] >= 5 and raffle[0] <= 1
    out = {"worlds": worlds, "thesis": {"bidder": bidder, "raffle": raffle, "inherit": inherit, "holds": holds},
           "by_brain": {brain: {"bidder": collapsed(f"{brain}, the highest bidder"),
                                "raffle": collapsed(f"{brain}, a raffle", "inherit"),
                                "inherit": collapsed(f"{brain}, a raffle, and the rich inherit")}
                        for brain in ("B1's brain", "a small brain that sees")}}
    print(f"\ncollapsed: the highest bidder {bidder[0]} of {bidder[1]}, a raffle {raffle[0]} of {raffle[1]}, "
          f"a raffle where the rich inherit {inherit[0]} of {inherit[1]}; the thesis {'holds' if holds else 'fails'}")
    for brain, counts in out["by_brain"].items():
        print(f"  {brain}: " + ", ".join(f"{k} {v[0]} of {v[1]}" for k, v in counts.items()))
    with open(os.path.join(HERE, "e79.json"), "w") as f:
        json.dump(out, f, indent=1)

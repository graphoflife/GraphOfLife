"""Experiment 80: agent islands under 48 combinations of their six switches. Does one island take the world?

The thesis counts taken worlds. A world is taken if the island with the most nodes holds more than half of all nodes,
averaged over the world's last 200 iterations (the last 200 before it died out, if it did: 20 agents or fewer). It
holds if at least three quarters of the worlds where nodes do not leave their island are taken, and at most one
quarter of the worlds where they leave (`mutation` = node).

Beside it, with no line drawn: for every value of every switch, the share of its worlds that are taken, the size of
the largest island and the number of islands; the iteration at which the largest island first held half the nodes
(and in how many iterations it did, because early, among few nodes, an island holds half for a moment); how many
worlds died out; whether a world still moves at its end (births, and nodes that left an island, in an
iteration); and each world's agents, links to an agent and the share of all tokens its richest agent holds, against
the two worlds without islands. Reads the runs' statistics; plays nothing.

    python3 research/islands/e80.py        prints the tables; writes e80.json beside this file once every world is played

While the experiment plays it prints what exists and says whether the thesis can still hold; it judges and writes
nothing before the last world is finished.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import gol_plan                              # noqa: E402
import gol_record                            # noqa: E402
import gol_store as store                    # noqa: E402
from gol_config import ISLAND_SWITCHES       # noqa: E402

DEAD, WINDOW, HALF = 20, 200, 0.5


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def switches(config):
    """The six switches of a world of islands, each with the value it plays; None for a world without islands."""
    table = config.get("islands")
    if not table:
        return None
    table = table if isinstance(table, dict) else {}
    return {name: table.get(name, values[0]) for name, values in ISLAND_SWITCHES.items()}


def read(spec):
    """One world: how far it is played, whether it was taken, and its last window. None if nothing of it exists."""
    try:
        meta = store.load_meta(spec.run_id)
        rows = gol_record.read_stats(spec.run_id)
    except (OSError, ValueError):
        return None
    games = [r for r in rows if r["phase"] == 2]
    if not games:
        return None
    low = next((r["iteration"] for r in games if r["nodes"] <= DEAD), None)
    ended = games[-1]["iteration"]
    died = meta.get("status") == "extinct" or low is not None
    done = died or meta.get("status") == "too_slow" or ended >= spec.targets[-1] - 1
    until = low if low is not None else ended + 1            # the window ends before this iteration
    last = [r for r in rows if until - WINDOW <= r["iteration"] < until]
    after_game, at_birth = [r for r in last if r["phase"] == 2], [r for r in last if r["phase"] == 1]
    largest = mean([r["largestIslandShare"] for r in after_game])
    return {
        "condition": spec.condition, "seed": spec.config["seed"], "run": spec.run_id,
        "switches": switches(spec.config), "status": meta.get("status"), "ended": ended, "done": done,
        "died": died, "low_at": low, "too_slow": meta.get("status") == "too_slow",
        "largest": largest, "taken": None if largest is None else largest > HALF,
        "largest_tokens": mean([r["largestIslandTokenShare"] for r in after_game]),
        "islands": mean([r["islands"] for r in after_game]),
        "half_at": next((r["iteration"] for r in games if (r["largestIslandShare"] or 0) > HALF), None),
        "half_for": sum((r["largestIslandShare"] or 0) > HALF for r in games),
        "agents": mean([r["nodes"] for r in after_game]), "links": mean([r["meanDegree"] for r in after_game]),
        "richest": mean([r["maxTokens"] / r["tokens"] for r in after_game if r["tokens"]]),
        "births": mean([r["births"] for r in at_birth]),
        "born": mean([r["islandsBorn"] for r in at_birth]),
        "left": mean([r["islandsLeft"] for r in after_game]),
        "splits": mean([(r["islandSplits"] or 0) for r in last]),
    }


def judge(worlds, planned):
    """The thesis by its own line: taken worlds where nodes stay and where they leave, and whether it can still hold."""
    def leaves(table):
        return table["mutation"] == "node"

    stay_all = sum(not leaves(t) for t in planned)
    leave_all = len(planned) - stay_all
    most, few = math.ceil(0.75 * stay_all), math.floor(0.25 * leave_all)
    done = [w for w in worlds if w["done"]]
    stay = [w for w in done if not leaves(w["switches"])]
    leave = [w for w in done if leaves(w["switches"])]
    stay_taken, leave_taken = sum(w["taken"] for w in stay), sum(w["taken"] for w in leave)
    complete = len(done) == len(planned)
    can_hold = stay_taken + (stay_all - len(stay)) >= most and leave_taken <= few
    return {"stay": [stay_taken, len(stay), stay_all], "leave": [leave_taken, len(leave), leave_all],
            "needs": {"stay_at_least": most, "leave_at_most": few}, "complete": complete,
            "can_still_hold": can_hold, "holds": (stay_taken >= most and leave_taken <= few) if complete else None}


def by_switch(worlds):
    """For every value of every switch: its finished worlds, how many are taken, and their averages."""
    done = [w for w in worlds if w["done"]]
    out = {}
    for name, values in ISLAND_SWITCHES.items():
        for value in values:
            mine = [w for w in done if w["switches"][name] == value]
            out[f"{name}={value}"] = {
                "worlds": len(mine), "taken": sum(w["taken"] for w in mine), "died": sum(w["died"] for w in mine),
                "largest": mean([w["largest"] for w in mine]), "islands": mean([w["islands"] for w in mine]),
                "agents": mean([w["agents"] for w in mine]), "links": mean([w["links"] for w in mine]),
                "richest": mean([w["richest"] for w in mine]), "births": mean([w["births"] for w in mine])}
    return out


def said(value, form):
    return "    -" if value is None else format(value, form)


if __name__ == "__main__":
    specs = gol_plan.experiment_runs("E80")
    planned = [t for t in (switches(spec.config) for spec in specs) if t]
    everything = [w for w in (read(spec) for spec in specs) if w]
    worlds = [w for w in everything if w["switches"]]
    plain = [w for w in everything if not w["switches"]]

    for w in everything:
        state = (f"died at {w['low_at'] if w['low_at'] is not None else w['ended']:4d}" if w["died"]
                 else f"slow at {w['ended']:4d}" if w["too_slow"] else "lived       " if w["done"]
                 else f"now at  {w['ended']:4d}")
        island = ("" if not w["switches"] else
                  f" | largest island {said(w['largest'], '6.1%')} of nodes, {said(w['largest_tokens'], '6.1%')} of "
                  f"tokens, {said(w['islands'], '6.0f')} islands, half at {said(w['half_at'], '4d')} "
                  f"for {w['half_for']:4d} "
                  f"{'TAKEN' if w['taken'] else '     '}")
        print(f"s{w['seed']} {state}{island} | {said(w['agents'], '6.0f')} agents, {said(w['links'], '4.1f')} links, "
              f"richest {said(w['richest'], '6.2%')}, births {said(w['births'], '5.1f')}, "
              f"left {said(w['left'], '5.1f')} | {w['condition'][:70]}")

    thesis = judge(worlds, planned)
    done = sum(w["done"] for w in everything)
    print(f"\n{done} of {len(specs)} worlds are finished")
    print(f"taken where nodes do not leave: {thesis['stay'][0]} of {thesis['stay'][1]} finished "
          f"({thesis['stay'][2]} planned; the thesis needs {thesis['needs']['stay_at_least']} or more)")
    print(f"taken where nodes leave:        {thesis['leave'][0]} of {thesis['leave'][1]} finished "
          f"({thesis['leave'][2]} planned; the thesis allows {thesis['needs']['leave_at_most']} or fewer)")
    print("the thesis " + ("holds" if thesis["holds"] else "fails" if thesis["complete"] else
                           "can still hold" if thesis["can_still_hold"] else
                           "can no longer hold, whatever the worlds still to be played do"))

    table = by_switch(worlds)
    print("\nby switch (finished worlds only):")
    for key, row in table.items():
        if row["worlds"]:
            print(f"  {key:18s} {row['worlds']:2d} worlds, {row['taken']:2d} taken, {row['died']:2d} died | largest "
                  f"island {said(row['largest'], '6.1%')}, {said(row['islands'], '6.0f')} islands, "
                  f"{said(row['agents'], '6.0f')} agents, {said(row['links'], '4.1f')} links, "
                  f"richest {said(row['richest'], '6.2%')}, births {said(row['births'], '5.1f')}")

    if thesis["complete"] and all(w["done"] for w in plain) and len(everything) == len(specs):
        with open(os.path.join(HERE, "e80.json"), "w") as f:
            json.dump({"worlds": worlds, "plain": plain, "thesis": thesis, "by_switch": table}, f, indent=1)
        print("\nresearch/islands/e80.json written")
    else:
        print("\nnot every world is played: nothing is judged and nothing is written")

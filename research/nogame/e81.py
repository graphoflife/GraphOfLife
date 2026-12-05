"""Experiment 81: worlds without the game, in all 24 combinations of four settings. Do gifts decide who grows old?

The thesis is about the twelve worlds whose unused links die. They are six pairs that differ in gifts alone. An
agent's age is the number of iterations it has lived; a world's age is the median age of its agents, averaged over
the frames after reproduction of its last 200 iterations (the last 200 it had, if it died out, at 20 agents or
fewer, or was stopped as too slow). It holds if in at least five of the six pairs the world with gifts is the older.

Beside it, with no line drawn, for all 24 worlds and the two worlds of B1 with the game: whether they lived, died
out or were stopped as too slow; the oldest agent; agents, agents to a token and links to an agent; births, culled
agents (cut off from the largest piece) and starved agents to an agent and iteration; links cut by choice and links
that died unused, and gifts, to an agent and iteration; the shares of the agents that are newborn, older than 10
and older than 100 iterations, and that hold exactly one token; the fewest agents of the window; the richest
agent's share of all tokens; and the dimension. And each setting's values against each other, and births, culled and starved agents and ages
in iterations 20 to 99 beside the last window. Reads the runs' statistics and frames; plays nothing.

    python3 research/nogame/e81.py        prints the tables; writes e81.json beside this file once every world is played

While the experiment plays it prints what exists and says whether the thesis can still hold; it judges and writes
nothing before the last world is finished.
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import gol_plan                              # noqa: E402
import gol_record                            # noqa: E402
import gol_store as store                    # noqa: E402
from design import SETTINGS, WORDS           # noqa: E402

DEAD, WINDOW, PAIRS_NEEDED = 20, 200, 5
EARLY = (20, 100)                            # iterations 20 to 99, read beside the last window; no line is drawn on it


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


OLD, VERY_OLD = 10, 100                      # "older than" marks for the tables beside the thesis; no line is drawn at them


def frames(run_id, iterations):
    """What the frames after reproduction say of the agents, at each of the iterations that has a frame: the median
    and the greatest age, the shares that are newborn, older than 10 and older than 100 iterations, and the share
    that holds exactly one token (such an agent cannot have a child without starving)."""
    out = {key: [] for key in ("age", "oldest", "newborn", "old", "very_old", "one_token")}
    for it in iterations:
        try:
            frame = store.read_frame(run_id, 2 * it)             # an iteration's first frame is its reproduction
        except (OSError, ValueError, EOFError):
            continue
        ages, tokens = frame.get("ages"), frame.get("tokens")
        if not ages:
            continue
        out["age"].append(statistics.median(ages))
        out["oldest"].append(max(ages))
        out["newborn"].append(sum(a == 0 for a in ages) / len(ages))
        out["old"].append(sum(a > OLD for a in ages) / len(ages))
        out["very_old"].append(sum(a > VERY_OLD for a in ages) / len(ages))
        if tokens:
            out["one_token"].append(sum(t == 1 for t in tokens) / len(tokens))
    return out


def read(spec):
    """One world: how far it is played, how it ended, its age and its last window. None if nothing of it exists."""
    try:
        meta = store.load_meta(spec.run_id)
        rows = gol_record.read_stats(spec.run_id)
    except (OSError, ValueError):
        return None
    ends = [r for r in rows if r["phase"] == 2]                  # the rows that end an iteration
    if not ends:
        return None
    low = next((r["iteration"] for r in ends if r["nodes"] <= DEAD), None)
    ended = ends[-1]["iteration"]
    died = meta.get("status") == "extinct" or low is not None
    slow = meta.get("status") == "too_slow"
    done = died or slow or ended >= spec.targets[-1] - 1
    until = low if low is not None else ended + 1                # the window ends before this iteration
    first = max(0, until - WINDOW)
    last = [r for r in rows if first <= r["iteration"] < until]
    born = [r for r in last if r["phase"] == 1]                  # the rows after reproduction
    lived = sum(r["nodes_before"] or 0 for r in born)            # agents times iterations, at the start of each
    seen = frames(spec.run_id, range(first, until))

    def each(key):
        return sum(r[key] or 0 for r in last) / lived if lived else None

    # Beside the last window, the world's early time: after the founding burst, before the last window can begin.
    start = [r for r in rows if EARLY[0] <= r["iteration"] < min(EARLY[1], until) and r["phase"] == 1]
    lived_early = sum(r["nodes_before"] or 0 for r in start)
    seen_early = frames(spec.run_id, range(EARLY[0], min(EARLY[1], until)))
    early = {key: sum(r[stat] or 0 for r in start) / lived_early if lived_early else None
             for key, stat in (("births", "births"), ("culled", "orphaned"), ("starved", "starved"))}
    early.update(age=mean(seen_early["age"]), old=mean(seen_early["old"]), one_token=mean(seen_early["one_token"]))

    game = bool(spec.config["game"])
    return {
        "condition": spec.condition, "seed": spec.config["seed"], "run": spec.run_id, "game": game,
        "settings": {key: spec.config[key] for key in SETTINGS} if not game else None,
        "status": meta.get("status"), "ended": ended, "done": done, "died": died, "low_at": low, "too_slow": slow,
        "age": mean(seen["age"]), "oldest": mean(seen["oldest"]), "frames": len(seen["age"]),
        "newborn": mean(seen["newborn"]), "old": mean(seen["old"]), "very_old": mean(seen["very_old"]),
        "one_token": mean(seen["one_token"]),
        "agents": mean([r["nodes"] for r in born]), "fewest": min([r["nodes"] for r in born], default=None),
        "agents_to_token": mean([r["nodes"] / r["tokens"] for r in born if r["tokens"]]),
        "links": mean([r["meanDegree"] for r in born]),
        "births": each("births"), "culled": each("orphaned"), "starved": each("starved"),
        "cut": each("linksCut"), "unused": each("prunedEdges"), "gifts": each("gifts"),
        "richest": mean([r["maxTokens"] / r["tokens"] for r in born if r["tokens"]]),
        "dimension": mean([r["dimension"] for r in last]), "early": early,
    }


def pairs(worlds):
    """The six pairs of worlds whose unused links die and that differ in gifts alone, and which of each is older."""
    out = []
    mine = [w for w in worlds if w["settings"]["prune_after"] == "reproduction"]
    for cut in SETTINGS["link_cut"]:
        for estate in SETTINGS["redistribution"]:
            both = {w["settings"]["allow_gifting"]: w for w in mine
                    if w["settings"]["link_cut"] == cut and w["settings"]["redistribution"] == estate}
            with_gifts, without = both.get(True), both.get(False)
            played = bool(with_gifts and without and with_gifts["done"] and without["done"])
            read_both = played and with_gifts["age"] is not None and without["age"] is not None
            out.append({"link_cut": cut, "redistribution": estate, "played": played,
                        "with_gifts": with_gifts and with_gifts["age"], "without": without and without["age"],
                        "older_with_gifts": (with_gifts["age"] > without["age"]) if read_both else None})
    return out


def judge(worlds):
    """The thesis by its own line, and whether it can still hold while worlds are still to be played."""
    six = pairs(worlds)
    older = sum(p["older_with_gifts"] is True for p in six)
    played = sum(p["played"] for p in six)
    complete = played == len(six)
    return {"pairs": six, "older_with_gifts": older, "played": played, "needs": PAIRS_NEEDED, "complete": complete,
            "can_still_hold": older + (len(six) - played) >= PAIRS_NEEDED,
            "holds": (older >= PAIRS_NEEDED) if complete else None}


def by_setting(worlds):
    """For every value of every setting: its finished worlds, how they ended, and their averages."""
    done = [w for w in worlds if w["done"]]
    keys = ("age", "oldest", "newborn", "old", "very_old", "one_token", "agents", "fewest", "agents_to_token", "links",
            "births", "culled", "starved", "cut", "unused", "gifts", "richest", "dimension")
    out = {}
    for name, values in SETTINGS.items():
        for value in values:
            mine = [w for w in done if w["settings"][name] == value]
            out[WORDS[(name, value)]] = {"worlds": len(mine), "died": sum(w["died"] for w in mine),
                                         "too_slow": sum(w["too_slow"] for w in mine),
                                         **{key: mean([w[key] for w in mine]) for key in keys}}
    return out


def said(value, form):
    width = int("".join(c for c in form.split(".")[0] if c.isdigit()) or 5)
    return "-".rjust(width) if value is None else format(value, form)


def numbers(w):
    return (f"age {said(w['age'], '6.1f')}, oldest {said(w['oldest'], '5.0f')}, newborn {said(w['newborn'], '4.0%')}, "
            f"over {OLD} {said(w['old'], '4.0%')}, over {VERY_OLD} {said(w['very_old'], '4.0%')} | "
            f"{said(w['agents'], '6.0f')} agents (fewest {said(w['fewest'], '5.0f')}), "
            f"{said(w['agents_to_token'], '5.3f')} to a token, one token {said(w['one_token'], '4.0%')}, "
            f"{said(w['links'], '5.1f')} links | born {said(w['births'], '5.3f')}, culled {said(w['culled'], '5.3f')}, "
            f"starved {said(w['starved'], '5.3f')} | cut {said(w['cut'], '5.3f')}, unused {said(w['unused'], '5.3f')}, "
            f"gifts {said(w['gifts'], '5.3f')} | richest {said(w['richest'], '6.2%')}, "
            f"dimension {said(w['dimension'], '4.2f')}")


if __name__ == "__main__":
    specs = gol_plan.experiment_runs("E81")
    everything = [w for w in (read(spec) for spec in specs) if w]
    worlds = [w for w in everything if not w["game"]]
    plain = [w for w in everything if w["game"]]

    for w in everything:
        state = (f"died at {w['low_at'] if w['low_at'] is not None else w['ended']:3d}" if w["died"]
                 else f"slow at {w['ended']:3d}" if w["too_slow"] else "lived      " if w["done"]
                 else f"now at  {w['ended']:3d}")
        print(f"s{w['seed']} {state} | {numbers(w)} | {w['condition']}")

    print(f"\nfrom iterations {EARLY[0]} to {EARLY[1] - 1} to the last window, where unused links die:")
    for w in worlds:
        if w["settings"]["prune_after"] == "reproduction":
            e = w["early"]
            print(f"s{w['seed']} culled {said(e['culled'], '5.3f')} -> {said(w['culled'], '5.3f')}, starved "
                  f"{said(e['starved'], '5.3f')} -> {said(w['starved'], '5.3f')}, born {said(e['births'], '5.3f')} -> "
                  f"{said(w['births'], '5.3f')}, age {said(e['age'], '5.1f')} -> {said(w['age'], '5.1f')}, over {OLD} "
                  f"{said(e['old'], '4.0%')} -> {said(w['old'], '4.0%')}")

    print(f"\nfrom iterations {EARLY[0]} to {EARLY[1] - 1} to the last window, where no link dies unused:")
    for w in worlds:
        if w["settings"]["prune_after"] == "never":
            e = w["early"]
            print(f"s{w['seed']} born {said(e['births'], '5.3f')} -> {said(w['births'], '5.3f')}, one token "
                  f"{said(e['one_token'], '4.0%')} -> {said(w['one_token'], '4.0%')}, culled {said(e['culled'], '5.3f')} "
                  f"-> {said(w['culled'], '5.3f')}")

    thesis = judge(worlds)
    print(f"\n{sum(w['done'] for w in everything)} of {len(specs)} worlds are finished")
    print("the six pairs whose unused links die (median age with gifts against without):")
    for p in thesis["pairs"]:
        verdict = ("not played yet" if not p["played"] else "not readable" if p["older_with_gifts"] is None
                   else "older with gifts" if p["older_with_gifts"] else "not older with gifts")
        print(f"  {WORDS[('link_cut', p['link_cut'])]:16s} {WORDS[('redistribution', p['redistribution'])]:30s} "
              f"{said(p['with_gifts'], '6.1f')} against {said(p['without'], '6.1f')}   {verdict}")
    print(f"older with gifts in {thesis['older_with_gifts']} of {thesis['played']} pairs played "
          f"(the thesis needs {PAIRS_NEEDED} of 6)")
    print("the thesis " + ("holds" if thesis["holds"] else "fails" if thesis["complete"] else
                           "can still hold" if thesis["can_still_hold"] else
                           "can no longer hold, whatever the worlds still to be played do"))

    # The two halves apart: a world where no link dies unused and one where they die are too unlike to average.
    table = {}
    for value in SETTINGS["prune_after"]:
        half = WORDS[("prune_after", value)]
        table[half] = by_setting([w for w in worlds if w["settings"]["prune_after"] == value])
        print(f"\nby setting, among the worlds where {half} (finished worlds only):")
        for key, row in table[half].items():
            if row["worlds"]:
                print(f"  {key:30s} {row['worlds']:2d} worlds, {row['died']:2d} died, {row['too_slow']:2d} too slow | "
                      f"{numbers(row)}")

    if thesis["complete"] and len(everything) == len(specs) and all(w["done"] for w in everything):
        with open(os.path.join(HERE, "e81.json"), "w") as f:
            json.dump({"worlds": worlds, "with_the_game": plain, "thesis": thesis, "by_setting": table}, f, indent=1)
        print("\nresearch/nogame/e81.json written")
    else:
        print("\nnot every world is played: nothing is judged and nothing is written")

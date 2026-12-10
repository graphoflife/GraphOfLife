"""Experiment 81: is any world without the game healthy? Each living world scored among round 3's living worlds.

Every world of Experiment 81 that played its 500 iterations, and its two worlds of B1 with the game, is scored
alone among the living worlds of round 3 of the screen by the notebook's six health criteria:
research/screen/among.py says how. The worlds that were stopped as too slow, and the one that died out, have no
score. A world of Experiment 81 plays 500 iterations where round 3's play 3,000, and keeps two worlds (at 250 and
500) where they keep six, so its width and its same-position share stand on two readings.

The sixth criterion needed care here. Until 10 December 2026 it read the share of all tokens culled in a game,
and a world without the game has no game: all its culls happen in the reproduction phase, so every such world got
its best score, and the page scored each world a second time with the culls of a whole iteration. Since then the
criterion itself counts both phases (research/screen/health.py), for round 3's worlds too, so one score is enough.

    python3 research/nogame/health81.py [--read 2]
        prints the table and writes health81.json beside this file; with --read, first makes every reading a
        world still lacks, on that many processes (about 100 seconds for each kept world, more for a dense one)
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "screen"))
sys.path.insert(0, HERE)
import among                                 # noqa: E402
import health as H                           # noqa: E402
from design import SETTINGS, WORDS           # noqa: E402

GAME = "with the game"


def kind(spec):
    """What half of the experiment a world belongs to, and its four settings."""
    if spec.config["game"]:
        return {"kind": GAME, "settings": None}
    return {"kind": WORDS[("prune_after", spec.config["prune_after"])],
            "settings": {key: spec.config[key] for key in SETTINGS}}


def kinds(out):
    """The middle world of each kind: its place, health and criteria, and how many place ahead of both B1
    worlds."""
    rows = {}
    for name in [WORDS[("prune_after", value)] for value in SETTINGS["prune_after"]] + [GAME]:
        mine = [w for w in out if w["kind"] == name]
        if not mine:
            continue
        plain = [w["place"] for w in out if w["kind"] == GAME]
        rows[name] = {"worlds": len(mine),
                      "best_place": min(w["place"] for w in mine),
                      "place": statistics.median(w["place"] for w in mine),
                      "product": statistics.median(w["health"]["product"] for w in mine),
                      **{c: statistics.median(w["criteria"][c] for w in mine) for c in H.CRITERIA},
                      "ahead_of_both_with_the_game": (sum(w["place"] < min(plain) for w in mine)
                                                      if plain and name != GAME else None)}
    return rows


if __name__ == "__main__":
    a = among.reading_argument(__doc__).parse_args()
    out, lived, reference = among.worlds("E81", a.read, kind)
    among.show(out, lived, reference)
    rows = kinds(out)
    print("\nthe middle world of each kind (medians):")
    for name, r in rows.items():
        ahead = r["ahead_of_both_with_the_game"]
        print(f"  {name:20s} {r['worlds']:2d} worlds, best place {r['best_place']:2d}, place {r['place']:4.1f}, "
              f"product {r['product']:.3f} | " + "  ".join(f"{c[:6]} {r[c]:.2f}" for c in H.CRITERIA)
              + ("" if ahead is None else f" | {ahead} ahead of both worlds with the game"))
    if len(out) == lived:
        with open(os.path.join(HERE, "health81.json"), "w") as f:
            json.dump({"reference": among.REFERENCE, "criteria": H.CRITERIA, "worlds": out, "kinds": rows}, f,
                      indent=1)
        print("\nresearch/nogame/health81.json written")
    else:
        print("\nnot every living world is read: nothing is written")

"""Experiment 80: is any world of islands healthy? Each living world scored among round 3's living worlds.

Every living world of Experiment 80, and its two worlds without islands, is scored alone among the living worlds
of round 3 of the screen by the notebook's six health criteria: research/screen/among.py says how. A world of
Experiment 80 plays 1,000 iterations where round 3's play 3,000, and keeps two worlds (at 500 and 1,000) where they
keep six, so its width and its same-position share stand on two readings.

    python3 research/islands/health80.py [--read 2]
        prints the table and writes health80.json beside this file; with --read, first makes every reading a
        world still lacks, on that many processes (about 100 seconds for each kept world)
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
from e80 import switches                     # noqa: E402


def kinds(out):
    """The middle world of each kind (as e80.py reads the kinds): its place, health and criteria."""
    with open(os.path.join(HERE, "e80.json")) as f:
        taken = {w["seed"] for w in json.load(f)["worlds"] if w["taken"]}

    def kind(w):
        if not w["switches"]:
            return "no islands"
        if w["switches"]["mutation"] == "node":
            return "nodes leave"
        return "taken" if w["seed"] in taken else "not taken, nodes stay"

    rows = {}
    for name in ("taken", "not taken, nodes stay", "nodes leave", "no islands"):
        mine = [w for w in out if kind(w) == name]
        if mine:
            rows[name] = {"worlds": len(mine), "best_place": min(w["place"] for w in mine),
                          "place": statistics.median(w["place"] for w in mine),
                          "product": statistics.median(w["health"]["product"] for w in mine),
                          **{c: statistics.median(w["criteria"][c] for w in mine) for c in H.CRITERIA},
                          "width": statistics.median(w["averages"]["width"] for w in mine),
                          "width_least": min(w["averages"]["width"] for w in mine),
                          "width_most": max(w["averages"]["width"] for w in mine)}
    plain = [w["place"] for w in out if not w["switches"]]
    ahead = sum(w["place"] < min(plain) for w in out if w["switches"]) if plain else None
    return rows, ahead


if __name__ == "__main__":
    a = among.reading_argument(__doc__).parse_args()
    out, lived, reference = among.worlds("E80", a.read, lambda spec: {"switches": switches(spec.config)})
    among.show(out, lived, reference)
    rows, ahead = kinds(out)
    print("\nthe middle world of each kind (medians):")
    for name, r in rows.items():
        print(f"  {name:22s} {r['worlds']:2d} worlds, best place {r['best_place']:2d}, place {r['place']:4.1f}, "
              f"product {r['product']:.3f} | " + "  ".join(f"{c[:6]} {r[c]:.2f}" for c in H.CRITERIA)
              + f" | width {r['width']:.2f} ({r['width_least']:.2f} to {r['width_most']:.2f})")
    islands = sum(bool(w["switches"]) for w in out)
    print(f"{ahead} of the {islands} living island worlds place ahead of both worlds without islands")
    with open(os.path.join(HERE, "health80.json"), "w") as f:
        json.dump({"reference": among.REFERENCE, "criteria": H.CRITERIA,
                   "worlds": out, "kinds": rows, "ahead_of_both_plain": ahead}, f, indent=1)

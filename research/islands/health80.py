"""Experiment 80: is any world of islands healthy? Each living world scored among round 3's living worlds.

The notebook's health is six criteria (decentralised, resilient, a space, diverse, uneven, few tokens culled), each
made of measures averaged over iterations 100 to the end of a run (research/screen/health.py, with the readings of
research/screen/measures.py). A measure becomes a score by asking how many worlds the world does better than. Here
every living world of Experiment 80, and its two worlds without islands, is scored among the living worlds of
round 3 of the screen (research/screen/health.json): one world at a time, so that no island world changes another's
score. Its place is the number of round 3's worlds with a higher health by the product, plus one.

A world of Experiment 80 plays 1,000 iterations where round 3's play 3,000, and keeps two worlds (at 500 and
1,000) where they keep six, so its width and its same-position share stand on two readings. The scores say how a
world compares, not that it would stay so.

    python3 research/islands/health80.py [--read 2]
        prints the table and writes health80.json beside this file; with --read, first makes every reading a
        world still lacks, on that many processes (about 100 seconds for each kept world)
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
SCREEN = os.path.join(ROOT, "research", "screen")
sys.path.insert(0, ROOT)
sys.path.insert(0, SCREEN)
sys.path.insert(0, HERE)
import gol_plan                              # noqa: E402
import health as H                           # noqa: E402
import judge as J                            # noqa: E402
import measures as M                         # noqa: E402
from e80 import switches                     # noqa: E402

SETTLE = H.C.SETTLE


def worlds():
    """Every world of Experiment 80 that lived, with what its readings are."""
    out = []
    for spec in gol_plan.experiment_runs("E80"):
        fate, ended = J.fate(spec.run_id, spec.until)
        if fate == "lived":
            out.append({"seed": spec.config["seed"], "run": spec.run_id, "condition": spec.condition,
                        "switches": switches(spec.config), "ended_at": ended,
                        "tokens": int(spec.config["total_tokens"]), "items": M.items(spec.run_id, ended, SETTLE)})
    return out


def scored(mine, reference):
    """One world's scores among the reference worlds, and its place among them by the product."""
    got = H.score(reference + [mine])[-1]
    alone = H.score(reference)
    got["place"] = 1 + sum(r["health"]["product"] > got["health"]["product"] for r in alone)
    return got


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--read", type=int, default=0, metavar="JOBS")
    a = ap.parse_args()
    with open(os.path.join(SCREEN, "health.json")) as f:
        round3 = [w["averages"] for w in json.load(f)["worlds"] if w.get("health")]
    mine = worlds()
    have = M.kept([w["run"] for w in mine])
    if a.read:
        have = J.gather([i for w in mine for i in w["items"]], a.read, M.read, have, M.keep)
    out = []
    for w in mine:
        if any(i not in have for i in w["items"]):
            print(f"s{w['seed']} not read yet")
            continue
        averages = H.averages(H.rows_of(have, w["items"]), w["tokens"], SETTLE, w["ended_at"] + 1,
                              H.games(w["run"], w["tokens"]))
        out.append({**{k: w[k] for k in ("seed", "run", "condition", "switches")}, "averages": averages,
                    **scored(averages, round3)})
    out.sort(key=lambda w: -w["health"]["product"])
    print(f"{len(out)} of {len(mine)} living worlds scored among round 3's {len(round3)} living worlds")
    print("place  seed   product    sum  worst  " + "  ".join(f"{c[:6]:>6s}" for c in H.CRITERIA)
          + "   agents  links  width  dimension  apart")
    for w in out:
        h, v = w["health"], w["averages"]
        print(f"{w['place']:5d}  s{w['seed']}  {h['product']:7.3f} {h['sum']:6.3f} {h['worst']:6.3f}  "
              + "  ".join(f"{w['criteria'][c]:6.2f}" for c in H.CRITERIA)
              + f"   {v.get('median_agents') or 0:6.0f}  {v.get('links') or 0:5.1f}  {v.get('width') or 0:5.2f}  "
                f"{v.get('dimension') or 0:9.2f}  {v.get('apart') or 0:5.2f}   {w['condition'][:60]}")
    with open(os.path.join(HERE, "health80.json"), "w") as f:
        json.dump({"reference": "research/screen/health.json: round 3's living worlds", "criteria": H.CRITERIA,
                   "worlds": out}, f, indent=1)

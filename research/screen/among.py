"""Is a world of some experiment healthy? Each of its living worlds scored among round 3's living worlds.

The notebook's health is six criteria (decentralised, resilient, a space, diverse, uneven, few tokens culled), each
made of measures averaged over iterations 100 to the end of a run (health.py, with the readings of measures.py). A
measure becomes a score by asking how many worlds the world does better than. Here every living world of one
experiment is scored among the living worlds of round 3 of the screen (health.json): one world at a time, so that
no world of the experiment changes another's score. Its place is the number of round 3's worlds with a higher
health by the product, plus one.

Round 3's worlds play 3,000 iterations and keep six worlds. An experiment's worlds are often shorter and keep
fewer, so their width and same-position share stand on fewer readings. The scores say how a world compares, not
that it would stay so.

    python3 research/screen/among.py E81 [--read 2]
        prints the table; with --read, first makes every reading a world still lacks, on that many processes
        (about 100 seconds for each kept world, more for a dense one)

An experiment's own script (research/islands/health80.py, research/nogame/health81.py) groups the worlds its own
way and writes the scores beside itself.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import gol_plan                              # noqa: E402
import health as H                           # noqa: E402
import judge as J                            # noqa: E402
import measures as M                         # noqa: E402

SETTLE = H.C.SETTLE
REFERENCE = "research/screen/health.json: round 3's living worlds"


def round3():
    """The averages of round 3's living worlds: what every other world is scored among."""
    with open(os.path.join(HERE, "health.json")) as f:
        return [w["averages"] for w in json.load(f)["worlds"] if w.get("health")]


def scored(mine, reference):
    """One world's scores among the reference worlds, and its place among them by the product."""
    got = H.score(reference + [mine])[-1]
    alone = H.score(reference)
    got["place"] = 1 + sum(r["health"]["product"] > got["health"]["product"] for r in alone)
    return got


def worlds(experiment, jobs=0, more=None):
    """Every living world of the experiment that is read, scored among round 3's and sorted by health.

    `more(spec)` gives what the experiment wants to keep of a world beside its seed, run and condition. With
    `jobs`, the readings a world still lacks are made first; without, such a world is named and left out.
    Returns the scored worlds, how many worlds lived, and how many worlds round 3 has."""
    reference = round3()
    mine = []
    for spec in gol_plan.experiment_runs(experiment):
        fate, ended = J.fate(spec.run_id, spec.until)
        if fate == "lived":
            mine.append({"seed": spec.config["seed"], "run": spec.run_id, "condition": spec.condition,
                         **(more(spec) if more else {}), "ended_at": ended,
                         "tokens": int(spec.config["total_tokens"]), "items": M.items(spec.run_id, ended, SETTLE)})
    have = M.kept([w["run"] for w in mine])
    if jobs:
        have = J.gather([i for w in mine for i in w["items"]], jobs, M.read, have, M.keep)
    out = []
    for w in mine:
        if any(i not in have for i in w["items"]):
            print(f"s{w['seed']} not read yet")
            continue
        averages = H.averages(H.rows_of(have, w["items"]), w["tokens"], SETTLE, w["ended_at"] + 1,
                              H.games(w["run"], w["tokens"]))
        kept = {k: v for k, v in w.items() if k not in ("ended_at", "items")}
        out.append({**kept, "averages": averages, **scored(averages, reference)})
    out.sort(key=lambda w: -w["health"]["product"])
    return out, len(mine), len(reference)


def show(out, lived, reference):
    print(f"{len(out)} of {lived} living worlds scored among round 3's {reference} living worlds")
    print("place  seed   product    sum  worst  " + "  ".join(f"{c[:6]:>6s}" for c in H.CRITERIA)
          + "   agents  links  width  dimension  apart")
    for w in out:
        h, v = w["health"], w["averages"]
        print(f"{w['place']:5d}  s{w['seed']}  {h['product']:7.3f} {h['sum']:6.3f} {h['worst']:6.3f}  "
              + "  ".join(f"{w['criteria'][c]:6.2f}" for c in H.CRITERIA)
              + f"   {v.get('median_agents') or 0:6.0f}  {v.get('links') or 0:5.1f}  {v.get('width') or 0:5.2f}  "
                f"{v.get('dimension') or 0:9.2f}  {v.get('apart') or 0:5.2f}   {w['condition'][:60]}")


def reading_argument(doc):
    ap = argparse.ArgumentParser(description=doc.split("\n\n")[0])
    ap.add_argument("--read", type=int, default=0, metavar="JOBS")
    return ap


if __name__ == "__main__":
    ap = reading_argument(__doc__)
    ap.add_argument("experiment")
    a = ap.parse_args()
    show(*worlds(a.experiment, a.read))

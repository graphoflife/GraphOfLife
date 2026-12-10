"""Experiment 48: are its three worlds healthy? Each scored among round 3's living worlds, beside its original.

Each of the three worlds of Experiment 48 is scored alone among the 82 living worlds of round 3 of the screen by
the notebook's six health criteria (research/screen/among.py says how), and set beside the world of round 3 whose
rules it plays: that world had 30,000 tokens and 3,000 iterations, this one 10,000 tokens and 100,000 iterations.

Two things differ from a world of round 3. A world here keeps 41 worlds where round 3's keep six. And the frames
up to the stop of 23 November 2026 were deleted, so the readings made from frames (how alike the agents are, the
2-core, the worst cuts; research/screen/measures.py, `series`) start at the first frame a run still has;
`frames_missing` says how many of the frames health would read are not there. The statistics are whole.

    python3 research/long/health48.py [--read 3]
        prints the table and writes health48.json beside this file; with --read, first makes every reading a
        world still lacks, on that many processes
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "screen"))
import among                                 # noqa: E402
import health as H                           # noqa: E402
import measures as M                         # noqa: E402

#: The world of round 3 whose rules each condition plays (book/experiments/E48.json, `chosen`).
ORIGINAL = {"s4003 strongest first": "B1-30000-fffc7d-s4003", "s4002 weakest first": "B1-30000-5379e2-s4002",
            "s4008 weakest first": "B1-30000-1cfaa4-s4008"}


def originals():
    """Round 3's worlds as health.json scores them, with their place by the product among the living."""
    with open(os.path.join(HERE, "..", "screen", "health.json")) as f:
        living = [w for w in json.load(f)["worlds"] if w.get("health")]
    out = {}
    for w in living:
        place = 1 + sum(o["health"]["product"] > w["health"]["product"] for o in living)
        out[w["id"]] = {"place": place, "health": w["health"], "criteria": w["criteria"],
                        "averages": {k: w["averages"].get(k) for k in ("median_agents", "links", "width",
                                                                         "dimension", "apart")}}
    return out


if __name__ == "__main__":
    a = among.reading_argument(__doc__).parse_args()
    out, lived, reference = among.worlds("E48", a.read)
    among.show(out, lived, reference)
    before = originals()
    have = M.kept([w["run"] for w in out])
    print("\nbeside the world of round 3 whose rules it plays (30,000 tokens, 3,000 iterations):")
    for w in out:
        o = w["original"] = {"run": ORIGINAL[w["condition"]], **before[ORIGINAL[w["condition"]]]}
        series = have[(w["run"], "series", 100000)]
        w["frames_read"], w["frames_missing"] = len(series["frames"]), series["frames_missing"]
        print(f"  {w['condition']:22s} place {w['place']:2d} (product {w['health']['product']:.3f}); round 3: place "
              f"{o['place']:2d} ({o['health']['product']:.3f}); frames read {w['frames_read']}, missing "
              f"{w['frames_missing']}")
        print("      " + "  ".join(f"{c} {w['criteria'][c]:.2f} ({o['criteria'][c]:.2f})" for c in H.CRITERIA))
    if len(out) == lived:
        with open(os.path.join(HERE, "health48.json"), "w") as f:
            json.dump({"reference": reference, "worlds": out}, f, indent=1)

"""Experiment 81: is any world without the game healthy? Each living world scored among round 3's living worlds.

Every world of Experiment 81 that played its 500 iterations, and its two worlds of B1 with the game, is scored
alone among the living worlds of round 3 of the screen by the notebook's six health criteria:
research/screen/among.py says how. The worlds that were stopped as too slow, and the one that died out, have no
score. A world of Experiment 81 plays 500 iterations where round 3's play 3,000, and keeps two worlds (at 250 and
500) where they keep six, so its width and its same-position share stand on two readings.

The sixth criterion needs care here. It reads the share of all tokens culled in a game, and a world without the
game has no game: all its culls happen in the reproduction phase, and the criterion sees none of them, so every
such world gets its best score. So each world is scored a second time (`whole`), with the share of all tokens
culled in a whole iteration, both phases together, in the place of the game's. Round 3's worlds keep their
game-only shares, so the second score is a little hard on these worlds where the first is blind to them.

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
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import gol_record                            # noqa: E402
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


def culled_in_an_iteration(run_id, tokens):
    """The share of all tokens culled in an iteration, both phases together, averaged from the settled life on."""
    whole = {}
    for r in gol_record.read_stats(run_id):
        if r["iteration"] >= among.SETTLE:
            whole[r["iteration"]] = whole.get(r["iteration"], 0.0) + float(r.get("redistributed") or 0) / tokens
    return sum(whole.values()) / len(whole) if whole else None


def whole(w, reference):
    """A world scored again with its culls of the whole iteration in the place of its games'."""
    share = culled_in_an_iteration(w["run"], w["tokens"])
    got = among.scored({**w["averages"], "culled_tokens": share}, reference)
    return {"culled_tokens": share, **got}


def kinds(out):
    """The middle world of each kind, by both scores: its place, health and criteria, and how many place ahead of
    both B1 worlds."""
    rows = {}
    for name in [WORDS[("prune_after", value)] for value in SETTINGS["prune_after"]] + [GAME]:
        mine = [w for w in out if w["kind"] == name]
        if not mine:
            continue
        rows[name] = {"worlds": len(mine)}
        for score, of in (("game", lambda w: w), ("whole", lambda w: w["whole"])):
            plain = [of(w)["place"] for w in out if w["kind"] == GAME]
            rows[name][score] = {
                "best_place": min(of(w)["place"] for w in mine),
                "place": statistics.median(of(w)["place"] for w in mine),
                "product": statistics.median(of(w)["health"]["product"] for w in mine),
                **{c: statistics.median(of(w)["criteria"][c] for w in mine) for c in H.CRITERIA},
                "ahead_of_both_with_the_game": (sum(of(w)["place"] < min(plain) for w in mine)
                                                if plain and name != GAME else None)}
    return rows


if __name__ == "__main__":
    a = among.reading_argument(__doc__).parse_args()
    out, lived, reference = among.worlds("E81", a.read, kind)
    among.show(out, lived, reference)
    round3 = among.round3()
    for w in out:
        w["whole"] = whole(w, round3)
    print("\nscored again with the tokens culled in a whole iteration, both phases together:")
    print("place  seed   product   culls   culled in a game  in an iteration   (place before)")
    for w in sorted(out, key=lambda w: -w["whole"]["health"]["product"]):
        again = w["whole"]
        print(f"{again['place']:5d}  s{w['seed']}  {again['health']['product']:7.3f}  {again['criteria']['culls']:6.2f}  "
              f"{w['averages']['culled_tokens']:17.4f}  {again['culled_tokens']:15.4f}   ({w['place']})")
    rows = kinds(out)
    for score, title in (("game", "as the criterion is defined"), ("whole", "with the culls of a whole iteration")):
        print(f"\nthe middle world of each kind (medians), {title}:")
        for name, kind_rows in rows.items():
            r = kind_rows[score]
            ahead = r["ahead_of_both_with_the_game"]
            print(f"  {name:20s} {kind_rows['worlds']:2d} worlds, best place {r['best_place']:2d}, place "
                  f"{r['place']:4.1f}, product {r['product']:.3f} | "
                  + "  ".join(f"{c[:6]} {r[c]:.2f}" for c in H.CRITERIA)
                  + ("" if ahead is None else f" | {ahead} ahead of both worlds with the game"))
    if len(out) == lived:
        with open(os.path.join(HERE, "health81.json"), "w") as f:
            json.dump({"reference": among.REFERENCE, "criteria": H.CRITERIA, "worlds": out, "kinds": rows}, f,
                      indent=1)
        print("\nresearch/nogame/health81.json written")
    else:
        print("\nnot every living world is read: nothing is written")

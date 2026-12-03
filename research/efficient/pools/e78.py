"""Reads Experiment 78: the three worlds of Experiment 46 with stakes pooled by family, the brains of a later era
against those of an earlier one, played in each era's world. The thesis reads 20,000 against 10,000 over the three
worlds. A coin is two contests with one deal, the two sides in swapped places; a score is the mean of its coins, its
band two standard errors either side.   Plays nothing.   python3 research/efficient/pools/e78.py [tokens]"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E50"))
import e51

SEEDS = (4601, 4602, 4603)
PAIRS = ((10000, 20000), (5000, 10000), (500, 5000), (500, 20000))        # the first is the thesis's

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "share"
    played = e51.coins("E78", what=what)
    out = {}

    def show(title, values, key):
        r = e51.score(values); out[key] = r
        print(f"{title:<46} " + ("no whole coin yet" if r is None else
              f"{r['score']:.3f} ({r['low']:.3f} to {r['high']:.3f}); {r['coins']} coins, {r['won']} above a half, {r['lost']} below"))
        return r

    print({"share": "SHARE OF THE AGENTS (what the thesis reads)", "tokens": "SHARE OF THE TOKENS (beside it)"}[what])
    print("the later era's brains; the first pair is the thesis's")
    for early, late in PAIRS:
        pair = f"{late:,} against {early:,}"
        mine = [c for c in played if c["set"].endswith(pair)]
        share = lambda c: next(v for (run, era), v in c["shares"].items() if era == late)
        r = show(pair, [share(c) for c in mine], pair)
        if what == "share" and (early, late) == PAIRS[0] and r is not None and r["coins"] == 24:
            print("    E78: the thesis " + ("fails" if r["low"] > 0.5 else "holds"))
        for home in (early, late):
            show(f"    in the world of {home:,}", [share(c) for c in mine if c["home"] == home], f"{pair}, in the world of {home:,}")
        for seed in SEEDS:
            show(f"    seed {seed}", [share(c) for c in mine if c["set"].startswith(f"seed {seed}:")], f"{pair}, seed {seed}")
    json.dump(out, open(os.path.join(HERE, "e78.json" if what == "share" else "e78_tokens.json"), "w"), indent=1)

"""Reads Experiment 76: the brains of 37,500 against those of 30,000 of the world with 30 numbers and seed 6301,
played in worlds that are neither side's own: four of the same world, two from after it thinned and two from before,
and three of other runs. A coin is two contests with one deal, the two sides in swapped places; a score is the mean
of its coins, its band two standard errors either side.
Plays nothing.   python3 research/efficient/E50/e76.py [tokens]"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e51

LATE = 37500
AFTER = ("this world at 33,000", "this world at 36,000")          # after the world thinned
BEFORE = ("this world at 24,000", "this world at 28,500")
OTHER = ("the world of 30 numbers and seed 6302 at 33,500", "the world of 30 numbers and seed 6302 at 37,500",
         "the world of 50 numbers and seed 6302 at 37,500")

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "share"
    played = e51.coins("E76", what=what)
    out = {}

    def shares(homes):
        return [next(v for (run, era), v in c["shares"].items() if era == LATE)
                for c in played if c["set"].split(" in ", 1)[1] in homes]

    def show(title, homes):
        r = e51.score(shares(homes)); out[title.strip()] = r
        print(f"{title:<62} " + ("no whole coin yet" if r is None else
              f"{r['score']:.3f} ({r['low']:.3f} to {r['high']:.3f}); {r['coins']} coins, {r['won']} above a half, {r['lost']} below"))
        return r

    print({"share": "SHARE OF THE AGENTS (what the thesis reads)", "tokens": "SHARE OF THE TOKENS (beside it)"}[what])
    print("the brains of 37,500 against those of 30,000")
    after = show("  the two worlds after it thinned", AFTER)
    before = show("  the two worlds before", BEFORE)
    if after and before and what == "share":
        print("  the thesis " + ("holds" if after["low"] > 0.5 and after["low"] > before["high"] else "fails")
              + ": the band after " + ("lies above a half" if after["low"] > 0.5 else "does not lie above a half")
              + " and " + ("lies above the band before" if after["low"] > before["high"] else "does not lie above the band before"))
    for home in AFTER + BEFORE + OTHER:
        show(f"      in {home}", (home,))
    print("read afterwards: the worlds by their links, whoever's they are")
    show("  the three thin worlds (2.9, 5.9 and 8.0 links)", AFTER + OTHER[1:2])
    show("  the four dense worlds (9.7 to 26.8 links)", BEFORE + OTHER[:1] + OTHER[2:])
    show("  the two dense worlds of other runs", OTHER[:1] + OTHER[2:])
    json.dump(out, open(os.path.join(HERE, "e76.json" if what == "share" else "e76_tokens.json"), "w"), indent=1)

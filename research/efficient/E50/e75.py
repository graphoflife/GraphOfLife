"""Reads Experiment 75: the world with 30 numbers and seed 6301, the brains of a later era against those of an earlier
one, played in each era's world. The thesis reads 37,500 against 30,000. A coin is two contests with one deal, the two
sides in swapped places; a score is the mean of its coins, its band two standard errors either side.
Plays nothing.   python3 research/efficient/E50/e75.py [tokens | worlds]
"worlds" prints what each era's world was like, from the two runs' stats."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e51
import gol_record

WORLD = "30 numbers, seed 6301"
PAIRS = ((30000, 37500), (26000, 37500), (22500, 37500), (31500, 34500), (34500, 37500))

OLD, NEW = "B1-40000-142067-s7101-oncc8e47", "B1-40000-142067-s7301-on2e1434"   # the runs of Experiments 71 and 73


def worlds():
    """Each era's world as its contests start in it: agents, links to an agent, the share of agents with one link,
    the largest holding and the Gini figure of the tokens. Read from the row that ends the iteration before."""
    rows = {r["iteration"]: r for run in (OLD, NEW) for r in gol_record.read_stats(run) if r.get("meanDegree") is not None}
    out = {}
    for era in sorted({e for pair in PAIRS for e in pair}):
        r = rows[era - 1] if era - 1 in rows else rows[era]
        out[f"{era:,}"] = {"agents": r["nodes"], "links": r["meanDegree"], "one_link": r["leaves"] / r["nodes"],
                           "largest": r["maxTokens"], "gini": r["gini"]}
        print(f"  {era:,}: {r['nodes']:,} agents, {r['meanDegree']:.1f} links to an agent, {r['leaves'] / r['nodes']:.1%} "
              f"with one link, largest holding {r['maxTokens']}, Gini {r['gini']:.2f}")
    json.dump(out, open(os.path.join(HERE, "e75_worlds.json"), "w"), indent=1)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "share"
    if what == "worlds":
        worlds(); sys.exit()
    played = e51.coins("E75", what=what)
    out = {}

    def show(title, values, key=None):
        r = e51.score(values); out[key or title.strip()] = r
        print(f"{title:<62} " + ("no whole coin yet" if r is None else
              f"{r['score']:.3f} ({r['low']:.3f} to {r['high']:.3f}); {r['coins']} coins, {r['won']} above a half, {r['lost']} below"))

    print({"share": "SHARE OF THE AGENTS (what the thesis reads)", "tokens": "SHARE OF THE TOKENS (beside it)"}[what])
    print("the later era's brains; the first pair is the thesis's")
    for early, late in PAIRS:
        mine = [c for c in played if c["set"] == f"{WORLD}: {late:,} against {early:,}"]
        share = lambda c: next(v for (run, era), v in c["shares"].items() if era == late)
        show(f"  {late:,} against {early:,}", [share(c) for c in mine])
        for home in (early, late):
            show(f"      in the world of {home:,}", [share(c) for c in mine if c["home"] == home],
                 key=f"{late:,} against {early:,}, in the world of {home:,}")
    json.dump(out, open(os.path.join(HERE, "e75.json" if what == "share" else "e75_tokens.json"), "w"), indent=1)

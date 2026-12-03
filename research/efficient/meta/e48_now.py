"""Experiment 48 as far as it has been played: how far each run is, and its readout so far.
Plays nothing.   python3 research/efficient/meta/e48_now.py

Every 5,000 iterations a run's brains play those of 5,000 iterations before, and those of iterations 5,000 and
50,000 (four coins each; a check's score is the later brains' share of the agents). Here the checks played so far
are pooled as the plan's thesis pools them: the mean of the checks' scores over all runs, its band two standard
errors either side, each check one unit. The thesis reads the checks from 55,000 on against 5,000 iterations
before; it is judged when the runs have ended, not here."""
import json, os, statistics, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import gol_plan, gol_readout, gol_store

HERE = os.path.dirname(os.path.abspath(__file__))


def pooled(rows):
    scores = [r["score"] for r in rows if r["coins"] == 4]
    if len(scores) < 2:
        return None
    mean, se = statistics.mean(scores), statistics.stdev(scores) / len(scores) ** 0.5
    return {"checks": len(scores), "score": mean, "low": mean - 2 * se, "high": mean + 2 * se}


if __name__ == "__main__":
    out = {"runs": {}, "pooled": {}}
    for spec in gol_plan.experiment_runs("E48"):
        meta = gol_store.load_meta(spec.run_id)
        out["runs"][spec.condition] = {"run": spec.run_id, "iteration": meta["iteration"], "status": meta["status"]}
        print(f"{spec.condition} ({spec.run_id}): at iteration {meta['iteration']:,} ({meta['status']})")
    rows = [r for checks in gol_readout.summary("E48").values() for r in checks]
    kinds = {
        "against 5,000 iterations before, checks 10,000 to 50,000": lambda r: r["era"] - r["against"] == 5000 and 10000 <= r["era"] <= 50000,
        "against 5,000 iterations before, checks from 55,000 (the thesis's)": lambda r: r["era"] - r["against"] == 5000 and r["era"] >= 55000,
        "against iteration 5,000, checks 15,000 to 50,000": lambda r: r["against"] == 5000 and 15000 <= r["era"] <= 50000,
        "against iteration 5,000, checks from 55,000": lambda r: r["against"] == 5000 and r["era"] >= 55000,
        "against iteration 50,000, checks from 60,000": lambda r: r["against"] == 50000 and r["era"] >= 60000,
    }
    for name, keep in kinds.items():
        p = pooled([r for r in rows if keep(r)]); out["pooled"][name] = p
        print(f"  {name}: " + ("too few checks" if p is None else f"{p['score']:.3f} ({p['low']:.3f} to {p['high']:.3f}), {p['checks']} checks"))
    founders = [round(r["score"], 3) for r in rows if r["against"] == 0]
    out["against the founders at 5,000"] = founders
    print(f"  against the founders, at iteration 5,000: {founders}")
    json.dump(out, open(os.path.join(HERE, "e48_now.json"), "w"), indent=1)

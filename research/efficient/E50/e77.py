"""Experiment 77: two worlds of Experiment 73 played on under a head count from iteration 37,500 to 45,000. Each run
is read window by window as Experiment 73's were. The thesis reads one number: the links to an agent in the last
window of the world with 30 numbers and seed 6301, against the window before that world thinned (from 29,500, in
the run of Experiment 71). Reads the runs' statistics; plays nothing.   python3 research/efficient/E50/e77.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e56, e73
import gol_plan

THESIS = "30 numbers, seed 6301"

if __name__ == "__main__":
    e71 = {s.condition.rsplit(",", 1)[0].replace("the world of ", ""): s for s in gol_plan.experiment_runs("E71")}
    out = {}
    for spec in gol_plan.experiment_runs("E77"):
        label = spec.condition.replace("the world of ", "").replace(", played on again", "")
        run = out[label] = e73.read(spec)
        print(f"\n{label}")
        if run is None:
            print("  not started")
            continue
        print(f"  at {run['iteration']} ({run['status']}); windows {run['marks']}  (E a world of equals, S a star)")
        for w in run["windows"]:
            print(f"     {w['from']:>5}: {w['agents']:6.0f} agents, {w['links']:5.1f} links each, one link {w['one_link']:.0%}, "
                  f"richest {w['richest_most']:5d}, births per agent {w['births_per_agent']:.3f}, "
                  f"won by a coalition {w['coalition']:.0%}, deaths {w['deaths']}")
    before = next(w for w in e73.read(e71[THESIS])["windows"] if w["from"] == 29500)
    run = out.get(THESIS)
    last = next((w for w in run["windows"] if w["from"] == 44500), None) if run else None
    out["thesis"] = {"before": before["links"], "last": last and last["links"], "status": run and run["status"],
                     "holds": bool(last and run["status"] != "extinct" and last["links"] > before["links"]) if last or (run and run["status"] == "extinct") else None}
    print(f"\nE77: links to an agent in the window from 29,500: {before['links']:.2f}; in the window from 44,500: "
          + (f"{last['links']:.2f}" if last else "not played yet")
          + ("" if out["thesis"]["holds"] is None else "; the thesis " + ("holds" if out["thesis"]["holds"] else "fails")))
    with open(os.path.join(e56.HERE, "e77.json"), "w") as f:
        json.dump(out, f, indent=1)

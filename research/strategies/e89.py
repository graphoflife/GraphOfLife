"""
Experiment 89's reader: can evolution keep a good rule? (book/experiments/E89.json,
book/pages/can-evolution-keep-a-good-rule.md)

The raider set by hand into a B2 brain's weights, planted in a twentieth of worlds 2 and 3 of Experiment 16 at
iteration 2,000, ten places each, three ways: frozen; as an ordinary brain that is copied and changes
(evolving); and a resident's brain planted as an evolving one (the control). Each played 1,000 iterations.

By the thesis's lines, written before any trial was played:
    takes hold   at iteration 1,000 the planting's line (or the frozen raider) is alive and holds more agents
                 than the patch began with and more than the evolving resident planted in the same place
    holds        the evolving raider takes hold in no fewer than three places less than the frozen raider, and
                 its agreement at 1,000 is 0.5 or more in at least half of the places where it takes hold
    fails        four or more places fewer, or nowhere, or agreement below 0.5 in more than half of them
    not shown    the frozen raider takes hold in fewer than 8 of the 20 places

Reported beside it, with no line: each way's share of the agents every 50 iterations; agreement and genotypes
of the evolving lines.

Read afterwards (16 December 2026), with no line drawn before the trials were seen:
    mutation alone  each planted brain changed again and again by the world's own mutation, with nothing
                    selected (PATHS paths a place), and asked the situations its line was asked: the agreement
                    mutation alone leaves after k changes. The world and the situations are rebuilt as the
                    trial built them, and checked against the trial's first row
    depth           how many changes a line's genotypes are from the planted brain. Every change makes a new
                    genotype, so where every agent is as likely to leave descendants, a lineage gains as many
                    changes in an iteration as the line made genotypes per agent it held; summed over the run.
                    Checked where the truth is known, the worlds' own family trees from iteration 1,000 to
                    2,000 (estimator_check): there the lineages that last carry about three times as many
                    changes as this counts, since they run through agents that copy more than others. So each
                    line is read at two depths: the count, and the count times its world's ratio of the
                    trees' truth to the count (tree depth)
    held            (agreement - what mutation alone leaves at the line's depth) / (1 - what it leaves): the
                    share of what mutation alone would have changed that the line still decides as planted
    tokens          the share of the world's tokens each way holds at iteration 1,000
    after the peak  each way's share of the agents and of the tokens at iteration 500 and at 1,000

    python3 research/strategies/e89.py      prints the reading and writes research/strategies/e89.json
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "screen"))

import numpy as np  # noqa: E402

import braintree as BT  # noqa: E402
import GraphOfLife  # noqa: E402
import gol_plan  # noqa: E402
import gol_store  # noqa: E402
import gol_strategies  # noqa: E402
import gol_trial  # noqa: E402
from gol_config import SimConfig  # noqa: E402

NAME = "E89"
WAYS = ("frozen", "raider", "resident")
CHANGES = (1, 2, 3, 4, 6, 8, 11, 16, 22, 32, 45, 64, 90, 128)   # changes after which mutation alone is read
PATHS = 60                                              # paths of changes a place and brain
SEED = 89


def way_of(trial: Dict[str, Any]) -> str:
    if not trial.get("evolve"):
        return "frozen"
    return "raider" if trial["strategy"] == "raider-weights" else "resident"


def trials() -> Dict[Tuple[str, int, str], Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Every played trial: (world, place, way) to (the trial, its result)."""
    out = {}
    for spec in gol_plan.experiment_runs(NAME):
        path = os.path.join(gol_store.run_dir(spec.run_id), "result.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            got = json.load(f)["result"]
        t = spec.trial
        out[(t["run"], int(t["place"]), way_of(t))] = (t, got)
    return out


def at(series: List[Dict[str, Any]], t: int) -> Optional[Dict[str, Any]]:
    """The row of iteration t; None where the planting had died out before (its series stops there)."""
    return series[t] if len(series) > t and series[t]["t"] == t else None


def mine_at(got: Dict[str, Any], t: int) -> int:
    row = at(got["series"], t)
    return int(row["mine"]) if row else 0


def depth(series: List[Dict[str, Any]]) -> Dict[int, float]:
    """A line's estimated changes from the planted brain at each reading: genotypes made over agents held, summed."""
    out, d, t0, g0 = {0: 0.0}, 0.0, 0, 1
    for row in series:
        if row["t"] and "line_genotypes" in row:
            held = float(np.mean([r["mine"] for r in series[t0:row["t"] + 1]]))
            d += (row["line_genotypes"] - g0) / max(held, 1.0)
            out[int(row["t"])] = d
            t0, g0 = int(row["t"]), int(row["line_genotypes"])
    return out


def rebuilt(trial: Dict[str, Any]) -> Tuple[Any, List[int], Any]:
    """The world at planting, the patch, and the line with its situations, as gol_trial.invasion built them."""
    cfg = SimConfig.from_dict({**gol_trial.store.source_config(trial["run"]), **trial.get("rules", {})})
    cfg.extinction_threshold = 0
    world = GraphOfLife.GraphOfLife.from_checkpoint(gol_trial.store.kept_world(trial["run"], int(trial["era"])),
                                                    cfg)
    world.rng = np.random.RandomState(int(trial["place"]))
    patch = gol_strategies.plant(world, trial["strategy"], float(trial["size"]), int(trial["place"]))
    line = gol_trial.Line(world, patch, trial)
    return world, patch, line


def mutation_alone(trial: Dict[str, Any], first_row: Dict[str, Any]) -> Dict[int, float]:
    """The agreement with the planted brain that k changes leave with nothing selected, for each k in CHANGES."""
    world, patch, line = rebuilt(trial)
    if world.G.number_of_nodes() != first_row["agents"] or len(patch) != first_row["mine"]:
        raise RuntimeError(f"{trial['run']} place {trial['place']}: the rebuilt world is not the trial's")
    planted = world.brains[patch[0]]
    rng = np.random.RandomState(SEED * 1000 + int(trial["place"]))
    got: Dict[int, List[float]] = {k: [] for k in CHANGES}
    for _ in range(PATHS):
        b = planted.copy()
        for k in range(1, max(CHANGES) + 1):
            b.mutate(-1, rng, certain=True)
            if k in got:
                got[k].append(float((line.decisions(b) == line.reference).all(axis=1).mean()))
    return {k: float(np.mean(v)) for k, v in got.items()}


def left_at(curve: Dict[int, float], d: float) -> float:
    """What mutation alone leaves at depth d, read off the curve (straight between its points)."""
    ks = [0] + list(CHANGES)
    return float(np.interp(d, ks, [1.0] + [curve[k] for k in CHANGES]))


def held(agreement: float, left: float) -> Optional[float]:
    return (agreement - left) / (1.0 - left) if left < 1.0 else None


def estimator_check(run: str, a: int, z: int) -> Dict[str, Any]:
    """
    The depth estimate where the truth is known: in the world's own family tree from iteration a to z, the
    changes on each living agent's genotype path back to its ancestor alive at a (the truth), against the
    genotypes made in between and seen alive, over the mean number of agents (the estimate, as for a line).
    """
    folder = os.path.join(gol_store.BASE_DIR, ".pilots", "strategies", "e89", run)
    if os.path.realpath(folder) != os.path.abspath(folder):
        raise RuntimeError(f"{folder} goes through a link: not built there")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    try:
        BT.build(run, z, folder=folder)
        b = BT.Built(folder)
        gparent, gkind = (np.load(os.path.join(folder, f"{n}.npy")) for n in ("gparent", "gkind"))
        sa, sz = b.snap[a], b.snap[z]
        where = {int(i): k for k, i in enumerate(sa["inst"])}
        anc = b.up_to(sz["inst"], BT.census_frame(a))
        true = []
        for g_end, x in zip(sz["geno"], anc):
            events = BT.genotype_events(gparent, gkind, int(g_end), int(sa["geno"][where[int(x)]]))
            if events is not None:
                true.append(len(events))
        top_a, top_z = int(sa["geno"].max()), int(sz["geno"].max())
        made = int((gkind[top_a + 1:top_z + 1] != BT.UNSEEN).sum())
        census = [b.alive_at(BT.census_frame(t)).size for t in range(a + 1, z + 1)]
        estimate = made / float(np.mean(census))
        return {"run": run, "from": a, "to": z, "agents": len(true), "true_mean": float(np.mean(true)),
                "true_median": float(np.median(true)), "estimate": estimate,
                "estimate_over_true": estimate / float(np.mean(true))}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main() -> Dict[str, Any]:
    got = trials()
    worlds = sorted({w for w, _, _ in got})
    places = sorted({p for _, p, _ in got})
    T = max(int(t["T"]) for t, _ in got.values())
    tokens = {w: int(gol_store.load_meta(w)["config"]["total_tokens"]) for w in worlds}

    checks = {w: estimator_check(w, int(got[(w, places[0], "frozen")][0]["era"]) // 2,
                                 int(got[(w, places[0], "frozen")][0]["era"])) for w in worlds}
    ratio = {w: c["true_mean"] / c["estimate"] for w, c in checks.items()}
    plantings: List[Dict[str, Any]] = []
    curves: Dict[str, Dict[str, Dict[int, float]]] = {"raider": {}, "resident": {}}
    for w in worlds:
        for p in places:
            if not all((w, p, way) in got for way in WAYS):
                continue
            row: Dict[str, Any] = {"world": w, "place": p}
            res_mine = mine_at(got[(w, p, "resident")][1], T)
            for way in WAYS:
                trial, r = got[(w, p, way)]
                last = at(r["series"], T)
                one: Dict[str, Any] = {
                    "agents": int(last["mine"]) if last else 0,
                    "world_agents": int(last["agents"]) if last else None,
                    "share": (last["mine"] / last["agents"]) if last and last["agents"] else 0.0,
                    "tokens": (last["tokens"] / tokens[w]) if last else 0.0,
                    "share_500": (lambda x: x["mine"] / x["agents"] if x and x["agents"] else 0.0)(at(r["series"], 500)),
                    "tokens_500": (lambda x: x["tokens"] / tokens[w] if x else 0.0)(at(r["series"], 500)),
                    "patch": int(r["patch"]),
                    "died_at": None if last and last["mine"] else int(r["series"][-1]["t"])}
                one["grew"] = one["agents"] > one["patch"]
                if way != "resident":
                    one["takes_hold"] = one["grew"] and one["agents"] > res_mine
                if way != "frozen":
                    d = depth(r["series"])
                    curve = mutation_alone(trial, r["series"][0])
                    curves[way][f"{w} {p}"] = curve
                    reads = []
                    for x in r["series"]:
                        if x.get("agreement") is not None and x["t"] in d:
                            left = left_at(curve, d[x["t"]])
                            deep = left_at(curve, d[x["t"]] * ratio[w])
                            reads.append({"t": int(x["t"]), "agreement": float(x["agreement"]),
                                          "least": float(x["agreement_least"]), "genotypes": int(x["genotypes"]),
                                          "line_genotypes": int(x["line_genotypes"]), "depth": d[x["t"]],
                                          "tree_depth": d[x["t"]] * ratio[w], "left": left, "tree_left": deep,
                                          "held": held(float(x["agreement"]), left),
                                          "tree_held": held(float(x["agreement"]), deep)})
                    one["reads"] = reads
                    if last and reads and reads[-1]["t"] == T:
                        one.update({k: reads[-1][k] for k in ("agreement", "least", "genotypes", "depth", "left",
                                                              "held", "tree_depth", "tree_left", "tree_held")})
                row[way] = one
            plantings.append(row)
            print(f"  {w} place {p}: frozen {row['frozen']['agents']}, raider {row['raider']['agents']}"
                  f" (agreement {row['raider'].get('agreement', float('nan')):.3f}, left by mutation alone"
                  f" {row['raider'].get('left', float('nan')):.3f}), resident {row['resident']['agents']}",
                  flush=True)

    frozen_hold = sum(r["frozen"]["takes_hold"] for r in plantings)
    evolving = [r["raider"] for r in plantings if r["raider"]["takes_hold"]]
    agreeing = sum(e.get("agreement", 0.0) >= 0.5 for e in evolving)
    if frozen_hold < 8:
        verdict = "not shown"
    elif frozen_hold - len(evolving) >= 4 or not evolving or len(evolving) - agreeing > len(evolving) / 2:
        verdict = "fails"
    else:
        verdict = "holds"

    def med(xs: List[float]) -> Optional[float]:
        xs = [x for x in xs if x is not None]
        return float(np.median(xs)) if xs else None

    over_time = []
    for t in range(0, T + 1, 50):
        step: Dict[str, Any] = {"t": t}
        for way in WAYS:
            step[f"{way}_share"] = med([(lambda x: x["mine"] / x["agents"] if x and x["agents"] else 0.0)(
                at(got[(r['world'], r['place'], way)][1]["series"], t)) for r in plantings])
        for way in ("raider", "resident"):
            reads = [x for r in plantings for x in r[way].get("reads", []) if x["t"] == t]
            step[way] = {"living": len(reads), "agreement": med([x["agreement"] for x in reads]),
                         "depth": med([x["depth"] for x in reads]), "left": med([x["left"] for x in reads]),
                         "held": med([x["held"] for x in reads]), "tree_left": med([x["tree_left"] for x in reads]),
                         "tree_held": med([x["tree_held"] for x in reads]),
                         "genotypes": med([x["genotypes"] for x in reads])}
        over_time.append(step)

    paired = {"raider_more_agents": sum(r["raider"]["agents"] > r["frozen"]["agents"] for r in plantings),
              "raider_more_tokens": sum(r["raider"]["tokens"] > r["frozen"]["tokens"] for r in plantings),
              "plantings": len(plantings)}
    after = {}
    for way in ("frozen", "raider"):
        alive = [r[way] for r in plantings if r[way]["agents"] > 0]
        after[way] = {"alive": len(alive),
                      "share_fell": sum(x["share"] < x["share_500"] for x in alive),
                      "tokens_fell": sum(x["tokens"] < x["tokens_500"] for x in alive),
                      "share_500": med([x["share_500"] for x in alive]), "share_end": med([x["share"] for x in alive]),
                      "tokens_500": med([x["tokens_500"] for x in alive]),
                      "tokens_end": med([x["tokens"] for x in alive])}
    reading = {
        "verdict": verdict,
        "frozen_takes_hold": frozen_hold,
        "raider_takes_hold": len(evolving),
        "raider_agreement_at_least_half": agreeing,
        "raider_agreement": [e.get("agreement") for e in evolving],
        "resident_grew": sum(r["resident"]["grew"] for r in plantings),
        "resident_alive": sum(r["resident"]["agents"] > 0 for r in plantings),
        "tokens_end": {way: med([r[way]["tokens"] for r in plantings]) for way in WAYS},
        "share_end": {way: med([r[way]["share"] for r in plantings]) for way in WAYS},
        "paired": paired,
        "after_the_peak": after,
        "at_the_end": {way: {k: med([r[way].get(k) for r in plantings if r[way]["agents"] > 0])
                             for k in ("agreement", "depth", "left", "held", "tree_depth", "tree_left", "tree_held",
                                       "genotypes")}
                       for way in ("raider", "resident")},
        "mutation_alone": {way: {str(k): med([c[k] for c in curves[way].values()]) for k in CHANGES}
                           for way in curves},
        "estimator_check": list(checks.values()),
        "frozen_died_at": [r["frozen"]["died_at"] for r in plantings if r["frozen"]["died_at"] is not None],
        "over_time": over_time,
    }
    out = {"experiment": NAME, "reading": reading, "plantings": plantings, "curves": curves}
    with open(os.path.join(HERE, "e89.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in reading.items() if k != "over_time"}, indent=1))
    return out


if __name__ == "__main__":
    main()

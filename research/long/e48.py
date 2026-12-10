"""Experiment 48, played to its end: three worlds for 100,000 iterations. Did the brains keep getting better?

The thesis reads the checks from iteration 55,000 to 100,000: at each, a run's brains play those of 5,000
iterations before (four coins; a coin is two contests with one deal, the two sides in swapped places; a check's
score is the later brains' share of the agents, the mean of its coins). Pooled over the three runs, each check one
value, it holds if the mean and the whole of its band (two standard errors either side) lie above 0.5.

Beside it, with no line drawn:

- each run alone, and the first half of the run;
- the fixed eras: every check against the brains of iterations 5,000 and 50,000, which tell steady progress from
  brains that go round in circles;
- how the contests end (how many with one side holding 99 agents in 100 or more), and the later brains' score in
  their own world and in the earlier era's;
- each world's course: its averages over ten blocks of 10,000 iterations, from the statistics;
- the kept worlds (one every 2,500 iterations): how old the agents are, how many of them and of their brains were
  already there 2,500 iterations before, and how much of a brain lasts. A brain is the row of all its weights. How
  alike two brains are is the cosine between their rows: 1 for the same brain, 0 for two brains drawn afresh.
  `alike` is that cosine between two agents of one kept world, over all pairs. The mean brain of a kept world is
  the average of every weight over its agents, and `held` is the cosine between the mean brains of two kept
  worlds, by how far apart they are: the share of the brain that is still there. Beside it the distance between
  two mean brains, in units of the spread of the agents' own brains about their mean: steps that keep one
  direction add up (a distance that grows with the lag, exponent near 1); steps at random add up as the root of
  their number (near 0.5); brains drawn again and again from one range get no further apart (near 0).
- what the mutation rule alone would leave. A mutation redraws a share `mutation_sparsity` of a layer's weights
  with a chance of `mutation_sparsity` (GraphOfLife.Brain._perturb), so one mutation redraws that share squared
  of a brain on average, and of a weight nobody selects for, exp(-share squared x mutations) is left. Where
  brains mutate in place after every game the mutations on a line of descent are known without its tree:
  `mutation_probability` an iteration. Where brains mutate only when copied, they depend on how many copies the
  line went through, which this run's frames could tell only from the restart on (not read here).

Reads the readout's contests, the runs' statistics and their kept worlds; plays nothing.

    python3 research/long/e48.py        prints the tables and writes e48.json beside this file
"""
import json
import math
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import gol_plan                              # noqa: E402
import gol_readout                           # noqa: E402
import gol_store as store                    # noqa: E402

HALF, LAG, EARLY, END = 50000, 5000, 5000, 100000
BLOCK, WON = 10000, 0.99
SERIES = ("nodes", "meanDegree", "gini", "dimension", "distinctBrains", "transitivity")


def pooled(scores):
    """The mean of the checks' scores and its band, two standard errors either side; each check one value."""
    if len(scores) < 2:
        return None
    mean, se = statistics.mean(scores), statistics.stdev(scores) / len(scores) ** 0.5
    return {"checks": len(scores), "score": mean, "low": mean - 2 * se, "high": mean + 2 * se,
            "above": sum(s > 0.5 for s in scores), "below": sum(s < 0.5 for s in scores)}


KINDS = {
    "5,000 iterations before, checks from 55,000 (the thesis)":
        lambda r: r["era"] - r["against"] == LAG and r["era"] > HALF,
    "5,000 iterations before, checks 10,000 to 50,000":
        lambda r: r["era"] - r["against"] == LAG and 2 * LAG <= r["era"] <= HALF,
    "iteration 5,000, checks 15,000 to 50,000": lambda r: r["against"] == EARLY and 3 * LAG <= r["era"] <= HALF,
    "iteration 5,000, checks from 55,000": lambda r: r["against"] == EARLY and r["era"] > HALF,
    "iteration 50,000, checks from 60,000": lambda r: r["against"] == HALF and r["era"] >= HALF + 2 * LAG,
}


def readout(runs):
    """The checks pooled and each run alone, for every kind of pairing; and how the contests end."""
    checks = gol_readout.summary("E48")
    out = {"pooled": {}, "runs": {name: {} for name in runs.values()}}
    for kind, keep in KINDS.items():
        every = [r for rows in checks.values() for r in rows if keep(r) and r["coins"] == 4]
        out["pooled"][kind] = pooled([r["score"] for r in every])
        for run_id, name in runs.items():
            mine = [r for r in checks.get(run_id, []) if keep(r) and r["coins"] == 4]
            out["runs"][name][kind] = {**(pooled([r["score"] for r in mine]) or {}),
                                       "scores": {r["era"]: r["score"] for r in mine}}
    out["founders"] = {runs[run_id]: r["score"] for run_id, rows in checks.items() for r in rows if r["against"] == 0}
    played = [c for c in gol_readout.contests("E48") if c["against"] != 0]
    out["contests"] = {"played": len(played),
                       "one_side_took_all": sum(c["score"] >= WON or c["score"] <= 1 - WON for c in played),
                       "later_at_home": statistics.mean(c["score"] for c in played if c["home"] == c["era"]),
                       "later_away": statistics.mean(c["score"] for c in played if c["home"] != c["era"])}
    thesis = out["pooled"]["5,000 iterations before, checks from 55,000 (the thesis)"]
    reached = sum(store.load_meta(run_id)["iteration"] >= END for run_id in runs)
    out["thesis"] = {**thesis, "runs_at_the_end": reached,
                     "verdict": "undecided" if reached < 2 else "holds" if thesis["low"] > 0.5 else "fails"}
    return out


def course(run_id):
    """A world's averages over blocks of 10,000 iterations, after the game; births and agents cut off, to an agent."""
    sums = {}
    with open(os.path.join(store.run_dir(run_id), "stats.jsonl")) as f:
        for line in f:
            if not line.endswith("\n"):
                break
            r = json.loads(line)
            block = sums.setdefault(min(r["iteration"], END - 1) // BLOCK, {})
            if r["phase"] == 1:
                for key, value in (("births", r.get("births")), ("lived", r.get("nodes_before")),
                                   ("cut_off", r.get("orphaned"))):
                    block.setdefault(key, []).append(value or 0)
            else:
                for key in SERIES:
                    if r.get(key) is not None:
                        block.setdefault(key, []).append(r[key])
                if r.get("maxTokens") is not None and r.get("tokens"):
                    block.setdefault("richest", []).append(r["maxTokens"] / r["tokens"])
                block.setdefault("cut_off", []).append(r.get("orphaned") or 0)
                block.setdefault("count", []).append((r["nodes"], r["iteration"]))
    out = []
    for k in sorted(sums):
        b, lived = sums[k], sum(sums[k].get("lived", [])) or None
        out.append({"from": k * BLOCK, **{key: float(np.mean(b[key])) for key in SERIES + ("richest",) if b.get(key)},
                    "fewest": min(b["count"])[0], "fewest_at": min(b["count"])[1], "most": max(b["count"])[0],
                    "births": sum(b["births"]) / lived if lived else None,
                    "cut_off": sum(b["cut_off"]) / lived if lived else None})
    return out


def departure(blocks):
    """For each average, how far the block furthest from the mean of all blocks lies from it, as a share of it."""
    out = {}
    for key in SERIES + ("richest", "births", "cut_off"):
        values = [b[key] for b in blocks if b.get(key) is not None]
        mean = statistics.mean(values)
        out[key] = max(abs(v - mean) for v in values) / mean
    return out


def brains_of(world):
    """Every agent's brain as one row of weights."""
    keys = sorted(k for k in world.files if k[0] in "Wb" and k[1:].isdigit())
    rows = np.concatenate([world[k].reshape(world[k].shape[0], -1) for k in keys], axis=1)
    return rows.astype(np.float32)             # kept as 16-bit numbers, too coarse to add up thousands of


def alike(brains):
    """The mean cosine between the brains of two agents, over all pairs."""
    unit = brains / np.linalg.norm(brains, axis=1)[:, None]
    n = len(unit)
    return float((np.linalg.norm(unit.sum(axis=0)) ** 2 - n) / (n * (n - 1)))


def kept(run_id):
    """Every kept world: its agents' ages, who was there before, and where the brains are."""
    rows, means = [], []
    before = None
    for at in store.archived(run_id):
        world = np.load(os.path.join(store.run_dir(run_id), "archive", f"world_{at:06d}.npz"))
        ids, brain_ids, ages = world["ids"], world["brain_ids"], at - world["born_at"]
        brains = brains_of(world)
        mean = brains.mean(axis=0)
        row = {"at": at, "agents": len(ids), "median_age": float(np.median(ages)), "oldest": int(ages.max()),
               "spread": float(np.sqrt(((brains - mean) ** 2).sum(axis=1).mean())),
               "brains": int(len(np.unique(brain_ids))),
               "commonest": float(np.unique(brain_ids, return_counts=True)[1].max() / len(ids)),
               "alike": alike(brains)}
        if before is not None:
            row["agents_from_before"] = float(np.isin(ids, before["ids"]).mean())
            row["brains_from_before"] = float(np.isin(brain_ids, before["brain_ids"]).mean())
        rows.append(row)
        means.append(mean)
        before = {"ids": ids, "brain_ids": brain_ids}
    return rows, np.array(means)


def movement(rows, means, first=EARLY):
    """How far apart two kept worlds' mean brains are, in units of the agents' own spread, by their lag."""
    start = next(k for k, r in enumerate(rows) if r["at"] >= first)       # the founders' random brains left out
    spread = float(np.mean([r["spread"] for r in rows[start:]]))
    lags = {}
    for a in range(start, len(rows)):
        for b in range(a + 1, len(rows)):
            lags.setdefault(rows[b]["at"] - rows[a]["at"], []).append(float(np.linalg.norm(means[b] - means[a])))
    distance = {lag: float(np.mean(d)) / spread for lag, d in sorted(lags.items()) if len(d) >= 4}
    x, y = np.log(list(distance)), np.log(list(distance.values()))
    return {"spread": spread, "distance": distance, "exponent": float(np.polyfit(x, y, 1)[0])}


def held(rows, means, config, first=EARLY):
    """How much of the mean brain is still there, by the lag between two kept worlds; and what mutation leaves."""
    start = next(k for k, r in enumerate(rows) if r["at"] >= first)
    unit = means[start:] / np.linalg.norm(means[start:], axis=1)[:, None]
    cosine = unit @ unit.T
    step = rows[start + 1]["at"] - rows[start]["at"]
    by_lag = {}
    for k in range(1, len(unit)):
        d = np.diag(cosine, k)
        if len(d) >= 4:
            by_lag[k * step] = {"mean": float(d.mean()), "least": float(d.min()), "most": float(d.max()),
                                "pairs": len(d)}
    steps = np.diag(cosine, 1)
    founders = means[0] / np.linalg.norm(means[0])
    redrawn = float(config["mutation_sparsity"]) ** 2                    # the share of a brain one mutation redraws
    in_place = not config.get("mutate_on_replication")
    return {"by_lag": by_lag, "steps": [float(c) for c in steps],
            "steps_over_a_quarter": int((steps > 0.25).sum()),
            "from_20000": float(np.mean([c for k in range(1, len(unit)) if k * step >= 20000
                                         for c in np.diag(cosine, k)])),
            "most_from_20000": float(max(c for k in range(1, len(unit)) if k * step >= 20000
                                         for c in np.diag(cosine, k))),
            "noise": 1 / means.shape[1] ** 0.5,                           # the cosine of two unrelated rows
            "with_the_founders": float(np.mean(unit @ founders)),
            "weights": int(means.shape[1]), "redrawn_by_a_mutation": redrawn, "mutates_in_place": in_place,
            "left_by_mutation_alone": (math.exp(-redrawn * float(config["mutation_probability"]) * step)
                                       if in_place else None),
            # Rough: read from the mean of the steps, and only where that mean stands clear of two unrelated brains.
            "mutations_on_the_line": (-math.log(float(steps.mean())) / redrawn
                                      if steps.mean() > 2 / means.shape[1] ** 0.5 else None),
            "mutations_at_the_most_held_step": (-math.log(float(steps.max())) / redrawn
                                                if steps.mean() > 2 / means.shape[1] ** 0.5 else None),
            # In place a brain mutates after every game, and a child once more at its birth: at least this many.
            "mutations_by_chance": float(config["mutation_probability"]) * step if in_place else None}


def said(value, form=".3f"):
    return "-" if value is None else format(value, form)


if __name__ == "__main__":
    specs = gol_plan.experiment_runs("E48")
    runs = {spec.run_id: spec.condition for spec in specs}
    out = {"readout": readout(runs), "course": {}, "furthest_block": {}, "kept": {}, "movement": {},
           "held": {}}

    r = out["readout"]
    print("THE READOUT (the later brains' share of the agents; a check is one value)")
    for kind, p in r["pooled"].items():
        print(f"  against {kind}: {p['score']:.3f} ({p['low']:.3f} to {p['high']:.3f}), {p['checks']} checks, "
              f"{p['above']} above a half, {p['below']} below")
        for name in runs.values():
            q = r["runs"][name][kind]
            print(f"      {name:22s} {q['score']:.3f} ({q['low']:.3f} to {q['high']:.3f}), {q['above']} above, "
                  f"{q['below']} below | " + " ".join(f"{era // 1000}:{s:.2f}" for era, s in q["scores"].items()))
    print(f"  against the founders, at iteration 5,000: {r['founders']}")
    c = r["contests"]
    print(f"  {c['one_side_took_all']} of {c['played']} contests ended with one side holding {WON:.0%} of the agents "
          f"or more; the later brains' score at home {c['later_at_home']:.3f}, in the earlier world "
          f"{c['later_away']:.3f}")
    print(f"  the thesis {r['thesis']['verdict']} ({r['thesis']['runs_at_the_end']} runs reached the end)")

    for spec in specs:
        name = spec.condition
        out["course"][name] = course(spec.run_id)
        print(f"\n{name}: the course, in blocks of {BLOCK:,} iterations")
        print("    from   agents  fewest (at)      most  links   gini  richest  dimension  brains  births  cut off")
        for b in out["course"][name]:
            print(f"  {b['from']:6d}  {b['nodes']:7.0f}  {b['fewest']:6d} ({b['fewest_at']:6d})  {b['most']:5d}  {b['meanDegree']:5.2f}  {b['gini']:5.3f}  "
                  f"{b['richest']:7.2%}  {said(b.get('dimension'), '9.2f')}  {b['distinctBrains']:6.0f}  "
                  f"{said(b['births'], '6.3f')}  {said(b['cut_off'], '7.3f')}")
        far = out["furthest_block"][name] = departure(out["course"][name])
        print("  the block furthest from the mean of the ten: " + ", ".join(f"{k} {v:.1%}" for k, v in far.items()))
        rows, means = kept(spec.run_id)
        out["kept"][name] = rows
        m = out["movement"][name] = movement(rows, means)
        h = out["held"][name] = held(rows, means, store.load_meta(spec.run_id)["config"])
        late = [k for k in rows if k["at"] >= EARLY]
        print(f"  kept worlds from {EARLY:,} on: median age {statistics.median(k['median_age'] for k in late):.0f} "
              f"(least {min(k['median_age'] for k in late):.0f}, most {max(k['median_age'] for k in late):.0f}), "
              f"oldest agent {max(k['oldest'] for k in late)}; agents already there 2,500 before: "
              f"most {max(k['agents_from_before'] for k in late):.1%}; brains already there: "
              f"most {max(k['brains_from_before'] for k in late):.1%}")
        print(f"  two agents of one kept world are alike by {statistics.median(k['alike'] for k in late):.2f} "
              f"(least {min(k['alike'] for k in late):.2f}, most {max(k['alike'] for k in late):.2f}); the commonest "
              f"brain holds {statistics.median(k['commonest'] for k in late):.1%} of the agents "
              f"(most {max(k['commonest'] for k in late):.1%})")
        print(f"  held of the mean brain ({h['weights']:,} weights; two unrelated brains: about {h['noise']:.3f}): " +
              "  ".join(f"{lag // 1000}k {c['mean']:+.3f}" for lag, c in h["by_lag"].items()
                        if lag in (2500, 5000, 10000, 20000, 40000, 80000)))
        print(f"    after 2,500 iterations: least {h['by_lag'][2500]['least']:+.3f}, most "
              f"{h['by_lag'][2500]['most']:+.3f}, above a quarter in {h['steps_over_a_quarter']} of "
              f"{len(h['steps'])} steps; 20,000 or more apart {h['from_20000']:+.4f} (most {h['most_from_20000']:+.3f}); "
              f"with the founders "
              f"{h['with_the_founders']:+.4f}")
        print(f"    one mutation redraws {h['redrawn_by_a_mutation']:.0%} of a brain on average; mutation alone "
              f"would leave {said(h['left_by_mutation_alone'], '.4f')} after 2,500 iterations; mutations on the "
              f"line by what is held: {said(h['mutations_on_the_line'], '.0f')} (at the most held step "
              f"{said(h['mutations_at_the_most_held_step'], '.0f')}; by chance at least "
              f"{said(h['mutations_by_chance'], '.0f')})")
        print(f"  two mean brains are {m['distance'][2500]:.2f} spreads apart after 2,500 iterations and "
              f"{m['distance'][80000]:.2f} after 80,000 (exponent {m['exponent']:.2f})")

    with open(os.path.join(HERE, "e48.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\nresearch/long/e48.json written")

"""Experiment 48: do the brains of different eras decide alike, though their weights differ?

research/long/e48.py finds that two kept worlds 20,000 iterations apart have brains with no weight in common. Two
different rows of weights can still decide alike. So here brains of many eras are shown the same situations, and
what they decide is compared. Nothing is simulated: a situation is what one living agent of a kept world reads
(its own state, its neighbours', their messages), and a brain's decisions in it are worked out by the engine's
rules (research/oee/checks/diversity.py, as research/screen/candidates.py uses it for heredity).

For each run:

- brains: AGENTS agents drawn at random from the world kept at each of ERAS, and as many founders (the random
  brains of iteration 0);
- situations: SITUATIONS drawn from each of the worlds kept at WORLDS, each with 8 draws of the random inputs;
- the distance between two brains is diversity.distance's, from 0 to 1: over the situations, the mean of how
  differently they stake (total variation) and of the differences of five decisions (the share staked at home,
  the child's share, the spread, linking, revolting). A brain's distance from itself, between two halves of the
  draws, is the floor.

Read from it: each of the five decisions, averaged over the situations, for the founders and for each era; how
far apart two agents of one era decide; two agents of eras a given lag apart; an agent and a
founder; two founders. `held` puts the eras on one scale, as the heredity index does: 1 where two eras decide as
alike as two agents of one era, 0 where they decide as differently as an agent and a founder.

    python3 research/long/e48_play.py        prints the table and writes e48_play.json beside this file
"""
import json
import os
import sys

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np                                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "screen"))
import gol_plan                                                          # noqa: E402
import candidates as K                                                   # noqa: E402

ERAS = tuple(range(5000, 100001, 5000))
WORLDS = (25000, 50000, 75000, 100000)
AGENTS, SITUATIONS, SEED = 30, 60, 48
LAGS = (5000, 10000, 20000, 40000, 80000)


def brains_of(D, run_id, at, rng):
    """AGENTS brains of the world kept at `at`, drawn at random among its living agents."""
    world = D.load(f"{run_id}:{at}", game=False)
    living = sorted(int(u) for u in world.G.nodes())
    return [world.brains[u].copy() for u in rng.choice(living, size=min(AGENTS, len(living)), replace=False)]


def distances(D, run_id, brains, rng):
    """
    Every brain against every brain, the mean over the situations of every world of WORLDS; and each brain's
    mean of each of the five decisions over those situations.
    """
    total = np.zeros((len(brains), len(brains)))
    means = {d: np.zeros(len(brains)) for d in D.DECISIONS}
    for at in WORLDS:
        world = D.load(f"{run_id}:{at}", game=False)
        sits = D.situations(world, rng, SITUATIONS)
        decided, stakes = D.play(world, brains, sits)
        for d in D.DECISIONS:
            means[d] += decided[d].mean(axis=(1, 2)) / len(WORLDS)
        p, q = D.profiles(decided, stakes, len(sits))
        cross = D.distance(p, q, len(sits))
        total += (cross + cross.T) / 2
    return total / len(WORLDS), means


def read(D, run_id):
    rng = np.random.RandomState(SEED)
    eras = (0,) + ERAS
    brains, era_of = [], []
    for at in eras:
        mine = brains_of(D, run_id, at, rng)
        brains += mine
        era_of += [at] * len(mine)
    era_of = np.array(era_of)
    dist, means = distances(D, run_id, brains, rng)
    decisions = {}
    for d, m in means.items():
        of_era = [float(m[era_of == a].mean()) for a in ERAS]
        decisions[d] = {"founders": float(m[era_of == 0].mean()), "founders_spread": float(m[era_of == 0].std()),
                        "eras": float(np.mean(of_era)), "eras_least": min(of_era), "eras_most": max(of_era),
                        "spread_in_an_era": float(np.mean([m[era_of == a].std() for a in ERAS]))}
    other = ~np.eye(len(brains), dtype=bool)

    def between(a, b):
        block = dist[np.ix_(era_of == a, era_of == b)]
        return float(block[other[np.ix_(era_of == a, era_of == b)]].mean())

    grid = {a: {b: between(a, b) for b in eras} for a in eras}
    within = float(np.mean([grid[a][a] for a in ERAS]))
    founder = float(np.mean([grid[0][a] for a in ERAS]))
    by_lag = {lag: float(np.mean([grid[a][a + lag] for a in ERAS if a + lag in grid])) for lag in LAGS}
    return {"brains": len(brains), "itself": float(np.diag(dist)[era_of > 0].mean()),
            "within_an_era": within, "within_least": min(grid[a][a] for a in ERAS),
            "within_most": max(grid[a][a] for a in ERAS),
            "by_lag": by_lag, "against_founders": founder, "founders": grid[0][0],
            "held": {lag: (founder - d) / (founder - within) for lag, d in by_lag.items()},
            "decisions": decisions,
            "pairs_of_eras_closer_than_within_most": int(sum(
                grid[a][b] <= max(grid[c][c] for c in ERAS) for a in ERAS for b in ERAS if a < b)),
            "pairs_of_eras": len(ERAS) * (len(ERAS) - 1) // 2,
            "grid": {str(a): {str(b): round(v, 5) for b, v in row.items()} for a, row in grid.items()}}


if __name__ == "__main__":
    D = K._diversity()
    out = {}
    for spec in gol_plan.experiment_runs("E48"):
        r = out[spec.condition] = read(D, spec.run_id)
        print(f"{spec.condition}: {r['brains']} brains; a brain from itself {r['itself']:.3f}; two agents of one era "
              f"{r['within_an_era']:.3f} ({r['within_least']:.3f} to {r['within_most']:.3f}); an agent and a founder "
              f"{r['against_founders']:.3f}; two founders {r['founders']:.3f}", flush=True)
        print("    two agents of eras apart by: " + "  ".join(
            f"{lag // 1000}k {d:.3f} (held {r['held'][lag]:+.2f})" for lag, d in r["by_lag"].items()), flush=True)
        for d, m in r["decisions"].items():
            print(f"    {d:7s} founders {m['founders']:.3f} (spread {m['founders_spread']:.3f}); the eras "
                  f"{m['eras']:.3f}, from {m['eras_least']:.3f} to {m['eras_most']:.3f} (spread in an era "
                  f"{m['spread_in_an_era']:.3f})", flush=True)
        print(f"    pairs of eras no further apart than the widest single era: "
              f"{r['pairs_of_eras_closer_than_within_most']} of {r['pairs_of_eras']}", flush=True)
        with open(os.path.join(HERE, "e48_play.json"), "w") as f:
            json.dump(out, f, indent=1)

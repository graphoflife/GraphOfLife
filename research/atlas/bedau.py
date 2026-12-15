"""
Bedau's evolutionary activity for every recorded world with all its frames, against two shadows.

Step 3 of the plan of 12 December 2026 (research/plan-2026-12-12.md, Goal 3: honest measures). Round 3's worlds
were read against a shadow of pure luck (research/screen/braintree.py, test 3 of did-evolution-happen.md): the
same copies at the same moments, every copy's parent drawn evenly among the living. A world can beat that shadow
without any line doing better than another: where some agents copy far more than others at one moment (the
rich win the game), but nothing of it is passed on. So every world is now read against two shadows:

    luck        every copy's parent drawn evenly among the living (round 3's shadow)
    shuffled    each phase's real parents keep how many copies they made, but who made them is shuffled among
                the living, anew in every phase: the skew of each moment kept, its carrying on along a line
                broken. A world beats this shadow only where success runs in lines

Both are checked on made-up worlds first (tests/test_judge.py): a world whose parents are drawn as the luck
shadow draws them reads near zero against both; one where luck is skewed at every moment but not inherited
fools the luck shadow (lines that live longer than luck's by 4.4 of its spreads) and reads 0.0 against the
shuffled one; one where fitness is inherited beats both.

What a world's card holds, for each shadow (braintree.shadow_readings, 100 replicates): in each era between kept
worlds (the whole run as one era where none was kept), the clades of the era's first living, followed to its
end: how many persist, the largest's share, how long they live, and their activity (a clade's size summed over
the era's iterations; significantly active where it beats 99% of the shadow's clades, Bedau, Snyder and Packard
1998), each as the real value, the shadow's mean and spread, and z. Summed up:

    excess        the share of all activity held by significantly active clades, the real world's less the
                  shadow's, averaged over the eras: 0 where lines fare as the shadow's
    late_excess   the same over the second half of the eras
    trend         Spearman's rank correlation of an era's excess with its place in time (three eras or more):
                  activity that keeps coming (Bedau's class 3, unbounded) does not fall

And MODES (Dolson, Vostinar, Wiser and Ofria 2019), in every era that starts at a kept world, against the same
shadows (braintree.modes): its persistence filter keeps the genotypes of the era's first living whose lines
still live at its end; read are how many (persistent), how many were not persistent in the era before (change),
how many never were (novelty, and new_share, its share of the persistent), and their effective number weighted
by how many hold each (ecology). MODES has no null of its own; here each is set against what the shadow's lines
would have kept (modes_z: positive where the real world has more). MODES's fourth measure, complexity, is not
read: every brain of a world has the same size.

The tree is built in one pass over the frames into a work folder, read, and removed.

    python3 research/atlas/bedau.py [--jobs 2] [--again] [--only RUN ...] [--most N]
        one file per run in GraphOfLifeRuns/.pilots/atlas/bedau/, the table in research/atlas/bedau.json,
        the smallest worlds first; the reading across worlds (reading()) in research/atlas/bedau_reading.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "screen"))
sys.path.insert(0, os.path.join(ROOT, "research", "method"))
sys.path.insert(0, os.path.join(ROOT, "research", "standing"))

import numpy as np  # noqa: E402

import braintree as BT  # noqa: E402
import gol_store  # noqa: E402
import stats  # noqa: E402
from stats import spearman  # noqa: E402

MODES_KEYS = ("persistent", "change", "novelty", "new_share", "ecology")
CACHE = os.path.join(gol_store.BASE_DIR, ".pilots", "atlas", "bedau")
VERSION = 2


def iterations(meta: Dict[str, Any]) -> int:
    return int(meta.get("iteration") or 0)


def readable(run_id: str) -> bool:
    """
    A run whose every frame was kept, from its first: the tree needs them all. A run that went on from another's
    world (the sequels of Experiment 67) keeps its frames from where it began, and its tree has no roots here.
    """
    meta = gol_store.load_meta(run_id)
    n = iterations(meta)
    return (n > 0 and int(meta.get("frame_count") or 0) >= 2 * n
            and os.path.exists(gol_store.frame_path(run_id, 0)))


def summary(readings: Dict[str, Any]) -> Dict[str, Any]:
    excess = [e["active_share"]["real"] - e["active_share"]["shadow"] for e in readings["eras"]
              if e["active_share"]["shadow"] is not None and e["active_share"]["real"] is not None]
    late = excess[len(excess) // 2:]
    return {"excess": float(np.mean(excess)) if excess else None,
            "late_excess": float(np.mean(late)) if late else None,
            "trend": spearman(list(range(len(excess))), excess) if len(excess) >= 3 else None,
            "z": readings["z"], "modes_z": readings.get("modes_z"),
            "modes": {k: float(np.nanmean(v)) if any(np.isfinite(v)) else None
                      for k, v in ((k, [e["modes"][k]["real"] for e in readings["eras"] if e.get("modes")
                                        and e["modes"][k]["real"] is not None]) for k in MODES_KEYS)}}


def card(run_id: str) -> Dict[str, Any]:
    meta = gol_store.load_meta(run_id)
    n = iterations(meta)
    folder = os.path.join(CACHE, "work", run_id)
    if os.path.realpath(folder) != os.path.abspath(folder):
        raise RuntimeError(f"{folder} goes through a link: not built there")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    try:
        started = time.time()
        built = BT.build(run_id, n, folder=folder)
        b = BT.Built(folder)
        if b.alive_at(b.last).size == 0:
            return {"run": run_id, "skipped": "no agent left at the end"}
        eras = sorted(e for e in b.snap if 0 < e <= n) or [n]
        out: Dict[str, Any] = {"run": run_id, "iterations": n, "eras": eras, "instances": int(built["instances"]),
                               "agents_end": int(b.alive_at(b.last).size), "build_seconds": time.time() - started}
        for kind in BT.SHADOW_KINDS:
            readings = BT._plain(BT.shadow_readings(b, n, shadow=kind, eras=eras))
            out[kind] = {"summary": summary(readings), "readings": readings}
        del b
        return out
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def cached(run_id: str, again: bool = False) -> Dict[str, Any]:
    path = os.path.join(CACHE, f"{run_id}.json")
    meta_path = os.path.join(gol_store.BASE_DIR, run_id, "meta.json")
    if not again and os.path.exists(path):
        with open(path) as f:
            kept = json.load(f)
        if kept.get("version") == VERSION and kept.get("mtime") == os.path.getmtime(meta_path):
            return kept["card"]
    try:
        got = card(run_id)
    except Exception as e:  # frames the pass cannot read: say so, go on
        got = {"run": run_id, "error": f"{type(e).__name__}: {e}"}
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"version": VERSION, "mtime": os.path.getmtime(meta_path), "card": got}, f)
    return got


def short(c: Dict[str, Any]) -> Dict[str, Any]:
    """A card without its era-by-era readings, for the table."""
    out = {k: v for k, v in c.items() if k not in BT.SHADOW_KINDS}
    for kind in BT.SHADOW_KINDS:
        if kind in c:
            r = c[kind]["readings"]
            out[kind] = dict(c[kind]["summary"], coalescence=r["coalescence"],
                             effective_population=r["effective_population"])
    return out


def order(names: List[str]) -> List[str]:
    """The smallest worlds first: iterations times tokens."""
    def size(r: str) -> float:
        m = gol_store.load_meta(r)
        return iterations(m) * float((m.get("config") or {}).get("total_tokens") or 0)
    return sorted(names, key=lambda r: (size(r), r))


def write(cards: List[Dict[str, Any]]) -> None:
    with open(os.path.join(HERE, "bedau.json"), "w") as f:
        json.dump({"version": VERSION, "shadows": list(BT.SHADOW_KINDS), "replicates": BT.SHADOWS,
                   "worlds": [short(c) for c in cards]}, f, indent=0)


def write_reading(cards: List[Dict[str, Any]]) -> Dict[str, Any]:
    got = reading([short(c) for c in cards])
    with open(os.path.join(HERE, "bedau_reading.json"), "w") as f:
        json.dump(got, f, indent=1)
    return got


def rising_by_chance(eras: int, at_least: float, draws: int = 20000, seed: int = 0) -> float:
    """The chance that eras in random order show a rank correlation with time of `at_least` or more."""
    rng = np.random.default_rng(seed + eras)
    t = np.arange(eras)
    got = sum((spearman(t, rng.permutation(eras)) or 0.0) >= at_least for _ in range(draws))
    return got / draws


def reading(cards: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Read 15 December 2026, across every world read: by family and game, how far lines outlast each shadow
    (excess, early and late), whether that falls over a run (trend; Bedau's class 3 would not fall), how fast
    the real lines come to one ancestor against the shadow's, and whether the worlds where lines outlast the
    shadow most are those where other readings see evolution (lasting lines against chance, research/atlas/
    linecard.json; later brains against earlier ones, research/atlas/e83.json).
    """
    from standing import by_run, experiments_of_runs  # noqa: E402
    from gol_config import SimConfig
    lines, coins = by_run("research/atlas/linecard.json"), by_run("research/atlas/e83.json")
    experiments = experiments_of_runs()
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for c in cards:
        if "shuffled" not in c:
            continue
        cfg = SimConfig.from_dict(gol_store.load_meta(c["run"]).get("config") or {})
        groups.setdefault(f"{c['run'].split('-')[0]}, {cfg.contest if cfg.game else 'no game'}", []).append(c)
    chance: Dict[int, float] = {}
    out: Dict[str, Any] = {}
    for name, cs in sorted(groups.items(), key=lambda g: -len(g[1])):
        row: Dict[str, Any] = {"worlds": len(cs), "eras_median": float(np.median([len(c["eras"]) for c in cs]))}
        for kind in BT.SHADOW_KINDS:
            row[kind] = {k: stats.band([c[kind][k] for c in cs if c[kind][k] is not None])
                         for k in ("excess", "late_excess", "trend")}
            row[kind]["excess_above_0"] = sum((c[kind]["excess"] or 0) > 0 for c in cs)
        sh = [c["shuffled"] for c in cs]
        trended = [(len(c["eras"]), c["shuffled"]["trend"]) for c in cs if c["shuffled"]["trend"] is not None]
        for n, _ in trended:
            if n not in chance:
                chance[n] = rising_by_chance(n, 0.5)
        rising = sum(t >= 0.5 for _, t in trended)
        rng = np.random.default_rng(1)
        p = np.array([chance[n] for n, _ in trended])
        by_chance = (rng.random((20000, p.size)) < p).sum(axis=1) if p.size else np.zeros(1)
        row["trend_rising"] = {"of": len(trended), "above_0": sum(t > 0 for _, t in trended),
                               "at_least_0.5": rising,
                               "at_least_0.5_by_chance": round(float(p.sum()), 1),
                               "chance_of_as_many": round(float((by_chance >= rising).mean()), 3),
                               "experiments": dict(sorted(Counter(
                                   e for c in cs if (c["shuffled"]["trend"] or -1) >= 0.5
                                   for e in experiments.get(c["run"], [])).items()))}
        real = [s["coalescence"]["real"] for s in sh if s["coalescence"]["real"] is not None]
        shadow = [s["coalescence"]["shadow_median"] for s in sh if s["coalescence"]["shadow_median"] is not None]
        row["one_ancestor"] = {"worlds": len(real), "real_median": float(np.median(real)) if real else None,
                               "shadow_median": float(np.median(shadow)) if shadow else None}
        row["persistent_z_median"] = float(np.median([s["modes_z"]["persistent"] for s in sh
                                                      if s.get("modes_z") and s["modes_z"]["persistent"] is not None]))
        row["with"] = {}
        for other, table, get in (("lines", lines, lambda r: r.get("share_of_chance")),
                                  ("later coins", coins, lambda r: (r.get("last against middle") or {}).get("score"))):
            pairs = [(c["shuffled"]["excess"], get(table[c["run"]])) for c in cs
                     if c["run"] in table and get(table[c["run"]]) is not None]
            if len(pairs) >= 10:
                row["with"][other] = {"worlds": len(pairs),
                                      "rho": spearman([a for a, _ in pairs], [b for _, b in pairs])}
        out[name] = row
    return out


def main() -> None:
    from scorecard import runs
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--most", type=int, help="read at most this many worlds, the smallest first")
    ap.add_argument("--only", nargs="*", help="read these runs alone, and write no table")
    a = ap.parse_args()
    names = a.only or order([r for r in runs() if readable(r)])
    if a.most:
        names = names[:a.most]
    print(f"{len(names)} runs with every frame", flush=True)
    cards: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for k, c in enumerate(pool.map(cached, names, [a.again] * len(names))):
            cards.append(c)
            if a.only:
                print(json.dumps(short(c))[:900], flush=True)
            elif (k + 1) % 10 == 0:
                print(f"  {k + 1} of {len(names)}", flush=True)
                write(cards)
    if not a.only:
        write(cards)
        for name, row in write_reading(cards).items():
            sh = row["shuffled"]
            print(f"  {name}: {row['worlds']} worlds, excess {sh['excess']['mean']:+.3f}, late "
                  f"{sh['late_excess']['mean']:+.3f}, trend rising {row['trend_rising']}")
    print(f"{sum('luck' in c for c in cards)} read, {sum('skipped' in c for c in cards)} skipped, "
          f"{sum('error' in c for c in cards)} with errors")


if __name__ == "__main__":
    main()

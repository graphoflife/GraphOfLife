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
        the smallest worlds first
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "screen"))
sys.path.insert(0, os.path.join(ROOT, "research", "method"))

import numpy as np  # noqa: E402

import braintree as BT  # noqa: E402
import gol_store  # noqa: E402
from stats import spearman  # noqa: E402

MODES_KEYS = ("persistent", "change", "novelty", "new_share", "ecology")
CACHE = os.path.join(gol_store.BASE_DIR, ".pilots", "atlas", "bedau")
VERSION = 2


def iterations(meta: Dict[str, Any]) -> int:
    return int(meta.get("iteration") or 0)


def readable(run_id: str) -> bool:
    """A run whose every frame was kept: the tree needs them all."""
    meta = gol_store.load_meta(run_id)
    n = iterations(meta)
    return n > 0 and int(meta.get("frame_count") or 0) >= 2 * n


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
    print(f"{sum('luck' in c for c in cards)} read, {sum('skipped' in c for c in cards)} skipped, "
          f"{sum('error' in c for c in cards)} with errors")


if __name__ == "__main__":
    main()

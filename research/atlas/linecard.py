"""
The third card for every recorded world: how often the lines of descent that last were changed, against chance.

Step 2 of the plan of 10 December 2026 (research/plan-2026-12-10.md, Track A): Experiment 48's count
(research/long/e48_line.py) made for every run that kept every frame from the start and three worlds or more.
One pass over a run's frames, in order: every living agent carries how many copies (births and nodes won) and how
many changes of its brain its line went through, and the counts its own ancestor had at the last kept iteration.
What each living agent's line went through between two kept iterations is the difference, averaged over the living
(since 11 December 2026; before, the difference of the two averages, which went wrong where the living did not all
descend from those alive a step before). Beside it, from the whole population in the same stretch, the chance that a birth, and a node won, is changed (one chance for both before
11 December 2026, which favoured lines that breed more than they conquer where brains mix at birth; and, where
brains mutate in place, that a brain changes in a game): what a line would go through if no change were kept or
lost for what it does.

    share_of_chance     the line's changes over what chance gives it, averaged over the steps between kept worlds
                        after the first (the founders' random brains left out). Below 1: lines that last were
                        changed less than chance gives, so changes cost; near 1: changes neither help nor cost;
                        above 1: changed brains are favoured.
    changes, copies     a line's changes and copies a step, and the step in iterations
    only_nudge          the share of changes that redraw no table of weights (GraphOfLife.Brain._perturb)

Where brains are mixed at birth, a birth's change that the ids cannot tell from a mix counts as one change.
A run that counted its lines as it played (record_lines, since 11 December 2026) is read from its kept worlds
alone, with no frames: the engine's counts are the same as this pass's (tests/test_engine.py), and they start
at the first kept world rather than the first frame. Plays nothing.

    python3 research/atlas/linecard.py [--jobs 1] [--again]
        one file per run in GraphOfLifeRuns/.pilots/atlas/linecard/, the table in research/atlas/linecard.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "long"))
sys.path.insert(0, os.path.join(ROOT, "research", "screen"))

import numpy as np  # noqa: E402

import gol_store  # noqa: E402
import e48_line as LINE  # noqa: E402

MIN_KEPT = 3
CACHE = os.path.join(gol_store.BASE_DIR, ".pilots", "atlas", "linecard")
VERSION = 3


def step_of(run_id: str) -> int:
    """The spacing of a run's kept worlds, the step the line is read at."""
    at = [a for a in gol_store.archived(run_id) if a > 0]
    gaps = np.diff([0] + at)
    return int(np.median(gaps))


def summary(run: Dict[str, Any], every: int, config: Dict[str, Any]) -> Dict[str, Any]:
    whole = [s for s in LINE.steps(run) if s["to"] - s["from"] == every][1:]
    if not whole:
        return {}

    def mean(key: str) -> float:
        values = [s[key] for s in whole if s[key] is not None]
        return float(np.mean(values)) if values else float("nan")

    # A birth at the births' own rate and a node won at the nodes' own (since 11 December 2026; before, one rate
    # for all copies, which favoured lines that breed more than they conquer where brains mix at birth).
    split = all(s.get("chance_a_birth_changes") is not None for s in whole)
    birth = mean("chance_a_birth_changes") if split else mean("chance_a_copy_changes")
    if run["in_place"]:
        by_chance = mean("chance_a_brain_changes_in_place") * every + birth * mean("births")
    elif split and all(s.get("chance_a_conquest_changes") is not None for s in whole):
        by_chance = birth * mean("births") + mean("chance_a_conquest_changes") * mean("conquests")
    else:
        by_chance = mean("chance_a_copy_changes") * mean("copies")
    changed = mean("changes") + mean("either")
    return {"steps": len(whole), "every": every, "copies": mean("copies"), "births": mean("births"),
            "conquests": mean("conquests"), "changes": changed, "changes_by_chance": by_chance,
            "share_of_chance": changed / by_chance if by_chance > 0 else None,
            "chance_a_copy_changes": mean("chance_a_copy_changes"),
            **({"chance_a_birth_changes": birth} if split else {}),
            "only_nudge": (1 - float(config.get("mutation_sparsity") or 0)) ** (len(config["hidden_layers"]) + 1)}


def counted(run_id: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """
    The line read off a run's kept worlds, under record_lines: in the shape LINE.line gives, each kept world
    an era with what its living lines went through since the one before (own_*) and the world's counts.
    """
    from GraphOfLife import LINE_COUNTS, LINE_WHOLE
    eras = []
    for at in [a for a in gol_store.archived(run_id) if a > 0]:     # as the pass over the frames reads them
        kept = gol_store.kept_world(run_id, at)
        lines = np.asarray(kept["lines"], dtype=float).reshape(-1, 2 * len(LINE_COUNTS))
        own = (lines[:, :len(LINE_COUNTS)] - lines[:, len(LINE_COUNTS):]).mean(axis=0) if len(lines) else \
            np.zeros(len(LINE_COUNTS))
        era = {"at": at, **{"own_" + k: float(v) for k, v in zip(LINE_COUNTS, own)}, "own_either": 0.0,
               "whole": {k: int(v) for k, v in zip(LINE_WHOLE, kept["line_whole"])}}
        eras.append(era)
    return {"run": run_id, "mixing": bool(config.get("mix_at_birth")),
            "in_place": not config.get("mutate_on_replication"), "eras": eras, "counted": True}


def card(run_id: str) -> Dict[str, Any]:
    every = step_of(run_id)
    config = gol_store.load_meta(run_id)["config"]
    run = counted(run_id, config) if config.get("record_lines") else LINE.line(run_id, every)
    return {"run": run_id, "mixing": run["mixing"], "in_place": run["in_place"],
            **({"counted": True} if run.get("counted") else {}), **summary(run, every, config)}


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
    except Exception as e:  # frames missing or written by an older engine: say so, go on
        got = {"run": run_id, "error": f"{type(e).__name__}: {e}"}
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"version": VERSION, "mtime": os.path.getmtime(meta_path), "card": got}, f)
    return got


def runs() -> List[str]:
    base = gol_store.BASE_DIR
    out = []
    for name in sorted(os.listdir(base)):
        if name.startswith((".", "trial-")) or not os.path.exists(os.path.join(base, name, "meta.json")):
            continue
        meta = gol_store.load_meta(name)
        if meta.get("status") == "running" or len([a for a in gol_store.archived(name) if a > 0]) < MIN_KEPT:
            continue
        if meta.get("config", {}).get("record_lines"):
            out.append(name)                           # its kept worlds carry the counts: no frames needed
            continue
        frames = os.path.join(base, name, "frames")
        # Every frame from the first: as many frame files as the run says it wrote.
        if os.path.isdir(frames) and len(os.listdir(frames)) >= int(meta.get("frame_count") or 0) > 0:
            out.append(name)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--only", nargs="*", help="read these runs alone, and write no table")
    a = ap.parse_args()
    names = a.only or runs()
    print(f"{len(names)} runs with every frame and {MIN_KEPT} kept worlds or more", flush=True)
    cards = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for k, c in enumerate(pool.map(cached, names, [a.again] * len(names))):
            cards.append(c)
            if a.only or (k + 1) % 25 == 0:
                print(f"  {k + 1} of {len(names)}" + (f": {json.dumps(c)[:300]}" if a.only else ""), flush=True)
    if not a.only:
        with open(os.path.join(HERE, "linecard.json"), "w") as f:
            json.dump({"min_kept": MIN_KEPT, "worlds": cards}, f, indent=0)
    print(f"{sum('share_of_chance' in c for c in cards)} read, {sum('error' in c for c in cards)} with errors")


if __name__ == "__main__":
    main()

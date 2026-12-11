"""
Test 9 of did-evolution-happen.md, for every run with every frame: kin help kin.

Step 4 of the plan of 10 December 2026 (research/plan-2026-12-10.md, Track A 5), research/oee/checks/kin_flows.py
made for every run. Kin are two agents carrying one genotype (the same brain id). In two windows of WINDOW
iterations, one early (after the first tenth of the run) and one at its end:

    chance          of the tokens an agent stakes away from home, the share its neighbours' kin would get if it
                    staked on a neighbour drawn by its own count of kin among them: the kin share of neighbours,
                    weighted by what each staker staked away
    stakes          the kin share of the tokens staked on neighbours' nodes
    gifts           the same of those stakes that took nothing (the node stayed with another, so the tokens went to
                    its holder): gifts made in the game
    takeovers       the share of nodes taken whose agent was kin
    given           under allow_gifting, the kin share of the tokens given in the reproduction phase, and
                    given_chance beside it (the kin share of the givers' neighbours, weighted by what each gave)
    *_over_chance   a share over its chance: above 1, kin get more than their place gives them; for takeovers,
                    below 1 is kin spared

Read early and late, and the late reading over the early (`gifts_rise`): does helping kin grow? Plays nothing.

    python3 research/atlas/kin.py [--jobs 1] [--again] [--only RUN ...]
        one file per run in GraphOfLifeRuns/.pilots/atlas/kin/, the table in research/atlas/kin.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import book_data as D  # noqa: E402
import gol_store  # noqa: E402

WINDOW = 200
CACHE = os.path.join(gol_store.BASE_DIR, ".pilots", "atlas", "kin")
VERSION = 1


def window(run_id: str, t0: int, t1: int) -> Dict[str, Any]:
    staked = {"kin": 0.0, "all": 0.0}
    gifts = {"kin": 0.0, "all": 0.0}
    taken = {"kin": 0, "all": 0}
    given = {"kin": 0.0, "all": 0.0}
    chance_w, given_w = [], []
    for t in range(t0, t1):
        try:
            before, game = D.frame_at(run_id, t, 1), D.frame_at(run_id, t, 2)
        except Exception:
            continue
        if not before or not game or "decisions" not in game:
            continue
        brain = dict(zip(before["ids"], before["brain_ids"]))
        nbrs: Dict[int, List[int]] = defaultdict(list)
        for a, b in before.get("edges", []):
            nbrs[a].append(b)
            nbrs[b].append(a)
        for g, r, amount in before.get("decisions", {}).get("gifts", []) or []:
            around = nbrs.get(g, [])
            if around:
                given_w.append((sum(brain.get(v) == brain.get(g) for v in around) / len(around), amount))
            given["all"] += amount
            given["kin"] += amount * (brain.get(r) == brain.get(g))
        winners = {w["node"]: w["winner"] for w in game["decisions"].get("winners", [])}
        for a in game["decisions"].get("allocations", []):
            u, targets, alloc = a["agent"], a["targets"], a["alloc"]
            out = [(v, x) for v, x in zip(targets[1:], alloc[1:]) if x > 0]
            if not out or len(targets) < 2:
                continue
            bu = brain.get(u)
            chance_w.append((sum(brain.get(v) == bu for v in targets[1:]) / (len(targets) - 1),
                             sum(x for _, x in out)))
            for v, x in out:
                kin = brain.get(v) == bu
                staked["all"] += x
                staked["kin"] += x * kin
                if winners.get(v) == u:
                    taken["all"] += 1
                    taken["kin"] += kin
                else:
                    gifts["all"] += x
                    gifts["kin"] += x * kin

    def weighted(rows: List[Any]) -> Any:
        w = np.array([r[1] for r in rows], dtype=float)
        return float((np.array([r[0] for r in rows]) * w).sum() / w.sum()) if rows and w.sum() > 0 else None

    def share(d: Dict[str, float]) -> Any:
        return d["kin"] / d["all"] if d["all"] else None

    out: Dict[str, Any] = {"from": t0, "to": t1, "chance": weighted(chance_w), "stakes": share(staked),
                           "gifts": share(gifts), "takeovers": share(taken), "gift_tokens": gifts["all"],
                           "takeover_count": taken["all"]}
    if given["all"]:
        out["given"], out["given_chance"] = share(given), weighted(given_w)
    for key, base in (("stakes", "chance"), ("gifts", "chance"), ("takeovers", "chance"), ("given", "given_chance")):
        if out.get(key) is not None and out.get(base):
            out[key + "_over_chance"] = out[key] / out[base]
    return out


def card(run_id: str) -> Dict[str, Any]:
    meta = gol_store.load_meta(run_id)
    end = int(meta.get("iteration") or 0)
    if end < 4 * WINDOW // 2:
        return {"run": run_id, "skipped": "too short"}
    start = max(1, end // 10)
    early, late = window(run_id, start, min(end, start + WINDOW)), window(run_id, max(start, end - WINDOW), end)
    out: Dict[str, Any] = {"run": run_id, "early": early, "late": late}
    for key in ("stakes_over_chance", "gifts_over_chance", "takeovers_over_chance", "given_over_chance"):
        if late.get(key) is not None:
            out[key] = late[key]
    if late.get("gifts_over_chance") and early.get("gifts_over_chance"):
        out["gifts_rise"] = late["gifts_over_chance"] / early["gifts_over_chance"]
    return out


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
    """Every finished run that kept every frame from the start."""
    base = gol_store.BASE_DIR
    out = []
    for name in sorted(os.listdir(base)):
        if name.startswith((".", "trial-")) or not os.path.exists(os.path.join(base, name, "meta.json")):
            continue
        meta = gol_store.load_meta(name)
        if meta.get("status") == "running" or int(meta.get("config", {}).get("export_every", 1)) != 1:
            continue
        frames = os.path.join(base, name, "frames")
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
    print(f"{len(names)} runs with every frame", flush=True)
    cards = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for k, c in enumerate(pool.map(cached, names, [a.again] * len(names))):
            cards.append(c)
            if a.only or (k + 1) % 25 == 0:
                print(f"  {k + 1} of {len(names)}" + (f": {json.dumps(c)[:600]}" if a.only else ""), flush=True)
    if not a.only:
        with open(os.path.join(HERE, "kin.json"), "w") as f:
            json.dump({"window": WINDOW, "worlds": cards}, f, indent=0)
    got = [c for c in cards if c.get("gifts_over_chance") is not None]
    print(f"{len(got)} read, {sum('skipped' in c for c in cards)} skipped, {sum('error' in c for c in cards)} with "
          f"errors")


if __name__ == "__main__":
    main()

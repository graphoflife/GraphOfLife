"""
Experiment 87 read: do locks make changed genotypes win?

For every world of the plan, as far as it has played:

- change: the lasting lines' changes over the second half of the run against
  what chance gives them (gol_settle.reading at the last kept world), and the
  same era by era, to see whether it holds or fades;
- ecology, from the last kept world: how many genotypes live, the largest
  one's share of the agents, and the effective number of genotypes
  (exp of the Shannon entropy over agents, as MODES counts ecology but without
  its persistence filter);
- under locks: how many kinds of lock and key live, and what share of the
  links is open in each direction.

Then the thesis as written in book/experiments/E87.json: under the largest
stake, the ratio with locks above 1.1 in at least three of the four seeds and
above the same seed's without locks in at least three; under the lottery,
within 0.1 of the same seed's without locks in at least three.

    python3 research/locks/e87.py          # writes research/locks/e87.json
"""
import json
import math
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import gol_plan  # noqa: E402
import gol_settle  # noqa: E402
import gol_store as store  # noqa: E402
from GraphOfLife import opens  # noqa: E402

EVERY = 250


def _point(bits: str) -> float:
    """A lock's or key's point on the circle, in turns: the binary fraction 0.b1b2b3..."""
    return int(bits, 2) / (1 << len(bits)) if bits else 0.0


def _bunching(tags: List[str]) -> Any:
    """How bunched the agents' points are on the circle: the length of their mean direction, 1 all at one point,
    0 spread evenly round it."""
    if not tags:
        return None
    angles = 2 * math.pi * np.array([_point(t) for t in tags])
    return round(float(np.hypot(np.cos(angles).mean(), np.sin(angles).mean())), 3)


def _lead(locks: List[str], keys: List[str]) -> Any:
    """How far, in turns, the keys' mean direction stands ahead of the locks' (a key opens the half circle
    behind it, so a lead between 0 and a half opens the common locks)."""
    if not locks:
        return None
    def mean_angle(tags: List[str]) -> float:
        a = 2 * math.pi * np.array([_point(t) for t in tags])
        return math.atan2(np.sin(a).mean(), np.cos(a).mean())
    return round(((mean_angle(keys) - mean_angle(locks)) / (2 * math.pi)) % 1.0, 3)


def _ecology(blob: Dict[str, Any]) -> Dict[str, Any]:
    brains = [int(b) for b in blob["brain_ids"].tolist()]
    counts = Counter(brains)
    n = len(brains)
    entropy = -sum(c / n * math.log(c / n) for c in counts.values()) if n else 0.0
    out = {"agents": n, "genotypes": len(counts),
           "largest_share": round(max(counts.values()) / n, 3) if n else None,
           "effective_genotypes": round(math.exp(entropy), 1)}
    if "locks" in blob:
        locks, keys = [str(t) for t in blob["locks"].tolist()], [str(t) for t in blob["keys"].tolist()]
        edges = blob["edges"].tolist()
        open_ = sum(opens(keys[a], locks[b]) + opens(keys[b], locks[a]) for a, b in edges)
        out.update({"locks": len(set(locks)), "keys": len(set(keys)),
                    "open": round(open_ / (2 * len(edges)), 3) if edges else None,
                    "longest": max((max(len(l), len(k)) for l, k in zip(locks, keys)), default=0)})
        # Why links are open more than half the time (read 14 December 2026): the links whose two ends carry
        # the same lock and key (kin, mostly), how open those are and how open the rest; and the share of agents
        # whose key opens their own lock, which is how open a link between two of the same tags is.
        same = [(a, b) for a, b in edges if locks[a] == locks[b] and keys[a] == keys[b]]
        other = [(a, b) for a, b in edges if not (locks[a] == locks[b] and keys[a] == keys[b])]

        def share_open(links: List[Any]) -> Any:
            got = sum(opens(keys[a], locks[b]) + opens(keys[b], locks[a]) for a, b in links)
            return round(got / (2 * len(links)), 3) if links else None
        out.update({"same_tags": round(len(same) / len(edges), 3) if edges else None,
                    "open_same": share_open(same), "open_other": share_open(other),
                    "self_open": round(sum(opens(k, l) for l, k in zip(locks, keys)) / n, 3) if n else None,
                    "lock_bunching": _bunching(locks), "key_bunching": _bunching(keys),
                    "lead": _lead(locks, keys)})
    return out


def world(spec) -> Dict[str, Any]:
    run_id = spec.run_id
    row: Dict[str, Any] = {"run": run_id, "condition": spec.condition, "seed": spec.lab["seed"]}
    if not os.path.isdir(store.run_dir(run_id)):
        row["status"] = "not started"
        return row
    meta = store.load_meta(run_id)
    row.update(status=meta.get("status"), iteration=meta.get("iteration"))
    kept = [t for t in store.archived(run_id) if t % EVERY == 0]
    if not kept or kept[-1] < 2 * EVERY:
        return row
    at = kept[-1]
    in_place = not spec.config.get("mutate_on_replication", False)
    got = gol_settle.reading(run_id, at, EVERY, in_place)
    row["read_at"] = at
    row["ratio"] = round(got["changes"] / got["chance"], 3) if got["chance"] else None
    eras = []
    for t in kept[1:]:
        e = gol_settle.era(run_id, t, EVERY, in_place)
        eras.append(round(e["changes"] / e["chance"], 3) if e["chance"] else None)
    row["eras"] = eras
    row["ecology"] = _ecology(store.load_archive(run_id, at))
    return row


def verdict(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by = {(r["condition"], r["seed"]): r.get("ratio") for r in rows}
    seeds = sorted({r["seed"] for r in rows})

    def pairs(game: str):
        out = []
        for s in seeds:
            off, on = by.get((f"{game}, no locks", s)), by.get((f"{game}, locks", s))
            if off is not None and on is not None:
                out.append((s, off, on))
        return out

    largest, lottery = pairs("largest stake"), pairs("lottery")
    out: Dict[str, Any] = {
        "largest_pairs": len(largest), "lottery_pairs": len(lottery),
        "largest_on_above_1_1": sum(on > 1.1 for _, _, on in largest),
        "largest_on_above_off": sum(on > off for _, off, on in largest),
        "lottery_within_0_1": sum(abs(on - off) <= 0.1 for _, off, on in lottery),
    }
    if len(largest) == 4 and len(lottery) == 4:
        holds = (out["largest_on_above_1_1"] >= 3 and out["largest_on_above_off"] >= 3
                 and out["lottery_within_0_1"] >= 3)
        out["thesis"] = "confirmed" if holds else "refuted"
    else:
        out["thesis"] = "not yet: worlds still playing"
    return out


def main() -> None:
    with gol_plan.reading():
        specs = gol_plan.experiment_runs("E87")
    rows = [world(s) for s in specs]
    for r in rows:
        eco = r.get("ecology") or {}
        print(f"{r['condition']:28s} s{r['seed']}  {str(r.get('status')):9s} {str(r.get('iteration')):>5s}  "
              f"ratio {r.get('ratio')}  largest {eco.get('largest_share')}  eff {eco.get('effective_genotypes')}"
              + (f"  locks {eco['locks']} keys {eco['keys']} open {eco['open']} same tags {eco['same_tags']} "
                 f"open same {eco['open_same']} other {eco['open_other']} self {eco['self_open']} "
                 f"bunched {eco['lock_bunching']}/{eco['key_bunching']} lead {eco['lead']}"
                 if "locks" in eco else ""))
    v = verdict(rows)
    print(v)
    with open(os.path.join(HERE, "e87.json"), "w") as f:
        json.dump({"worlds": rows, "verdict": v}, f, indent=1)


if __name__ == "__main__":
    main()

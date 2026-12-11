"""Experiment 85: rules that remember among the grammar's rules. Reads the ecologies' results; plays nothing.

For every deal, as Experiment 84's are read (research/strategies/e84.py): each rule's end share of the agents and
each part's choices' shares. A world's share of the rules that remember (gol_strategies.MEMORY) is the mean of its
two deals; a deal that died counts as nought. The thesis (book/experiments/E85.json): that share is above one half
in at least 9 of the 12 worlds; it fails if it is below one half in 4 or more.

    python3 research/strategies/e85.py      prints the table and writes research/strategies/e85.json
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import e84  # noqa: E402
from e84 import S, gol_plan, gol_store  # noqa: E402


def same_order(deals: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Whether the grammar's rules end as in Experiment 84's deal of the same world and seed: is that deal's leading
    rule also the leader here, and what share does it hold here. (Most rules end with nothing in both, so a rank
    correlation of all hundred would mostly compare zeros.)
    """
    path = os.path.join(HERE, "e84.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        before = {(e84_world(d), d["seed"]): d for d in json.load(f)["deals"] if not d.get("missing")}
    rows = []
    for d in deals:
        other = before.get((e84_world(d), d["seed"])) if not d.get("missing") else None
        if other is None:
            continue
        rows.append({"world": e84_world(d), "seed": d["seed"], "leader_before": other["lead"],
                     "leader_here": d["lead"], "its_share_here": d["shares"].get(other["lead"], 0.0)})
    return {"pairs": len(rows), "same_leader": sum(r["leader_before"] == r["leader_here"] for r in rows),
            "leader_before_holds_here_median": float(np.median([r["its_share_here"] for r in rows])) if rows else None,
            "each": rows}


def e84_world(d: Dict[str, Any]) -> str:
    """The world a deal was dealt in, read from its trial's settings."""
    return json.load(open(os.path.join(gol_store.run_dir(d["run"]), "result.json")))["trial"]["run"]


def main() -> None:
    memory = set(S.MEMORY)
    worlds: Dict[str, Any] = {}
    deals = []
    for found in gol_plan.trials_of("E85"):
        d = e84.deal(gol_plan.trial_id_for(found["trial"]))
        d["seed"] = found["trial"]["seed"]
        if not d.get("missing"):
            d["remember"] = sum(s for n, s in d["shares"].items() if n in memory)
        deals.append(d)
        worlds.setdefault(found["set"], []).append(d)
    table = {}
    for label, ds in worlds.items():
        done = [d for d in ds if not d.get("missing")]
        table[label] = {"deals": len(done),
                        "remember": float(np.mean([d["remember"] for d in done])) if done else None,
                        "stake": {x: float(np.mean([d["parts"]["stake"].get(x, 0.0) for d in done]))
                                  for x in S.PARTS["stake"] + S.MEMORY_STAKES} if done else None,
                        "leads": [(d["lead"], d["lead_share"]) for d in done]}
    shares = [w["remember"] for w in table.values() if w["remember"] is not None]
    above, below = sum(s > 0.5 for s in shares), sum(s < 0.5 for s in shares)
    verdict = ("confirmed" if above >= 9 else "refuted" if below >= 4 else "undecided") if len(shares) == 12 \
        else "not all played"
    out = {"worlds": table, "deals": deals, "explained": e84.explained(deals), "pooled": e84.pooled(deals),
           "remember_pooled": float(np.mean([d["remember"] for d in deals if not d.get("missing")])),
           "same_order": same_order(deals),
           "thesis": {"above_half": above, "below_half": below, "verdict": verdict}}
    with open(os.path.join(HERE, "e85.json"), "w") as f:
        json.dump(out, f, indent=1)
    for label, w in table.items():
        print(f"{label[:40]:40s} deals {w['deals']}  remember {w['remember']}  leads {w['leads']}")
    print("explained", {k: round(v, 3) for k, v in out["explained"].items()})
    print(out["thesis"])


if __name__ == "__main__":
    main()

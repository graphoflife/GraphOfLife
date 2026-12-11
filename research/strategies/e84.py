"""Experiment 84: a hundred rules in one world. Reads the ecologies' results; plays nothing.

For every deal (an ecology trial's result.json): the share of the agents each rule holds at the end, and from
it each part's choices' shares (gol_strategies.PARTS). A world's share of a choice is the mean of its two deals; a
deal that died counts as nought. The thesis (book/experiments/E84.json): the rules whose breeding is 'least' hold
more than one half in at least 9 of the 12 worlds; it fails if they hold less in 4 or more.

Beside it: how much of the spread of the rules' end shares each part explains (the share of the variance between
the rules' end shares, pooled over the deals, that the means of each part's choices account for), the leading rule
of each deal, and the share it holds.

    python3 research/strategies/e84.py      prints the table and writes research/strategies/e84.json
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import gol_plan  # noqa: E402
import gol_store  # noqa: E402
import gol_strategies as S  # noqa: E402

#: Each rule's choices, for the grammar's rules and the rules that remember (Experiment 85 reads them too).
CHOICE = {S.grammar_name(c): c for c in S.grammar_choices()
          + S.grammar_choices(seed=S.MEMORY_SEED, parts=S.MEMORY_PARTS)}


def deal(run_id: str) -> Dict[str, Any]:
    path = os.path.join(gol_store.run_dir(run_id), "result.json")
    if not os.path.exists(path):
        return {"run": run_id, "missing": True}
    with open(path) as f:
        got = json.load(f)["result"]
    names, end = got["strategies"], got["series"][-1]
    total = sum(end["agents"])
    shares = {n: (a / total if total else 0.0) for n, a in zip(names, end["agents"])}
    parts = {part: {x: sum(s for n, s in shares.items() if CHOICE[n][part] == x)
                    for x in dict.fromkeys(CHOICE[n][part] for n in shares)}
             for part in S.PARTS}
    lead = max(shares, key=shares.get)
    return {"run": run_id, "t": end["t"], "agents": total, "links": end["links"], "shares": shares,
            "parts": parts, "lead": lead, "lead_share": shares[lead],
            "rules_left": sum(a > 0 for a in end["agents"])}


def explained(deals: List[Dict[str, Any]]) -> Dict[str, float]:
    """For each part, the share of the variance of the rules' end shares its choices' means account for."""
    rows = [(CHOICE[n], s) for d in deals if not d.get("missing") for n, s in d["shares"].items()]
    y = np.array([s for _, s in rows])
    out = {}
    for part in S.PARTS:
        means = {}
        for c, s in rows:
            means.setdefault(c[part], []).append(s)
        fitted = np.array([np.mean(means[c[part]]) for c, _ in rows])
        out[part] = float(((fitted - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum()) if y.var() > 0 else 0.0
    return out


def pooled(deals: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Over every deal: each choice's mean end share of the agents beside the share of the rules dealt that make it
    (what it would hold if no choice mattered), how many deals ended early with one rule left, how many one rule
    took whole or held above a half, and which rules led most often.
    """
    done = [d for d in deals if not d.get("missing")]
    names = list(done[0]["shares"]) if done else []
    choices = {}
    for part in S.PARTS:
        dealt = {}
        for n in names:
            dealt[CHOICE[n][part]] = dealt.get(CHOICE[n][part], 0) + 1
        choices[part] = {x: {"share": float(np.mean([d["parts"][part].get(x, 0.0) for d in done])),
                             "dealt": k / len(names)} for x, k in dealt.items()}
    leads: Dict[str, int] = {}
    for d in done:
        leads[d["lead"]] = leads.get(d["lead"], 0) + 1
    return {"deals": len(done), "choices": choices,
            "one_rule_left": sum(d["rules_left"] == 1 for d in done),
            "ended_early": sum(d["t"] < 500 for d in done),
            "taken_whole": sum(d["lead_share"] >= 0.999 for d in done),
            "lead_above_half": sum(d["lead_share"] > 0.5 for d in done),
            "lead_share_median": float(np.median([d["lead_share"] for d in done])),
            "leads": sorted(leads.items(), key=lambda kv: -kv[1])[:6]}


def main() -> None:
    worlds: Dict[str, Any] = {}
    deals = []
    for found in gol_plan.trials_of("E84"):
        trial = found["trial"]
        d = deal(gol_plan.trial_id_for(trial))
        d["seed"] = trial["seed"]
        deals.append(d)
        worlds.setdefault(found["set"], []).append(d)
    table = {}
    for label, ds in worlds.items():
        done = [d for d in ds if not d.get("missing")]
        table[label] = {"deals": len(done),
                        "least": float(np.mean([d["parts"]["breed"]["least"] for d in done])) if done else None,
                        "breed": {x: float(np.mean([d["parts"]["breed"][x] for d in done])) if done else None
                                  for x in S.PARTS["breed"]},
                        "stake": {x: float(np.mean([d["parts"]["stake"][x] for d in done])) if done else None
                                  for x in S.PARTS["stake"]},
                        "leads": [(d["lead"], d["lead_share"]) for d in done]}
    least = [w["least"] for w in table.values() if w["least"] is not None]
    above, below = sum(s > 0.5 for s in least), sum(s < 0.5 for s in least)
    verdict = ("confirmed" if above >= 9 else "refuted" if below >= 4 else "undecided") if len(least) == 12 \
        else "not all played"
    out = {"worlds": table, "deals": deals, "explained": explained(deals), "pooled": pooled(deals),
           "thesis": {"above_half": above, "below_half": below, "verdict": verdict}}
    with open(os.path.join(HERE, "e84.json"), "w") as f:
        json.dump(out, f, indent=1)
    for label, w in table.items():
        print(f"{label[:40]:40s} deals {w['deals']}  least {w['least']}  leads {w['leads']}")
    print("explained", {k: round(v, 3) for k, v in out["explained"].items()})
    print(out["thesis"])


if __name__ == "__main__":
    main()

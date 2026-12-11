"""
Every recorded world in one table, and the worlds at the ends of each reading.

Joins the cards of research/atlas (scorecard.json from the statistics, keptcard.json from the kept worlds,
linecard.json from the frames, and the evolution tests' expressed.json, messages.json, kinds.json, roles.json and
kin.json) by run, names each run's experiment and condition, and lists for every reading the
ten worlds with the highest value and the ten with the lowest. A reading is listed only over the worlds that have
it; worlds that died are listed for the readings they have, with their fate beside them. Plays nothing.

    python3 research/atlas/outliers.py            writes research/atlas/outliers.json and prints the ends
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import gol_plan  # noqa: E402

ENDS = 10
READINGS = {
    "scorecard": ["agents", "agents_cv", "links", "gini", "genotypes", "births", "culled", "starved", "dimension",
                  "change_agents", "change_links", "change_gini", "change_genotypes", "change_dimension"],
    "keptcard": ["median_age", "alike", "commonest", "agents_from_before", "brains_from_before", "half_life",
                 "held_first_last", "exponent"],
    "linecard": ["share_of_chance", "changes", "copies"],
    # The evolution tests of did-evolution-happen.md never run before (Track A 5), each a card of its own.
    "expressed": ["ratio", "spread_ratio", "single_ratio"],
    "messages": ["heed", "heed_founders", "listen_gain", "speak_gain", "listen_rises"],
    "kinds": ["novelty", "late_novelty", "spread", "from_founders"],
    "roles": ["roles_over_chance"],
    "kin": ["stakes_over_chance", "gifts_over_chance", "takeovers_over_chance", "given_over_chance", "gifts_rise"],
    "room": ["exploitability", "shrinks", "first", "last"],
}


def experiments_of() -> Dict[str, Dict[str, str]]:
    """Every run id the experiments plan, with its experiment and condition."""
    out: Dict[str, Dict[str, str]] = {}
    for name in gol_plan.experiments():
        try:
            specs = gol_plan.experiment_runs(name)
        except Exception:  # an experiment whose plan no longer reads: its runs stay unnamed
            continue
        for spec in specs:
            out.setdefault(spec.run_id, {"experiment": name, "condition": spec.condition})
    return out


def load(card: str) -> Dict[str, Dict[str, Any]]:
    path = os.path.join(HERE, f"{card}.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {c["run"]: c for c in json.load(f)["worlds"]}


def main() -> None:
    named = experiments_of()
    cards = {card: load(card) for card in READINGS}
    runs = sorted(set().union(*(set(c) for c in cards.values())))
    table: List[Dict[str, Any]] = []
    for run in runs:
        row: Dict[str, Any] = {"run": run, **named.get(run, {"experiment": None, "condition": None})}
        score = cards["scorecard"].get(run, {})
        row["fate"], row["played"], row["tokens"] = score.get("fate"), score.get("played"), score.get("tokens")
        for card, keys in READINGS.items():
            got = cards[card].get(run, {})
            for k in keys:
                if got.get(k) is not None:
                    row[k] = got[k]
        table.append(row)
    ends = {}
    for keys in READINGS.values():
        for k in keys:
            have = sorted((r for r in table if isinstance(r.get(k), (int, float))), key=lambda r: r[k])
            pick = lambda rs: [{"run": r["run"], "experiment": r["experiment"], "condition": r["condition"],  # noqa
                                "fate": r["fate"], "value": r[k]} for r in rs]
            ends[k] = {"worlds": len(have), "lowest": pick(have[:ENDS]), "highest": pick(have[::-1][:ENDS])}
    with open(os.path.join(HERE, "outliers.json"), "w") as f:
        json.dump({"ends": ends, "table": table}, f, indent=0)
    for k, e in ends.items():
        hi = ", ".join(f"{w['experiment'] or '?'}:{w['run'][-12:]} {w['value']:.3g}" for w in e["highest"][:3])
        lo = ", ".join(f"{w['experiment'] or '?'}:{w['run'][-12:]} {w['value']:.3g}" for w in e["lowest"][:3])
        print(f"{k:20s} ({e['worlds']:3d})  highest {hi}\n{'':26s}lowest  {lo}")


if __name__ == "__main__":
    main()

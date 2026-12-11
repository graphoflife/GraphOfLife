"""
Round 4 (Experiment 86) read over the worlds finished so far, as its thesis says.

- The coins: each world that lived to iteration 1,000 played its brains of
  1,000 against those of 750 and of 500, one coin a pair (gol_readout). Pooled
  over the worlds, each coin one value: the mean, and a band of two standard
  errors either side.
- The lines of iterations 500 to 1,000 against chance (gol_settle.reading at
  1,000, read before any world could end itself): the median ratio.
- Size: the rank correlation of each reading with the world's tokens, and its
  band (two standard errors from 2,000 resamplings of the worlds, seed 86).
- The audit: every world whose number is a multiple of 10 plays to 3,000.
  For each that got there: where the rule would have ended it, and whether
  its lines then changed faster than chance between that point and 3,000.
- Where each world ended and why (meta status), and the ten highest worlds
  by the sum of their two readings (coin of 1,000 against 750, line ratio),
  the ones Track E 5 plays again.

The thesis holds if 1,000 against 750 has a band that includes 0.5 or lies
below it, the median line ratio is at most 1, and neither reading rises with
tokens (a band that includes 0 or lies below it).

    python3 research/round4/read.py        # writes research/round4/read.json
"""
import json
import os
import statistics
import sys
from typing import Any, Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import gol_plan  # noqa: E402
import gol_readout  # noqa: E402
import gol_screen  # noqa: E402
import gol_settle  # noqa: E402
import gol_store as store  # noqa: E402

NAME = "E86"
EVERY = 250
END = 1000
AUDIT_END = 3000


def pooled(values: List[float]) -> Optional[Dict[str, Any]]:
    if not values:
        return None
    mean = statistics.mean(values)
    half = 2 * statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else 0.5
    return {"n": len(values), "score": round(mean, 3), "low": round(mean - half, 3), "high": round(mean + half, 3)}


def rank_correlation(xs: List[float], ys: List[float]) -> Optional[Dict[str, Any]]:
    """Spearman's rank correlation and a band of two bootstrap standard errors."""
    if len(xs) < 4:
        return None
    x, y = np.asarray(xs, float), np.asarray(ys, float)

    def rho(a, b):
        ra, rb = a.argsort().argsort(), b.argsort().argsort()
        if ra.std() == 0 or rb.std() == 0:
            return 0.0
        return float(np.corrcoef(ra, rb)[0, 1])

    r = rho(x, y)
    rng = np.random.RandomState(86)
    boots = [rho(x[i], y[i]) for i in (rng.randint(len(x), size=len(x)) for _ in range(2000))]
    se = float(np.std(boots))
    return {"n": len(xs), "rho": round(r, 3), "low": round(r - 2 * se, 3), "high": round(r + 2 * se, 3)}


def audit(run_id: str, after: int, in_place: bool) -> Optional[Dict[str, Any]]:
    """Where the settle rule would have ended an audit world, and what its lines did after that."""
    kept = store.archived(run_id)
    if AUDIT_END not in kept:
        return None
    stop = next((t for t in range(after, AUDIT_END + 1, EVERY)
                 if t in kept and gol_settle.settled(run_id, t, after, EVERY, in_place)), None)
    out: Dict[str, Any] = {"would_stop_at": stop}
    if stop is not None and stop < AUDIT_END:
        eras = [gol_settle.era(run_id, t, EVERY, in_place) for t in range(stop + EVERY, AUDIT_END + 1, EVERY)]
        changes, chance = sum(e["changes"] for e in eras), sum(e["chance"] for e in eras)
        out["after"] = round(changes / chance, 3) if chance else None
        out["stopped_too_early"] = bool(chance and changes > chance)
    return out


def main() -> None:
    with gol_plan.reading():
        specs = gol_plan.experiment_runs(NAME)
        screen = gol_plan.read_plan(NAME)["screen"]
    checks = gol_readout.summary(NAME)
    worlds: List[Dict[str, Any]] = []
    for spec in specs:
        if not os.path.isdir(store.run_dir(spec.run_id)):
            continue
        meta = store.load_meta(spec.run_id)
        number = int(spec.condition.split()[-1])
        row: Dict[str, Any] = {"world": number, "run": spec.run_id, "tokens": int(spec.config["total_tokens"]),
                               "status": meta.get("status"), "iteration": meta.get("iteration")}
        coins = {r["against"]: r["score"] for r in checks.get(spec.run_id, []) if r["era"] == END}
        row["coin_750"], row["coin_500"] = coins.get(END - 250), coins.get(END - 500)
        in_place = not spec.config.get("mutate_on_replication", False)
        if END in store.archived(spec.run_id) and END - 500 in store.archived(spec.run_id):
            got = gol_settle.reading(spec.run_id, END, EVERY, in_place)
            row["lines"] = round(got["changes"] / got["chance"], 3) if got["chance"] else None
        if screen.get("settle") and gol_screen.settles(screen, number) is None:      # an audit world
            row["audit"] = audit(spec.run_id, screen["settle"]["after"], in_place)
        worlds.append(row)

    finished = [w for w in worlds if w["status"] not in ("running", "stopped", "idle", None)]
    lived = [w for w in worlds if w.get("coin_750") is not None or w.get("lines") is not None]
    c750 = [w["coin_750"] for w in worlds if w.get("coin_750") is not None]
    c500 = [w["coin_500"] for w in worlds if w.get("coin_500") is not None]
    lines = [w["lines"] for w in worlds if w.get("lines") is not None]
    out: Dict[str, Any] = {
        "worlds_started": len(worlds), "worlds_finished": len(finished), "worlds_read": len(lived),
        "ended": {s: sum(w["status"] == s for w in worlds) for s in sorted({str(w["status"]) for w in worlds})},
        "coins_1000_750": pooled(c750), "coins_1000_500": pooled(c500),
        "lines_median": round(statistics.median(lines), 3) if lines else None, "lines_n": len(lines),
        "size_coin_750": rank_correlation([w["tokens"] for w in worlds if w.get("coin_750") is not None], c750),
        "size_lines": rank_correlation([w["tokens"] for w in worlds if w.get("lines") is not None], lines),
    }
    audits = [w["audit"] for w in worlds if w.get("audit")]
    out["audit"] = {"played_to_3000": len(audits),
                    "would_stop": sum(a["would_stop_at"] is not None for a in audits),
                    "stopped_too_early": sum(bool(a.get("stopped_too_early")) for a in audits)}
    both = [w for w in worlds if w.get("coin_750") is not None and w.get("lines") is not None]
    out["highest"] = [{"world": w["world"], "run": w["run"], "coin_750": w["coin_750"], "lines": w["lines"]}
                      for w in sorted(both, key=lambda w: -(w["coin_750"] + w["lines"]))[:10]]
    if len(lived) < 100:
        out["thesis"] = f"not read yet: {len(lived)} worlds read, the thesis is read first at 100"
    else:
        fails = [(out["coins_1000_750"]["low"] > 0.5, "the brains of 1,000 beat those of 750"),
                 (out["lines_median"] > 1, "the median line ratio is above 1"),
                 (bool(out["size_coin_750"] and out["size_coin_750"]["low"] > 0), "the coins rise with tokens"),
                 (bool(out["size_lines"] and out["size_lines"]["low"] > 0), "the line ratios rise with tokens")]
        why = [text for bad, text in fails if bad]
        out["thesis"] = "refuted: " + "; ".join(why) if why else "holds"
    print(json.dumps({k: v for k, v in out.items() if k != "highest"}, indent=1))
    with open(os.path.join(HERE, "read.json"), "w") as f:
        json.dump({"summary": out, "worlds": worlds}, f, indent=1)


if __name__ == "__main__":
    main()

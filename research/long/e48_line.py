"""Experiment 48: how many copies and changes the surviving lines went through, counted from the frames.

research/long/e48.py infers from the weights that the lines of descent that last went through fewer mutations
than chance gives. Here that is counted. The frames up to the stop of 23 November 2026 were deleted, so the count
starts at the first frame a run still has, and every agent alive there starts at nought.

One pass over a run's frames, in order. Every living agent carries four counts for its brain's line since the
start of the pass:

  copies     how often the brain was copied on the way: at a birth (`births`) or when a node was won (`conquests`)
  changes    how often its genotype changed: a mutation, where the frame tells one for sure
  mixes      births at which the child's brain was mixed (worlds that mix at birth)
  either     changes at a birth that the ids cannot tell from a mix or a mutation (worlds that mix at birth)

as research/screen/braintree.py reads a frame: a newborn copies its paying parent; a node won by another takes a
copy of the winner's brain as it was before the game; a brain whose id changed has mutated. At every kept
iteration the counts are averaged over the living. The living share nearly all of their ancestry, so the
difference between two such averages is what the line of descent went through in between.

Beside it, for the whole population in the same stretch: how many copies were made, and how many of them changed.
That is the chance a copy has of being changed; the lines that last can be set against it. Where brains mutate in
place, the same for every brain and game.

    python3 research/long/e48_line.py CONDITION     one run ("s4003", "s4002" or "s4008"); writes e48_line_<it>.json
    python3 research/long/e48_line.py               gathers the three files into e48_line.json and prints the table
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "screen"))
import gol_plan                                                          # noqa: E402
import gol_store as store                                                # noqa: E402
import braintree as BT                                                   # noqa: E402

EVERY, END = 2500, 100000
COUNTS = ("births", "conquests", "changes", "mixes", "either")
# Each agent also carries the counts its own ancestor had at the last kept iteration; they are copied with the line
# and never added to, so a step can be read along every living agent's own line (no shared ancestry assumed).
CARRIED = COUNTS + tuple("base_" + k for k in COUNTS)


def first_frame(run_id):
    """The first frame the run still has; a reproduction frame, so that a whole iteration follows."""
    have = sorted(int(name.split("_")[1].split(".")[0]) for name in os.listdir(os.path.join(store.run_dir(run_id),
                                                                                                "frames")))
    first = have[0] + have[0] % 2
    if have[-1] - have[0] + 1 != len(have):
        raise ValueError(f"{run_id}: frames missing between {have[0]} and {have[-1]}")
    return first, have[-1]


def place(ids, query, what):
    at = np.searchsorted(ids, query)
    if query.size and not np.array_equal(ids[np.minimum(at, ids.size - 1)], query):
        raise ValueError(f"{what}: agents the world does not hold")
    return at


def line(run_id, every=EVERY):
    cfg = BT.config_of(run_id)
    mixing = bool(cfg.mix_at_birth)
    first, last = first_frame(run_id)
    frame = BT.lean_frame(run_id, first, False)
    ids = np.asarray(frame["ids"], np.int64)
    geno = np.asarray(frame["brain_ids"], np.int64)
    c = {k: np.zeros(ids.size, np.int64) for k in CARRIED}
    whole = {k: 0 for k in ("copies", "copies_changed", "brain_games", "brain_games_changed", "agent_iterations",
                            "birth_copies", "birth_copies_changed")}
    out = {"run": run_id, "from": first // 2, "mixing": mixing, "in_place": not cfg.mutate_on_replication,
           "mutation_probability": float(cfg.mutation_probability), "eras": []}

    def snapshot(at):
        out["eras"].append({"at": at, "agents": int(ids.size),
                            **{k: float(c[k].mean()) for k in COUNTS},
                            **{"own_" + k: float((c[k] - c["base_" + k]).mean()) for k in COUNTS},
                            "copies_least": int((c["births"] + c["conquests"]).min()),
                            "copies_most": int((c["births"] + c["conquests"]).max()),
                            "whole": dict(whole)})
        for k in COUNTS:
            c["base_" + k] = c[k].copy()

    for f in range(first + 1, last + 1):
        frame = BT.lean_frame(run_id, f, False)
        now = np.asarray(frame["ids"], np.int64)
        g = np.asarray(frame["brain_ids"], np.int64)
        if f % 2 == 0:                                                   # reproduction
            if f // 2 % every == 0:
                snapshot(f // 2)                                         # the world as iteration f // 2 finds it
            births = frame["decisions"]["births"]
            parent = np.array([b["agent"] for b in births], np.int64)
            child = np.array([b["child"] for b in births], np.int64)
            pp = place(ids, parent, f"frame {f} births")
            q = np.searchsorted(ids, now)
            carried = ids[np.minimum(q, ids.size - 1)] == now
            kq = np.searchsorted(child, now) if child.size else np.zeros(now.size, np.int64)
            newborn = ~carried & (child[np.minimum(kq, max(child.size - 1, 0))] == now if child.size
                                  else np.zeros(now.size, bool))
            src = np.where(carried, np.minimum(q, ids.size - 1), 0)
            par = pp[np.minimum(kq, max(child.size - 1, 0))] if child.size else np.zeros(now.size, np.int64)
            new = {k: np.where(carried, c[k][src], 0) for k in CARRIED}
            for k in CARRIED:
                new[k][newborn] = c[k][par[newborn]]
            new["births"][newborn] += 1
            pg = np.asarray(frame["parent_brain_ids"], np.int64)
            paying = geno[par]
            kept = g == paying
            one = newborn & ~kept & (pg == paying)
            hidden = newborn & ~kept & ~one & (pg == g - 1)
            odd = newborn & ~kept & ~one & ~hidden
            if mixing:
                new["either"][one | odd] += 1
                new["mixes"][hidden] += 1
                new["changes"][hidden] += 1
            else:
                new["changes"][one | hidden | odd] += 1
            whole["copies"] += int(newborn.sum())
            whole["copies_changed"] += int((newborn & ~kept).sum())
            whole["birth_copies"] += int(newborn.sum())
            whole["birth_copies_changed"] += int((newborn & ~kept).sum())
            whole["agent_iterations"] += int(ids.size)
            ids, geno, c = now, g, new
        else:                                                            # the game
            won = frame["decisions"]["winners"]
            node = np.array([w["node"] for w in won], np.int64)
            winner = np.array([w["winner"] for w in won], np.int64)
            taken = node != winner
            pn = place(ids, node[taken], f"frame {f} nodes won")
            pw = place(ids, winner[taken], f"frame {f} winners")
            new = {k: c[k].copy() for k in CARRIED}
            for k in CARRIED:
                new[k][pn] = c[k][pw]
            new["conquests"][pn] += 1
            expected = geno.copy()
            expected[pn] = geno[pw]
            q = place(ids, now, f"frame {f} survivors")
            changed = g != expected[q]
            new["changes"][q[changed]] += 1
            conquered = np.zeros(ids.size, bool)
            conquered[pn] = True
            whole["copies"] += int(conquered[q].sum())
            whole["copies_changed"] += int((conquered[q] & changed).sum())
            whole["brain_games"] += int((~conquered[q]).sum())
            whole["brain_games_changed"] += int((~conquered[q] & changed).sum())
            ids, geno, c = now, g, {k: new[k][q] for k in CARRIED}
    snapshot((last + 1) // 2)
    return out


def steps(run):
    """What the line went through between two kept iterations, and the whole population's chance beside it."""
    out = []
    for a, b in zip(run["eras"], run["eras"][1:]):
        # Along each living agent's own line where the pass carried it; else (files written before 11 December
        # 2026) the difference of the two averages, which assumes the living at b descend from all living at a.
        d = ({k: b["own_" + k] for k in COUNTS} if "own_births" in b else {k: b[k] - a[k] for k in COUNTS})
        w = {k: b["whole"][k] - a["whole"][k] for k in b["whole"]}
        # Births and nodes won apart, where the counts have them (since 11 December 2026): where brains mix at
        # birth, a birth is changed far more often than a node won, and one rate for both favours a line that
        # breeds more than it conquers.
        split = {}
        if "birth_copies" in w:
            won, won_changed = w["copies"] - w["birth_copies"], w["copies_changed"] - w["birth_copies_changed"]
            split = {"chance_a_birth_changes": (w["birth_copies_changed"] / w["birth_copies"]
                                                if w["birth_copies"] else None),
                     "chance_a_conquest_changes": won_changed / won if won else None}
        out.append({"from": a["at"], "to": b["at"], "copies": d["births"] + d["conquests"], **d, **split,
                    "chance_a_copy_changes": w["copies_changed"] / w["copies"] if w["copies"] else None,
                    "chance_a_brain_changes_in_place": (w["brain_games_changed"] / w["brain_games"]
                                                        if w["brain_games"] else None)})
    return out


if __name__ == "__main__":
    specs = {spec.condition.split()[0]: spec for spec in gol_plan.experiment_runs("E48")}
    if len(sys.argv) > 1:
        name = sys.argv[1]
        got = line(specs[name].run_id)
        got["steps"] = steps(got)
        with open(os.path.join(HERE, f"e48_line_{name}.json"), "w") as f:
            json.dump(got, f, indent=1)
        print(f"{name}: read from iteration {got['from']:,}")
    else:
        out = {}
        with open(os.path.join(HERE, "e48.json")) as f:
            weights = json.load(f)
        for name in specs:
            with open(os.path.join(HERE, f"e48_line_{name}.json")) as f:
                run = out[name] = json.load(f)
            whole = [s for s in run["steps"] if s["to"] - s["from"] == EVERY]
            mean = lambda key: float(np.mean([s[key] for s in whole if s[key] is not None]))   # noqa: E731
            # What chance gives a line. Where brains change only when copied: every copy, at the copies' own rate.
            # Where they change in place: one chance a game, whichever node the line sits on (a node just won
            # has its chance there too), and one more at every birth.
            if run["in_place"]:
                by_chance = (mean("chance_a_brain_changes_in_place") * EVERY
                             + mean("chance_a_copy_changes") * mean("births"))
            else:
                by_chance = mean("chance_a_copy_changes") * mean("copies")
            run["summary"] = {"steps": len(whole), "copies": mean("copies"), "births": mean("births"),
                              "conquests": mean("conquests"), "changes": mean("changes"), "mixes": mean("mixes"),
                              "either": mean("either"), "chance_a_copy_changes": mean("chance_a_copy_changes"),
                              "chance_a_brain_changes_in_place": (mean("chance_a_brain_changes_in_place")
                                                                  if run["in_place"] else None),
                              # every change of the line: where a world mixes, a birth's one change (a mix
                              # or a mutation) counts as the copies' own rate counts it
                              "changed": mean("changes") + mean("either"),
                              "changes_by_chance": by_chance,
                              "share_of_chance": (mean("changes") + mean("either")) / by_chance,
                              "changes_least": min(s["changes"] for s in whole),
                              "changes_most": max(s["changes"] for s in whole)}
            s = run["summary"]
            # A change redraws part of a table of weights with a chance of `mutation_sparsity`, each table on its
            # own (GraphOfLife.Brain._perturb): the share of changes that redraw no table of weights and only
            # nudge. (The bias vectors, a few dozen numbers each, are left out.)
            config = store.load_meta(run["run"])["config"]
            s["changes_that_only_nudge"] = ((1 - float(config["mutation_sparsity"]))
                                            ** (len(config["hidden_layers"]) + 1))
            # Beside what is held of the mean brain from one kept world to the next (research/long/e48.py).
            condition = specs[name].condition
            at = [k["at"] for k in weights["kept"][condition] if k["at"] >= 5000][1:]
            cosine = dict(zip(at, weights["held"][condition]["steps"]))
            pairs = [(st["changes"], cosine[st["to"]]) for st in whole if st["to"] in cosine]
            x, y = np.array(pairs).T
            rank = lambda v: np.argsort(np.argsort(v)).astype(float)                           # noqa: E731
            redrawn = weights["held"][condition]["redrawn_by_a_mutation"]
            most = max(pairs, key=lambda p: p[1])
            s["held"] = {"steps": len(pairs), "rho": float(np.corrcoef(rank(x), rank(y))[0, 1]),
                         "changes_where_over_a_quarter": float(x[y > 0.25].mean()) if (y > 0.25).any() else None,
                         "changes_elsewhere": float(x[y <= 0.25].mean()),
                         "most_held": most[1], "changes_at_most_held": most[0],
                         "average_changes_would_leave": float(np.exp(-redrawn * most[0])),
                         "held_mean": float(y.mean()),
                         "average_changes_would_leave_mean": float(np.exp(-redrawn * x.mean()))}
            h = s["held"]
            print(f"   changes in a step against what is held: rho {h['rho']:+.2f} over {h['steps']} steps; "
                  f"where over a quarter is held {h['changes_where_over_a_quarter'] or float('nan'):.0f} changes, "
                  f"elsewhere {h['changes_elsewhere']:.0f}; most held {h['most_held']:.3f} after "
                  f"{h['changes_at_most_held']:.0f} changes, where as many average changes would leave "
                  f"{h['average_changes_would_leave']:.4f}; on average {h['held_mean']:.3f} is held where average "
                  f"changes would leave {h['average_changes_would_leave_mean']:.4f}; "
                  f"{s['changes_that_only_nudge']:.2f} of all changes only nudge")
            print(f"{name}: from iteration {run['from']:,}, {s['steps']} steps of {EVERY:,} iterations. A line "
                  f"went through {s['copies']:.0f} copies a step ({s['births']:.0f} births, {s['conquests']:.0f} "
                  f"conquests) and {s['changes']:.0f} changes ({s['changes_least']:.0f} to {s['changes_most']:.0f})"
                  + (f", {s['mixes']:.0f} mixes and {s['either']:.0f} that are either" if run["mixing"] else "")
                  + f"; a copy changes with a chance of {s['chance_a_copy_changes']:.3f}"
                  + (f", a brain in place with {s['chance_a_brain_changes_in_place']:.3f} a game"
                     if run["in_place"] else "")
                  + f": {s['changed']:.0f} changes of the line against {s['changes_by_chance']:.0f} by chance "
                    f"({s['share_of_chance']:.2f})")
        with open(os.path.join(HERE, "e48_line.json"), "w") as f:
            json.dump(out, f, indent=1)

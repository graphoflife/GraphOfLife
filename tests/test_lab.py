"""
The lab: plans read strictly, runs shared, workers on their frozen engine, and
a queue worked through to the end however often it is stopped or cut off.

    python3 tests/test_lab.py

Everything happens in a scratch runs folder with plans of its own, on worlds
small enough that a worker process spends most of its life importing numpy.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from unittest import mock

import runner  # first: the repository on the path, and a runs folder of the tests' own

import gol_costs      # noqa: E402
import gol_lab        # noqa: E402
import gol_plan       # noqa: E402
import gol_record     # noqa: E402
import gol_stats      # noqa: E402
import gol_store      # noqa: E402
from gol_config import SimConfig   # noqa: E402

with open(os.path.join(runner.ROOT, "book", "experiments", "B1.json")) as _f:
    B1 = json.load(_f)

#: The real baseline, shrunk to a world a test can run in a second, and never
#: declared extinct, so a world that dwindles still goes on as long as asked.
TINY = {**B1["settings"], "total_tokens": 400, "n_nodes": 30, "k_neighbors": 4,
        "hidden_layers": [6], "message_amount": 2, "random_input_amount": 2,
        "extinction_threshold": 0}


def plan(name, conditions=({"name": "straight"},), seeds="1..2", iterations=6, **runs):
    """A plan on the tiny baseline B9."""
    return {"id": name, "title": name, "thesis": {},
            "runs": {"baseline": "B9", "world": {"total_tokens": 400}, "seeds": seeds,
                     "iterations": iterations, "record": {"checkpoint_every": 2,
                                                          "heavy_every": 2},
                     "conditions": list(conditions), **runs}}


@contextlib.contextmanager
def lab(*plans, baseline=TINY):
    """A runs folder and a plans folder of their own, and an engine that counts as committed."""
    with tempfile.TemporaryDirectory() as tmp:
        runs, plans_dir = os.path.join(tmp, "runs"), os.path.join(tmp, "plans")
        os.makedirs(runs)
        os.makedirs(plans_dir)
        with open(os.path.join(plans_dir, "B9.json"), "w") as f:
            json.dump({"id": "B9", "settings": baseline}, f)
        for p in plans:
            with open(os.path.join(plans_dir, f"{p['id']}.json"), "w") as f:
                json.dump(p, f)
        saved = gol_store.BASE_DIR, gol_plan.PLANS, gol_lab._git, gol_lab.DISK_MARGIN
        gol_store.BASE_DIR, gol_plan.PLANS = runs, plans_dir
        # The tests run on whatever is in the working tree, committed or not.
        gol_lab._git = lambda *args: "" if args[0] == "status" else "test-commit"
        # Worlds this small need no margin on the disk. With the lab's own, a
        # machine with less than ten gigabytes free (a CI runner, since
        # 25 October 2026) paused every test before it began.
        gol_lab.DISK_MARGIN = 0
        try:
            # The tests' lab runs on the tests' own Python, said here once rather than
            # found again in every test (gol_lab._own_python).
            gol_lab.adopt_python()
            yield tmp
        finally:
            gol_store.BASE_DIR, gol_plan.PLANS, gol_lab._git, gol_lab.DISK_MARGIN = saved


def work(spec, until, *extra, engine=None):
    """Run one worker for one spec, as the lab would, and return its exit code."""
    engine = engine or gol_lab.snapshot()
    job = gol_lab.Job(spec, until, engine,
                      os.path.exists(os.path.join(gol_store.run_dir(spec.run_id), "meta.json")),
                      None, 0)
    proc = gol_lab._start(job)
    return proc.wait(timeout=120)


def refused(fn, *words):
    try:
        fn()
    except gol_plan.LabError as exc:
        for word in words:
            assert word in str(exc), (word, str(exc))
        return
    raise AssertionError(f"accepted what it should have refused: {words}")


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------

def test_a_plan_with_an_unknown_setting_is_refused():
    """
    SimConfig.from_dict drops keys it does not know, which is right for a stored
    run and wrong for a plan: a misspelt setting would run the baseline under
    the name of an experiment. The lab refuses it, and anything else a plan
    cannot say.
    """
    with lab(plan("E91", [{"name": "a", "set": {"mutation_rate": 0.1}}]),
             plan("E92", [{"name": "a", "sets": {"mutation_probability": 0.1}}]),
             plan("E93", seed_list=[1])):
        refused(lambda: gol_plan.experiment_runs("E91"), "mutation_rate")
        refused(lambda: gol_plan.experiment_runs("E92"), "sets")
        refused(lambda: gol_plan.experiment_runs("E93"), "seed_list")


def test_a_condition_may_not_set_seed_or_infrastructure():
    """The seed belongs to the seeds and what is recorded to the lab, not to a condition."""
    with lab(plan("E91", [{"name": "a", "set": {"seed": 3}}]),
             plan("E92", [{"name": "a", "set": {"checkpoint_every": 5}}]),
             plan("E93", [{"name": "a", "set": {"total_tokens": 900}}])):
        refused(lambda: gol_plan.experiment_runs("E91"), "seed")
        refused(lambda: gol_plan.experiment_runs("E92"), "checkpoint_every")
        refused(lambda: gol_plan.experiment_runs("E93"), "total_tokens")


def test_no_run_of_the_books_plans_changes_its_name():
    """
    A run is found again by its name. The ids every plan of the book gave on
    19 October 2026 (tests/golden_run_ids.json) are what its runs folder holds,
    so a change to how plans are read — a new setting, a new key — must leave
    every one of them as it was. New plans are free to add names.
    """
    with open(os.path.join(runner.ROOT, "tests", "golden_run_ids.json")) as f:
        golden = json.load(f)
    for name, ids in golden.items():
        assert [s.run_id for s in gol_plan.experiment_runs(name)] == ids, f"{name}'s runs changed their names"


def test_a_plan_may_keep_a_frame_only_every_few_iterations():
    # A long run that would not fit on the disk: its runs keep a frame every
    # frames_every-th iteration, so their graph statistics have to be due on
    # frames they keep. Any other plan keeps every frame, as before.
    sparse = plan("E95", record={"checkpoint_every": 2, "heavy_every": 4, "frames_every": 2})
    with lab(plan("E94"), sparse, plan("E96", record={"heavy_every": 3, "frames_every": 2})):
        dense = gol_plan.experiment_runs("E94")[0]
        assert dense.config["export_every"] == 1 and "frames_every" not in dense.record
        spec = gol_plan.experiment_runs("E95")[0]
        assert spec.config["export_every"] == 2 and spec.record["frames_every"] == 2
        assert spec.run_id == dense.run_id, "how often frames are kept changed a run's name"
        refused(lambda: gol_plan.experiment_runs("E96"), "frames_every", "heavy_every")


def test_a_condition_may_have_seeds_of_its_own():
    """A world one seed found is played again with that seed, beside conditions on the plan's seeds."""
    with lab(plan("E91", [{"name": "a"}, {"name": "b", "set": {"keep_home": 0.5}, "seeds": "7"}])):
        assert sorted((s.condition, s.lab["seed"]) for s in gol_plan.experiment_runs("E91")) == \
            [("a", 1), ("a", 2), ("b", 7)]


def test_a_plan_may_give_its_worlds_a_budget_of_hours():
    """As a screen's worlds: every run of the plan carries it, and no run's name changes with it."""
    with lab(plan("E90"), plan("E91", budget_hours=1.5)):
        without, with_it = gol_plan.experiment_runs("E90"), gol_plan.experiment_runs("E91")
        assert all(s.budget is None for s in without) and all(s.budget == 5400.0 for s in with_it)
        assert [s.run_id for s in without] == [s.run_id for s in with_it]


def test_a_condition_may_start_with_founders_of_its_own():
    """A world played again at another size keeps its founders a token: a condition may say its own."""
    own = plan("E91", [{"name": "a"}, {"name": "b", "world": {"n_nodes": 20}}])
    sized = plan("E92", [{"name": "a", "world": {"total_tokens": 300}}])
    with lab(own, sized):
        specs = {s.condition: s for s in gol_plan.experiment_runs("E91") if s.lab["seed"] == 1}
        assert specs["b"].config["n_nodes"] == 20 and specs["b"].lab["world"]["n_nodes"] == 20
        assert specs["a"].config["n_nodes"] != 20 and specs["a"].run_id != specs["b"].run_id
        refused(lambda: gol_plan.experiment_runs("E92"), "total_tokens")


def test_a_condition_may_not_set_what_the_baseline_already_has():
    """A setting at the baseline's own value changes only the run's name: one world, two names."""
    with lab(plan("E91", [{"name": "a", "set": {"keep_home": TINY["keep_home"]}}]),
             plan("E92", [{"name": "a", "set": {"proto": {}}}])):
        refused(lambda: gol_plan.experiment_runs("E91"), "keep_home")
        refused(lambda: gol_plan.experiment_runs("E92"), "proto")


def test_the_pilots_rules_name_runs_and_strains_of_their_own():
    """
    A rule of the pilots' prototype makes another world, so it makes another
    run and another strain, both spelt so a reader sees which rule it is.
    """
    with lab(plan("E91", [{"name": "a"}, {"name": "b", "set": {"proto": {"came_from": True}}}], seeds="1")):
        a, b = sorted(gol_plan.experiment_runs("E91"), key=lambda s: s.condition)
        assert a.run_id != b.run_id
        assert "proto=came_from" in b.name
        assert SimConfig.from_dict(b.config).strain_id().endswith("+proto.came_from")
    with lab(plan("E92", [{"name": "a", "set": {"proto": {"lottery": True}}}])):
        refused(lambda: gol_plan.experiment_runs("E92"), "lottery")


def test_the_switches_of_islands_name_runs_and_strains_of_their_own():
    """
    Islands with one of their switches set make another world than islands
    without, so another run and another strain; and a switch the engine does
    not know, or one spelt at the value islands play unasked, is refused.
    """
    with lab(plan("E91", [{"name": "a", "set": {"islands": True}},
                          {"name": "b", "set": {"islands": {"stakes": "alone", "tokens": "island"}}},
                          {"name": "c"}], seeds="1")):
        a, b, c = sorted(gol_plan.experiment_runs("E91"), key=lambda s: s.condition)
        assert len({a.run_id, b.run_id, c.run_id}) == 3
        assert SimConfig.from_dict(a.config).strain_id().endswith("+islands")
        assert SimConfig.from_dict(b.config).strain_id().endswith("+islands+islands.stakes=alone+islands.tokens=island")
        assert SimConfig.from_dict(c.config).islands is False
    for wrong in ({"stakes": "summed"}, {"stakes": "pooled"}, {}):
        with lab(plan("E92", [{"name": "a", "set": {"islands": wrong}}])):
            refused(lambda: gol_plan.experiment_runs("E92"), "islands")


def test_a_baseline_names_every_mechanic_and_parameter():
    """
    A baseline that left a setting out would inherit whatever the code's
    default is on the day, and a default that moved would move the baseline
    with it. B1 names them all, and its strain is the one its settings give.
    """
    settings = gol_plan.baseline("B1")
    assert SimConfig.from_dict({**settings, "seed": 1}).strain_id() == B1["strain"]
    with lab(baseline={k: v for k, v in TINY.items() if k != "rewire_p"}):
        refused(lambda: gol_plan.baseline("B9"), "rewire_p")


def test_every_strain_an_experiment_uses_is_registered():
    """
    Every algorithm an experiment runs is named in research/strains.md, as the scheme asks. A
    screen draws a strain for each of its worlds: strains.md names the round, and its plan holds
    every draw.
    """
    registered = set(gol_plan.registered_strains())
    with open(gol_plan.STRAINS) as f:
        strains = f.read()
    for name in gol_plan.experiments():
        if "trials" in gol_plan.read_plan(name):
            gol_plan.trials_of(name)              # trials replay runs that exist: no new algorithm
            continue
        if "screen" in gol_plan.read_plan(name):
            gol_plan.screen_draws(name)
            assert f"`{name}`" in strains, f"strains.md does not name the screen {name}"
            continue
        for spec in gol_plan.experiment_runs(name):
            strain = SimConfig.from_dict(spec.config).strain_id()
            assert strain in registered, f"{name} runs {strain}, which strains.md does not list"


def test_the_engine_a_lab_freezes_is_exactly_what_its_worker_imports():
    """
    ENGINE_FILES decides an engine's hash, the check for uncommitted changes
    and what is copied into a snapshot, so it has to be the whole import
    closure of the lab's two workers, the run's and the trial's. A module the
    list left out is not frozen: a worker started from its snapshot fails to
    import it — or, with the repository on its path, quietly imports today's
    copy under a hash that does not cover it. A module the list has and no
    worker reaches makes every edit to it look like a new engine.
    """
    from closure import closure
    workers = ("gol_worker.py", "gol_trial.py", "gol_pilot.py")
    # The prototype's files sit in research/ in the repository and flat beside the engine in a snapshot.
    search = [runner.ROOT, os.path.join(runner.ROOT, "research", "oee", "pilots"),
              os.path.join(runner.ROOT, "research", "oee", "checks")]
    reached = {}
    for worker in workers:
        reached.update(closure(os.path.join(runner.ROOT, worker), search))
    needed = {os.path.basename(path) for path in reached.values()} | set(workers)
    listed = {os.path.basename(name) for name in gol_lab.ENGINE_FILES}
    assert needed == listed, (
        f"the worker imports {sorted(needed - listed)} that ENGINE_FILES leaves out, "
        f"and ENGINE_FILES lists {sorted(listed - needed)} that the worker never imports")


def test_a_file_two_processes_change_loses_neither_change():
    """
    The control file is changed by the server when a button is pressed and by
    the lab when it pauses itself, each reading it, changing a field and
    writing it back. Without a lock, the second write can undo the first.
    Here many writers append to one list at once, and every append survives.
    """
    import threading
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "control.json")

        def writer(name):
            for i in range(25):
                gol_store.update_json(path, lambda c: c.setdefault("seen", []).append(f"{name}{i}"))
        threads = [threading.Thread(target=writer, args=(n,)) for n in "abcdefgh"]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        with open(path) as f:
            assert len(json.load(f)["seen"]) == 8 * 25


def test_a_median_of_an_even_number_is_between_the_two_in_the_middle():
    assert gol_stats.median([4, 1, 3, 2]) == 2.5
    assert gol_stats.median([3, None, 1, 2]) == 2
    assert gol_stats.median([None]) is None


def test_every_plan_says_only_what_its_analysis_reads():
    # The analysis reads its block with .get(): a misspelt key was never read,
    # and an analysis ran without what its plan asked for.
    import gol_analysis
    assert set(gol_analysis.WINDOW_OF) == set(gol_plan.WINDOW_SUMMARIES), \
        "the plans' window summaries and the analysis's are two lists"
    for name in gol_plan.experiments():
        gol_plan.check_analyse(name, gol_plan.read_plan(name).get("analyse") or {})


def test_an_analyse_block_that_says_what_is_not_read_is_refused():
    series = {"kind": "series", "figures": [{"name": "nodes", "stat": "nodes"}],
              "endpoints": ["nodes", {"stat": "births", "phase": 1}],
              "windows": [{"name": "late", "from": 500, "of": "min"}],
              "wandering": {"from": 100, "stretch": 100}}
    gol_plan.check_analyse("E99", series)
    refused(lambda: gol_plan.check_analyse("E99", {**series, "figure": []}), "figure")
    refused(lambda: gol_plan.check_analyse("E99", {**series, "figures": [{"name": "x"}]}), "stat")
    refused(lambda: gol_plan.check_analyse("E99", {**series, "windows": [{"name": "w", "of": "avg"}]}), "avg")
    refused(lambda: gol_plan.check_analyse("E99", {**series, "wandering": {"from": 0}}), "stretch")
    refused(lambda: gol_plan.check_analyse("E99", {"kind": "scaling", "stats": [{"stat": "nodes"}]}),
            "window")
    refused(lambda: gol_plan.check_analyse("E99", {"kind": "longrun"}), "longrun")


def test_a_plan_is_read_once_a_tick_and_handed_out_as_copies():
    with lab(plan("E91"), plan("E92", seeds="1")):
        reads = []
        real = gol_plan._read
        gol_plan._read = lambda name: reads.append(name) or real(name)
        try:
            with gol_plan.reading():
                gol_plan.wanted(["E91", "E92"])
                first = gol_plan.experiment_runs("E91")
                first[0].targets.append(99)               # wanted() changes what it merges
                again = gol_plan.experiment_runs("E91")
                gol_plan.workers_cap("E91")
            assert 99 not in again[0].targets, "a spec changed by one caller reached the next"
            assert sorted(reads) == ["B9", "E91", "E92"], f"read {reads} in one tick"
            before = len(reads)
            gol_plan.experiment_runs("E91")
            assert "E91" in reads[before:], "outside a tick a plan was still being kept"
        finally:
            gol_plan._read = real


def test_the_lab_starts_what_fits_and_no_more():
    with lab(plan("E91", seeds="1..4"), plan("E92", seeds="1..3", workers=1)):
        known = gol_costs.costs()
        jobs = [gol_lab.Job(s, s.until, "e", False, None, 0)
                for s in gol_plan.experiment_runs("E91") + gol_plan.experiment_runs("E92")]
        cost = gol_costs.predict(jobs[0].spec.config, jobs[0].until, known)
        roomy = 10 ** 15

        start, short = gol_lab.decide(jobs, [], 3, {}, 1e9, roomy, known)
        assert [j for j, _ in start] == jobs[:3] and short is None, "more or fewer than the workers"

        caps = {"E92": 1}
        start, _ = gol_lab.decide(jobs[4:], [], 4, caps, 1e9, roomy, known)
        assert len(start) == 1, "an experiment ran past its plan's cap"

        start, _ = gol_lab.decide(jobs, [], 4, {}, cost["peakMB"] * 1.5, roomy, known)
        assert len(start) == 1, "the memory budget was not kept"
        start, _ = gol_lab.decide(jobs, [], 4, {}, cost["peakMB"] / 2, roomy, known)
        assert len(start) == 1, "a job too big for the budget could never run, even alone"
        start, _ = gol_lab.decide(jobs, [(jobs[0], cost)], 4, {}, cost["peakMB"] / 2, roomy, known)
        assert not start, "a job over the budget started beside another"

        free = gol_lab.DISK_MARGIN + int(cost["diskBytes"] * 1.5)
        start, short = gol_lab.decide(jobs, [], 4, {}, 1e9, free, known)
        assert len(start) == 1 and short and jobs[1].spec.run_id in short, (start, short)


def test_a_run_the_lab_gives_up_on_is_in_its_own_record():
    # Kept in the run's metadata, giving up on a run deleted while it crashed
    # would have written into a folder that was no longer there.
    with lab(plan("E91")):
        spec = gol_plan.experiment_runs("E91")[0]
        work(spec, 2)
        gol_lab._block(spec.run_id, "it crashed twice")
        state = gol_lab.run_state(spec, None)
        assert state["state"] == "blocked" and state["reason"] == "it crashed twice", state
        assert "lab_blocked" not in gol_store.load_meta(spec.run_id)
        gol_lab._block("B9-400-s999", "a run that is gone")       # no folder, no error


def test_a_plan_can_list_world_sizes_and_a_condition_its_own():
    """
    A plan may run its conditions at several sizes of world, and a condition
    at sizes of its own. Every run is still named for what it is, size
    included, and a size the engine cannot build is refused before anything
    runs, saying which.
    """
    sizes = plan("E91", [{"name": "a"},
                         {"name": "b", "set": {"mutation_probability": 0.5}, "sizes": [400]}],
                 seeds="1..2")
    sizes["runs"]["world"] = {"total_tokens": [300, 400]}
    broken = plan("E92")
    broken["runs"]["world"] = {"total_tokens": [400, 20]}
    odd = plan("E93", [{"name": "a", "sizes": [400.5]}])
    with lab(sizes, broken, odd):
        specs = gol_plan.experiment_runs("E91")
        ids = [s.run_id for s in specs]
        assert ids[:4] == ["B9-300-s001", "B9-300-s002", "B9-400-s001", "B9-400-s002"], ids
        assert len(ids) == 6 and all(i.startswith("B9-400-") for i in ids[4:]), ids
        assert specs[0].config["total_tokens"] == 300 and "300 tokens" in specs[0].name
        assert specs[0].lab["world"] == {"total_tokens": 300}
        refused(lambda: gol_plan.experiment_runs("E92"), "20 tokens")
        refused(lambda: gol_plan.experiment_runs("E93"), "whole numbers")


def test_a_plan_can_keep_its_runs_to_one_worker():
    """
    A plan may say how many of its runs run at once, whatever the lab's
    workers: its runs then go one after another while another experiment's
    use the rest. The estimate is made for the workers it will really have.
    """
    alone = plan("E91", seeds="1..3", workers=1)
    beside = plan("E92", [{"name": "other", "set": {"mutation_probability": 0.5}}], seeds="1..2")
    with lab(alone, beside, plan("E93", workers=0)):
        refused(lambda: gol_plan.experiment_runs("E93"), "workers")
        assert gol_lab.experiment_status("E91", gol_lab.read_control() | {"workers": 3},
                                         gol_costs.costs(), False)["workers"] == 1
        gol_lab.request(run="E91", workers=3)
        gol_lab.request(run="E92")
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            assert gol_lab.run_lab() == 0

        # The lab's own record of what it started and saw end, in order.
        mine = {f"B9-400-s{seed:03d}" for seed in (1, 2, 3)}
        going, most, others = set(), 0, 0
        for line in log.getvalue().splitlines():
            words = line.split()
            if "started" in words:
                run_id = words[words.index("started") + 1]
                going.add(run_id)
                others += run_id not in mine
            elif "ended" in words:
                going.discard(words[words.index("ended") - 1])
            most = max(most, len(going & mine))
        assert most == 1, f"{most} of a one-worker plan's runs ran at once"
        assert others == 2, "the other experiment's runs did not get the lab"
        assert gol_lab.status()["experiments"]["E92"]["state"] == "finished"

    # On one worker the order cannot change the time, so the quickest go first;
    # the experiment still gets the first place in the queue its longest run had.
    sweep = plan("E91", seeds="1", workers=1)
    sweep["runs"]["world"] = {"total_tokens": [100, 400, 200]}
    with lab(sweep, plan("E92", [{"name": "big"}], seeds="7")):
        order = [j.spec.run_id for j in gol_lab.jobs(["E91", "E92"], "e")]
        assert order[0] == "B9-100-s001", order
        assert [i for i in order if i.endswith("s001")] == ["B9-100-s001", "B9-200-s001",
                                                            "B9-400-s001"], order


def test_how_a_world_grows_with_its_tokens_is_fitted():
    """
    A power law is a straight line on logarithmic axes: its slope is found,
    with an interval that holds the true one, and points that bend away from
    a line are told from points on one. A size sweep in the lab reads every
    run's mean over the plan's window against its world's tokens.
    """
    import numpy as np
    import gol_analysis
    rng = np.random.default_rng(1)
    x = np.repeat([1e3, 2e3, 4e3, 8e3, 16e3, 32e3], 3)
    straight = 2 * x ** 0.8 * np.exp(rng.normal(0, 0.05, x.size))
    fit = gol_analysis.power_fit(x, straight, x)
    assert abs(fit["exponent"] - 0.8) < 0.05 and fit["interval"][0] < 0.8 < fit["interval"][1], fit
    assert fit["bendInterval"][0] < 0 < fit["bendInterval"][1], "a straight line was called bent"
    bent = x * np.exp(-0.2 * (np.log10(x) - 3.5) ** 2) * np.exp(rng.normal(0, 0.02, x.size))
    assert gol_analysis.power_fit(x, bent, x)["bendInterval"][1] < 0, "a bend went unseen"

    sweep = plan("E91", [{"name": "baseline"}], seeds="1..2", iterations=6)
    sweep["runs"]["world"] = {"total_tokens": [200, 400, 800]}
    sweep["analyse"] = {"kind": "scaling", "reference": "baseline",
                        "window": {"from": 3, "to": 5}, "check": {"from": 1, "to": 2},
                        "stats": [{"stat": "nodes", "name": "agents", "y": "agents"}]}
    with lab(sweep) as tmp, _book(tmp) as book:
        gol_lab.request(run="E91", workers=3)
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        results = gol_analysis.analyse("E91")
        agents = results["scaling"]["agents"]["baseline"]
        assert sorted(agents["bySize"]) == ["200", "400", "800"], agents["bySize"]
        assert len(agents["points"]) == 6 and agents["fit"]["sizes"] == 3
        assert [step["from"] for step in agents["local"]] == [200, 400]
        rows = gol_record.read_stats("B9-800-s001")
        mean = np.mean([r["nodes"] for r in rows if r["phase"] == 2 and 3 <= r["iteration"] <= 5])
        point = next(p for p in agents["points"] if p["tokens"] == 800 and p["seed"] == 1)
        assert abs(point["value"] - mean) < 1e-9, (point, mean)
        figure = _svg(os.path.join(book, "figures", "E91", "agents.svg"))
        # 200 to 800 tokens on a log axis is ruled at 200 and 500; a linear one would have 300.
        assert "<circle" in figure and ">500<" in figure and ">300<" not in figure, \
            "the runs were not drawn on log axes"


def test_two_experiments_asking_for_the_same_run_share_it():
    """
    A run is named for what it is, so two experiments that need the same run
    get one, taken as far as the further of them asks — and a condition that
    is a run made again on purpose gets one of its own.
    """
    with lab(plan("E91", iterations=4),
             plan("E92", [{"name": "straight"}, {"name": "cut", "fault_at": 2},
                          {"name": "fast", "set": {"mutation_probability": 0.9}},
                          {"name": "apart", "replicate": True}],
                  iterations=6),
             {"id": "E93", "runs": "same as E91"}):
        runs = gol_plan.wanted(["E91", "E92", "E93"])
        fast = [gol_plan.run_id_for("B9", {"total_tokens": 400},
                                   {"mutation_probability": 0.9}, seed) for seed in (1, 2)]
        assert sorted(runs) == sorted(fast + ["B9-400-s001", "B9-400-s001-cut",
                                              "B9-400-s002", "B9-400-s002-cut",
                                              "B9-400-s001-apart", "B9-400-s002-apart"]), \
            sorted(runs)
        assert all(run_id.startswith("B9-400-") and run_id != "B9-400-s001" for run_id in fast)
        shared = runs["B9-400-s001"]
        assert shared.targets == [4, 6] and shared.experiments == ["E91", "E92", "E93"]
        assert runs["B9-400-s001-cut"].fault_at == 2


def test_a_plan_can_grow_but_not_change():
    """
    More seeds or longer runs only add to what exists. A baseline edited after
    its runs were made would put new settings on old runs, and those runs are
    stopped and named rather than carried on as something they are not.
    """
    with lab(plan("E91", seeds="1", iterations=2)) as tmp:
        spec = gol_plan.experiment_runs("E91")[0]
        assert work(spec, 2) == 0
        assert gol_lab.run_state(spec, None)["state"] == "done"

        grown = plan("E91", seeds="1..2", iterations=3)
        with open(os.path.join(tmp, "plans", "E91.json"), "w") as f:
            json.dump(grown, f)
        states = [gol_lab.run_state(s, None)["state"] for s in gol_plan.experiment_runs("E91")]
        assert states == ["waiting", "waiting"], states

        with open(os.path.join(tmp, "plans", "B9.json"), "w") as f:
            json.dump({"id": "B9", "settings": {**TINY, "mutation_probability": 0.3}}, f)
        state = gol_lab.run_state(gol_plan.experiment_runs("E91")[0], None)
        assert state["state"] == "blocked" and "other settings" in state["reason"], state


# ---------------------------------------------------------------------------
# Trials
# ---------------------------------------------------------------------------

ARCHIVED = {"checkpoint_every": 2, "heavy_every": 2, "archive_every": 2}


def trials_plan(name, kind, sets, T=3):
    return {"id": name, "title": name, "thesis": {}, "trials": {"kind": kind, "T": T, "sets": sets}}


CONTESTS = [{"name": "both worlds", "grid": {"run": "B9-400-s001", "pair": [[2, 4]], "home": ["a", "b"],
                                             "seed": [17]}}]
CONTROLS = [{"name": "control", "grid": {"run": "B9-400-s001", "era": 4, "strategy": "resident",
                                          "size": 0.2, "place": "1..2"}}]
ASSAYS = [{"name": "one weight", "grid": {"run": "B9-400-s001", "era": 4, "operator": [1, "engine"], "mutants": 3,
                                          "controls": 3, "seed": "1..2"}}]


def test_a_trial_is_named_for_what_it_is_and_checked_when_its_plan_is_read():
    """
    A plan of trials lists them one by one or as a grid of every combination.
    Each is named for everything it says, so two plans that ask for the same
    trial share it; one that names no strategy there is, plays a contest on
    neither of its eras' worlds, or starts from a world not on this machine is
    refused when the plan is read, not when the trial would run.
    """
    with lab(plan("E91", seeds="1", iterations=4, record=ARCHIVED)) as tmp:
        assert work(gol_plan.experiment_runs("E91")[0], 4) == 0

        def write(p):
            with open(os.path.join(tmp, "plans", f"{p['id']}.json"), "w") as f:
                json.dump(p, f)

        write(trials_plan("E92", "contest", CONTESTS))
        write(trials_plan("E93", "contest", [{"name": "one", "items": [
            {"run": "B9-400-s001", "home": 4, "a": 2, "b": 4, "seed": 17}]}]))
        specs = gol_plan.experiment_runs("E92")
        assert [s.trial["home"] for s in specs] == [2, 4], [s.trial for s in specs]
        assert all(s.run_id.startswith("trial-") and s.until == 3 for s in specs)
        assert specs == gol_plan.experiment_runs("E92")            # the same names every time
        merged = gol_plan.wanted(["E92", "E93"])
        assert len(merged) == 2 and merged[specs[1].run_id].experiments == ["E92", "E93"]

        for sets, words in (
                ([{"name": "x", "items": [{"run": "B9-400-s001", "era": 4, "strategy": "dragon",
                                           "size": 1, "place": 1}]}], ("no strategy called",)),
                ([{"name": "x", "items": [{"run": "B9-400-s001", "home": 3, "a": 2, "b": 4,
                                           "seed": 1}]}], ("one of its two eras",)),
                ([{"name": "x", "items": [{"run": "B9-400-s009", "home": 2, "a": 2, "b": 4,
                                           "seed": 1}]}], ("no run B9-400-s009",)),
                ([{"name": "x", "items": [{"run": "B9-400-s001", "era": 4, "operator": "gentle", "mutants": 1,
                                           "controls": 1, "seed": 1}]}], ("operator",)),
                ([{"name": "x", "items": [{"run": "B9-400-s001", "era": 4, "operator": 1, "mutants": 0,
                                           "controls": 0, "seed": 1}]}], ("at least one agent",))):
            kind = ("invasion" if "strategy" in sets[0]["items"][0] else
                    "assay" if "operator" in sets[0]["items"][0] else "contest")
            write(trials_plan("E94", kind, sets))
            refused(lambda: gol_plan.experiment_runs("E94"), *words)


def test_a_trial_can_start_from_a_pilot_of_the_engines_own_rules():
    """
    Some long worlds exist only as pilots: a trial names one pilot:<batch>/<world>
    and starts from its checkpoint, the same arrays a run's archive holds. A pilot
    that plays rules only the prototype knows is refused, and so is a name that
    would leave the pilots' folder.
    """
    with lab(plan("E91", seeds="1", iterations=4, record=ARCHIVED)):
        assert work(gol_plan.experiment_runs("E91")[0], 4) == 0
        folder = os.path.join(gol_store.BASE_DIR, ".pilots", "P", "w1")
        os.makedirs(folder)
        shutil.copy(gol_store.archive_path("B9-400-s001", 4), os.path.join(folder, "ckpt_000004.npz"))
        config = gol_store.load_meta("B9-400-s001")["config"]
        with open(os.path.join(folder, "config.json"), "w") as f:
            json.dump({"cfg": config, "proto": {"engine": True}}, f)
        assert gol_store.source_config("pilot:P/w1") == config
        kept = gol_store.kept_world("pilot:P/w1", 4)
        assert (kept["ids"] == gol_store.load_archive("B9-400-s001", 4)["ids"]).all()
        with open(os.path.join(folder, "config.json"), "w") as f:
            json.dump({"cfg": config, "proto": {"engine": True, "contest": "lottery"}}, f)
        for bad in ("pilot:P/w1", "pilot:../w1", "pilot:P"):
            try:
                gol_store.source_config(bad)
            except ValueError:
                continue
            raise AssertionError(f"accepted {bad}")


def _prototype_rows(config, iterations):
    """The series the prototype's own runner writes for these settings, in this process."""
    pilots = os.path.join(runner.ROOT, "research", "oee", "pilots")
    if pilots not in sys.path:
        sys.path.insert(0, pilots)
    import proto as P
    import run as R
    from types import SimpleNamespace
    rules = {"engine": True, **config["proto"]}
    P.set_proto(rules)
    cfg = P.ProtoConfig.from_dict({**config, "proto": {}}, stored=False)
    cfg.extinction_threshold = 0
    world = P.make_world(cfg, rules)
    with tempfile.TemporaryDirectory() as out:
        path = os.path.join(out, "series.jsonl")
        R.run_loop(world, SimpleNamespace(out=out, iters=iterations, ckpt=0, health=10), path, "w", False)
        return [{k: v for k, v in json.loads(line).items() if k != "secs"} for line in open(path)]


def test_the_lab_plays_the_pilots_rules_as_the_prototype_does():
    """
    Settings that ask for rules only the research prototype knows are not the
    engine's to play: the lab hands them to the prototype, frozen beside the
    engine, which plays the world draw for draw as a pilot started by hand
    with the same settings and seed. Stopped on the way and taken up again, it
    goes on from its checkpoint to the same world.
    """
    rules = {"proto": {"came_from": True, "contest": "lottery"}}
    with lab(plan("E91", [{"name": "straight", "set": rules}, {"name": "stopped", "set": rules, "stops": [3]}],
                  seeds="1", iterations=6)):
        gol_lab.request(run="E91", workers=2)
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        status = gol_lab.status()["experiments"]["E91"]
        assert status["state"] == "finished", status

        def rows(spec, resumed=False):
            # The prototype's kin statistics read its tree of genotypes, which a checkpoint
            # does not keep: they start again after one, and nothing an agent sees uses them.
            with open(os.path.join(gol_store.run_dir(spec.run_id), "series.jsonl")) as f:
                return [{k: v for k, v in json.loads(line).items()
                         if k != "secs" and not (resumed and k.startswith("kin"))} for line in f]
        straight, stopped = gol_plan.experiment_runs("E91")
        assert rows(straight, True) == rows(stopped, True), "a pilot taken up again went another way"
        assert rows(straight) == _prototype_rows(straight.config, 6), "the lab's pilot is not the prototype's"
        assert len(rows(straight)) == 6 and gol_store.load_meta(straight.run_id)["checkpoint_iteration"] == 6


def test_the_lab_plays_trials_as_it_advances_runs():
    """
    Queued and left alone, every trial of a plan is played on the frozen
    engine and leaves its result beside its settings; the experiment counts as
    finished when every trial has one. Trials keep no frames and are no runs
    to open, so the list of runs leaves them out.
    """
    with lab(plan("E91", seeds="1", iterations=4, record=ARCHIVED)) as tmp:
        assert work(gol_plan.experiment_runs("E91")[0], 4) == 0
        for p in (trials_plan("E92", "contest", CONTESTS), trials_plan("E93", "invasion", CONTROLS),
                  trials_plan("E94", "assay", ASSAYS)):
            with open(os.path.join(tmp, "plans", f"{p['id']}.json"), "w") as f:
                json.dump(p, f)
        gol_lab.request(run="E92", workers=2)
        gol_lab.request(run="E93")
        gol_lab.request(run="E94")
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0

        status = gol_lab.status()["experiments"]
        for name in ("E92", "E93", "E94"):
            assert status[name]["state"] == "finished", status[name]
            assert all(r["trial"] for r in status[name]["runs"])
        assays = gol_plan.experiment_runs("E94")
        assert len(assays) == 4 and {s.trial["operator"] for s in assays} == {1, "engine"}
        for spec in assays:
            with open(os.path.join(gol_store.run_dir(spec.run_id), "result.json")) as f:
                sites = json.load(f)["result"]["sites"]
            assert sites is None or [s["mutant"] for s in sites] == [True] * 3 + [False] * 3, sites
        for spec in gol_plan.experiment_runs("E92"):
            with open(os.path.join(gol_store.run_dir(spec.run_id), "result.json")) as f:
                result = json.load(f)
            assert result["trial"] == spec.trial and result["engine"]["hash"]
            share = result["result"]["share"]
            assert share is None or 0.0 <= share <= 1.0, result
        for spec in gol_plan.experiment_runs("E93"):
            with open(os.path.join(gol_store.run_dir(spec.run_id), "result.json")) as f:
                series = json.load(f)["result"]["series"]
            assert series[0]["t"] == 0 and series[0]["mine"] > 0, series
        listed = {m["id"] for m in gol_store.list_runs()}
        assert listed == {"B9-400-s001"}, listed


def test_a_plan_can_play_a_kept_world_on_under_other_settings():
    """
    A plan's `from` starts every one of its runs from a world another run
    kept: the same agents, brains and links, under the run's own settings and
    with its own seed from there on. Its iterations go on counting from that
    world, which it keeps as its first, and it is named for where it comes
    from. A plan that would end before it starts, or asks for a readout, is
    refused; one whose world is not on this machine is blocked.
    """
    import numpy as np
    with lab(plan("E91", seeds="1", iterations=4, record=ARCHIVED)) as tmp:
        source = gol_plan.experiment_runs("E91")[0]
        assert work(source, 4) == 0

        def write(p):
            with open(os.path.join(tmp, "plans", f"{p['id']}.json"), "w") as f:
                json.dump(p, f)
            return p["id"]

        def on(name, **over):
            p = plan(name, seeds="7..8", iterations=8, record=ARCHIVED,
                     conditions=[{"name": "as it is"}, {"name": "small", "set": {"mutation_numbers": 2}}])
            p["runs"]["from"] = {"run": source.run_id, "at": 4}
            p["runs"].update(over)
            return write(p)

        specs = gol_plan.experiment_runs(on("E95"))
        fresh = {s.run_id for s in gol_plan.experiment_runs(write(plan(
            "E96", seeds="7..8", iterations=8, record=ARCHIVED,
            conditions=[{"name": "as it is"}, {"name": "small", "set": {"mutation_numbers": 2}}])))}
        assert len({s.run_id for s in specs}) == 4 and not {s.run_id for s in specs} & fresh
        assert all(s.start == 4 and s.targets == [8] and s.lab["from"] == {"run": source.run_id, "at": 4} for s in specs)

        # A condition may name its own world to play on from, in place of the plan's or without one.
        own = plan("E99", seeds="7", iterations=8, record=ARCHIVED,
                   conditions=[{"name": "from four", "from": {"run": source.run_id, "at": 4}},
                               {"name": "from two", "from": {"run": source.run_id, "at": 2}}])
        starts = {s.condition: (s.start, s.run_id) for s in gol_plan.experiment_runs(write(own))}
        assert starts["from four"][0] == 4 and starts["from two"][0] == 2 and starts["from four"][1] != starts["from two"][1]
        own["runs"]["conditions"].append({"name": "from nowhere"})
        refused(lambda: gol_plan.experiment_runs(write(own)), "for every condition")

        gol_lab.request(run="E95", workers=2)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            assert gol_lab.run_lab() == 0
        assert gol_lab.status()["experiments"]["E95"]["state"] == "finished", log.getvalue()
        assert all(f"started {s.run_id} at 4 → 8" in log.getvalue() for s in specs), log.getvalue()
        kept = gol_store.load_archive(source.run_id, 4)
        ends = []
        for s in specs:
            assert gol_store.load_meta(s.run_id)["iteration"] == 8
            assert gol_store.archived(s.run_id) == [4, 6, 8], gol_store.archived(s.run_id)
            first = gol_store.load_archive(s.run_id, 4)
            for key in ("ids", "tokens", "edges", "brain_ids", "W0", "b0"):
                assert np.array_equal(first[key], kept[key]), (s.run_id, key)
            assert not gol_store.has_frame(s.run_id, 0) and gol_store.has_frame(s.run_id, 8) \
                and gol_store.has_frame(s.run_id, 15) and not gol_store.has_frame(s.run_id, 16)
            rows = gol_record.read_stats(s.run_id)
            assert [r["iteration"] for r in rows if r["phase"] == 2] == [4, 5, 6, 7], [r["iteration"] for r in rows]
            ends.append(gol_store.load_archive(s.run_id, 8)["tokens"].tolist())
        assert len({json.dumps(e) for e in ends}) > 1, "four runs with two seeds and two settings ended alike"

        # A contest may take either era's brains from another run: here two runs played on from one world,
        # each with brains of its own at iteration 8, in the world of the first.
        import gol_trial
        import gol_tournament
        one, other = specs[0].run_id, specs[-1].run_id
        write(trials_plan("E98", "contest", [{"name": "across", "items": [
            {"run": one, "b_run": other, "home": 8, "a": 8, "b": 8, "seed": 1},
            {"run": one, "a_run": other, "home": 8, "a": 8, "b": 8, "seed": 1}]}]))
        across = gol_plan.experiment_runs("E98")
        assert len(across) == 2 and other in across[0].name
        seen = []
        real, gol_tournament.contest = gol_tournament.contest, lambda config, state, A, B, T, seed, **kw: seen.append((state, A, B))
        try:
            for spec in across:
                gol_trial.contest(spec.trial, lambda world, t: False)
        finally:
            gol_tournament.contest = real
        mine, theirs = gol_store.load_archive(one, 8), gol_store.load_archive(other, 8)
        assert not np.array_equal(mine["tokens"], theirs["tokens"])
        for (state, A, B), (a_from, b_from) in zip(seen, ((mine, theirs), (theirs, mine))):
            assert np.array_equal(state["tokens"], mine["tokens"])
            assert np.array_equal(A["W0"], a_from["W0"]) and np.array_equal(B["W0"], b_from["W0"])
        assert work(across[0], 3) == 0
        with open(os.path.join(gol_store.run_dir(across[0].run_id), "result.json")) as f:
            share = json.load(f)["result"]["share"]
        assert share is None or 0.0 <= share <= 1.0

        # An invasion may change a rule of the world for the trial, and play on once its strategy is gone.
        write(trials_plan("E92", "invasion", [{"name": "by heads", "grid": {
            "run": one, "era": 8, "strategy": "resident", "size": 1, "place": 1,
            "rules": {"wealth_guard": "heads"}, "play_on": True}}], T=6))
        heads = gol_plan.experiment_runs("E92")[0]
        assert heads.config["wealth_guard"] == "heads" and heads.trial["rules"] == {"wealth_guard": "heads"}
        series = gol_trial.invasion(heads.trial, lambda world, t: False)["series"]
        assert [p["t"] for p in series] == list(range(len(series))) and series[0]["mine"] == 1
        assert len(series) == 7 or series[-1]["agents"] == 0, series
        assert all(p["richest"] >= 1 for p in series if p["agents"])
        refused(lambda: gol_plan.experiment_runs(write(trials_plan("E92", "invasion", [{"name": "x", "grid": {
            "run": one, "era": 8, "strategy": "resident", "size": 1, "place": 1, "rules": {"seed": 2}}}]))), "rules")

        # An invasion may also switch mutation off (Experiment 90): then no brain changes and the world
        # makes no new genotype, where the same planting under the world's own chance makes some.
        def genotype_counters(rules):
            write(trials_plan("E92", "invasion", [{"name": "x", "grid": {
                "run": one, "era": 8, "strategy": "resident", "size": 1, "place": 1, "play_on": True,
                **rules}}], T=6))
            spec, counters = gol_plan.experiment_runs("E92")[0], []

            def watch(world, t):
                counters.append(world.next_brain_id)
                return False
            gol_trial.invasion(spec.trial, watch)
            return spec, counters
        still, counters = genotype_counters({"rules": {"mutation_probability": 0}})
        assert still.config["mutation_probability"] == 0 and len(counters) > 1 and len(set(counters)) == 1, counters
        assert len(set(genotype_counters({})[1])) > 1
        for wrong, word in (({"mutation_probability": 2}, "mutation_probability"),
                            ({"mutation_probability": True}, "mutation_probability"),
                            ({"hidden_layers": [4]}, "rules")):
            refused(lambda: gol_plan.experiment_runs(write(trials_plan("E92", "invasion", [{"name": "x", "grid": {
                "run": one, "era": 8, "strategy": "resident", "size": 1, "place": 1, "rules": wrong}}]))), word)

        # A sequel plays a kept world on with nothing planted, under a changed rule if it says so, and
        # follows a line of brains: here every brain of the world, so the line is the whole world.
        brains = sorted(set(gol_store.load_archive(one, 8)["brain_ids"].tolist()))
        write(trials_plan("E92", "sequel", [{"name": "on", "grid": {
            "run": one, "era": 8, "seed": "1..2", "rules": {"wealth_guard": "heads"}, "line": brains}}], T=5))
        sequels = gol_plan.experiment_runs("E92")
        assert len(sequels) == 2 and sequels[0].trial["line"] == brains and sequels[0].config["wealth_guard"] == "heads"
        series = gol_trial.sequel(sequels[0].trial, lambda world, t: False)["series"]
        assert [p["t"] for p in series] == list(range(len(series))) and (len(series) == 6 or series[-1]["agents"] == 0)
        assert all(p["mine"] == p["agents"] and p["tokens"] == 400 for p in series if p["agents"]), series
        unfollowed = {k: v for k, v in sequels[0].trial.items() if k != "line"}
        assert all(p["mine"] == 0 for p in gol_trial.sequel(unfollowed, lambda world, t: False)["series"])
        try:
            gol_trial.sequel({**sequels[0].trial, "line": [10 ** 9]}, lambda world, t: False)
            raise AssertionError("a line with a brain the world does not have was followed")
        except ValueError as exc:
            assert "no brain" in str(exc)
        refused(lambda: gol_plan.experiment_runs(write(trials_plan("E92", "sequel", [{"name": "x", "grid": {
            "run": one, "era": 8, "seed": 1, "line": "all"}}]))), "line")

        # A sequel may switch mutation off as well (Experiment 91): then the world makes no new genotype,
        # where the same sequel under the world's own chance makes some.
        def sequel_genotypes(rules):
            write(trials_plan("E92", "sequel", [{"name": "x", "grid": {"run": one, "era": 8, "seed": 1, **rules}}], T=6))
            spec, counters = gol_plan.experiment_runs("E92")[0], []
            gol_trial.sequel(spec.trial, lambda world, t: counters.append(world.next_brain_id) or False)
            return spec, counters
        still, counters = sequel_genotypes({"rules": {"mutation_probability": 0}})
        assert still.config["mutation_probability"] == 0 and len(counters) > 1 and len(set(counters)) == 1, counters
        assert len(set(sequel_genotypes({})[1])) > 1

        # An ecology deals every agent one of many strategies, evenly, and counts each one: a list of
        # strategies is one value of its grid, not values to try; the grammar's hundred rules by name.
        dealt = ["turtle", "raider", "breeding-turtle"]
        write(trials_plan("E92", "ecology", [{"name": "three", "grid": {
            "run": one, "era": 8, "seed": "1..2", "strategies": dealt}}], T=12))
        ecologies = gol_plan.experiment_runs("E92")
        assert len(ecologies) == 2 and ecologies[0].trial["strategies"] == dealt
        got = gol_trial.ecology(ecologies[0].trial, lambda world, t: False)
        first, last = got["series"][0], got["series"][-1]
        assert got["strategies"] == dealt and first["t"] == 0 and max(first["agents"]) - min(first["agents"]) <= 1
        assert sum(first["agents"]) == first["world"] and sum(first["tokens"]) == 400
        assert last["t"] == 12 or sum(a > 0 for a in last["agents"]) <= 1, last
        assert all(p["t"] % 10 == 0 for p in got["series"][:-1])
        assert len(gol_plan.experiment_runs(write(trials_plan("E92", "ecology", [{"name": "grammar", "grid": {
            "run": one, "era": 8, "seed": 1, "strategies": "grammar"}}])))) == 1
        for wrong in (["turtle"], ["turtle", "resident"], "all", ["turtle", "turtle"]):
            refused(lambda: gol_plan.experiment_runs(write(trials_plan("E92", "ecology", [{"name": "x", "grid": {
                "run": one, "era": 8, "seed": 1, "strategies": wrong}}]))), "ecology")

        # A kept world played again is the run that kept it: its settings, its seed and the random state
        # kept with the world, so its next worlds are that run's, and it may keep more of them.
        def again(name, condition, at=6, seeds="7"):
            p = plan(name, seeds=seeds, iterations=8, record={**ARCHIVED, "archive_every": 1}, conditions=[condition])
            p["runs"]["from"] = {"run": one, "at": at, "again": True}
            return write(p)
        replay = gol_plan.experiment_runs(again("E90", {"name": "as it is"}))[0]
        assert replay.run_id != one and replay.lab["from"] == {"run": one, "at": 6, "again": True} and "again" in replay.name
        played_on = plan("E89", seeds="7", iterations=8, record={**ARCHIVED, "archive_every": 1},
                         conditions=[{"name": "as it is"}])
        played_on["runs"]["from"] = {"run": one, "at": 6}
        assert replay.run_id != gol_plan.experiment_runs(write(played_on))[0].run_id
        assert gol_plan.nothing_to_play_on_from(replay) is None
        assert work(replay, 8) == 0
        assert gol_store.archived(replay.run_id) == [6, 7, 8], gol_store.archived(replay.run_id)
        first, second = gol_store.load_archive(one, 8), gol_store.load_archive(replay.run_id, 8)
        for key in ("ids", "tokens", "edges", "brain_ids", "W0", "b0", "rng_keys"):
            assert np.array_equal(first[key], second[key]), key
        other = gol_plan.experiment_runs(again("E90", {"name": "small", "set": {"mutation_numbers": 2}}))[0]
        assert "mutation_numbers" in gol_plan.nothing_to_play_on_from(other)
        assert work(other, 8) != 0 and not os.path.exists(os.path.join(gol_store.run_dir(other.run_id), "meta.json"))
        assert "seed" in gol_plan.nothing_to_play_on_from(gol_plan.experiment_runs(again("E90", {"name": "as it is"}, seeds="8"))[0])
        refused(lambda: gol_plan.experiment_runs(on("E97", **{"from": {"run": source.run_id, "at": 4, "again": False}})), "again")

        refused(lambda: gol_plan.experiment_runs(on("E97", iterations=4)), "end later")
        refused(lambda: gol_plan.experiment_runs(on("E97", **{"from": {"run": source.run_id, "at": 3}})), "archive_every")
        # A world that is not here blocks the run when the lab comes to make it, not when the plan is read:
        # the book reads plans on machines that have no runs.
        for source_at, words in (({"run": "B9-400-s009", "at": 4}, "no run B9-400-s009"),
                                 ({"run": source.run_id, "at": 6}, "kept no world at iteration 6")):
            missing = gol_plan.experiment_runs(on("E97", iterations=12, **{"from": source_at}))[0]
            state = gol_lab._run_state(missing, None)
            assert state["state"] == "blocked" and words in state["reason"], state
        refused(lambda: gol_plan.experiment_runs(on("E97", readout=READOUT)), "no readout")


# ---------------------------------------------------------------------------
# Readouts
# ---------------------------------------------------------------------------

READOUT = {"every": 4, "lags": [4], "eras": [0], "coins": 2, "T": 3}


def test_a_readout_plays_each_check_against_its_past_with_every_coin_both_ways():
    """
    A plan's readout stops each run at every check and plays the world kept
    there against the worlds kept its lags before and the fixed eras before
    it: every coin twice, the later era once in each place, on the later
    era's world for odd coins and the earlier's for even ones. A coin's two
    contests share one deal, and no other coin of any pairing or run has it.
    Each contest waits for its run to keep the world of its check. A readout
    that plays worlds the runs do not keep, or nothing at all, is refused; a
    plan without one is as it was.
    """
    with lab(plan("E91", seeds="1", iterations=8, record=ARCHIVED, readout=READOUT),
             plan("E92", seeds="1", iterations=8, record=ARCHIVED)) as tmp:
        run = gol_plan.experiment_runs("E91")[0]
        assert run.targets == [4, 8] and gol_plan.experiment_runs("E92")[0].targets == [8]
        assert run.run_id == gol_plan.experiment_runs("E92")[0].run_id, "a readout renamed the run"
        trials = gol_plan.readout_trials("E91")
        deal = lambda era, other, coin: gol_plan.deal_seed(run.run_id, era, other, coin)
        played = sorted((t.after, t.trial["a"], t.trial["b"], t.trial["home"], t.trial["seed"]) for t in trials)
        assert played == sorted(
            [(4, 0, 4, 4, deal(4, 0, 1)), (4, 4, 0, 4, deal(4, 0, 1)), (4, 0, 4, 0, deal(4, 0, 2)), (4, 4, 0, 0, deal(4, 0, 2)),
             (8, 4, 8, 8, deal(8, 4, 1)), (8, 8, 4, 8, deal(8, 4, 1)), (8, 4, 8, 4, deal(8, 4, 2)), (8, 8, 4, 4, deal(8, 4, 2)),
             (8, 0, 8, 8, deal(8, 0, 1)), (8, 8, 0, 8, deal(8, 0, 1)), (8, 0, 8, 0, deal(8, 0, 2)), (8, 8, 0, 0, deal(8, 0, 2))]), played
        # Six coins, six deals; another run's coins have others; a seed and the one after it fit a random stream.
        seeds = {t.trial["seed"] for t in trials}
        assert len(seeds) == 6 and all(0 <= s < 2 ** 31 for s in seeds), seeds
        assert not seeds & {gol_plan.deal_seed("another-run", era, other, coin)
                            for era, other in ((4, 0), (8, 4), (8, 0)) for coin in (1, 2)}
        assert all(t.trial["run"] == run.run_id and t.trial["T"] == 3 and t.until == 3 for t in trials)
        assert gol_plan.readout_trials("E92") == []
        assert {s.run_id for s in gol_plan.experiment_work("E91")} == {run.run_id} | {t.run_id for t in trials}

        def write(readout, record=ARCHIVED):
            with open(os.path.join(tmp, "plans", "E93.json"), "w") as f:
                json.dump(plan("E93", seeds="1", iterations=8, record=record, readout=readout), f)

        for readout, record, words in (
                (READOUT, {"checkpoint_every": 2, "heavy_every": 2}, ("archive_every",)),
                ({**READOUT, "every": 3}, ARCHIVED, ("3 is not a world the runs keep",)),
                ({**READOUT, "lags": [], "eras": []}, ARCHIVED, ("at least one",)),
                ({**READOUT, "coins": 0}, ARCHIVED, ("whole numbers",)),
                ({**READOUT, "against": [2]}, ARCHIVED, ("against is not something",))):
            write(readout, record)
            refused(lambda: gol_plan.experiment_runs("E93"), *words)


def test_a_readout_contest_waits_for_its_run_and_is_skipped_if_the_run_dies_first():
    """
    A readout's contest is pending until its run has kept the world of its
    check, then waits its turn ahead of every run, as it is minutes long and
    its run waits at the check; one whose run died out before its check is
    finished unplayed and says so.
    """
    with lab(plan("E91", seeds="1", iterations=8, record=ARCHIVED, readout=READOUT)):
        run = gol_plan.experiment_runs("E91")[0]
        trials = gol_plan.readout_trials("E91")
        assert {gol_lab.run_state(t, None)["state"] for t in trials} == {"pending"}
        assert work(run, 4) == 0
        states = {t.run_id: gol_lab.run_state(t, None)["state"] for t in trials}
        assert all(states[t.run_id] == ("waiting" if t.after == 4 else "pending") for t in trials), states
        queue = gol_lab.jobs(["E91"], gol_lab.snapshot())
        assert [j.spec.run_id for j in queue][-1] == run.run_id, "the run went before its readout"
        assert {j.spec.run_id for j in queue[:-1]} == {t.run_id for t in trials if t.after == 4}
        gol_store.update_meta(run.run_id, status="extinct")
        later = [gol_lab.run_state(t, None) for t in trials if t.after == 8]
        assert all(s["state"] == "done" and "ended at iteration 4" in s["skipped"] for s in later), later
        status = gol_lab.status()["experiments"]["E91"]
        assert sum(bool(r["skipped"]) for r in status["runs"]) == len(later)


def test_the_lab_plays_a_readout_at_every_check_before_the_run_goes_on():
    """
    Queued and left alone, a run with a readout stops at each check, the lab
    plays that check's contests, and only then takes the run on; at the end
    every contest has its result, and the readout reads them as the later
    era's score with its band, for each check and earlier era.
    """
    import gol_readout
    with lab(plan("E91", seeds="1", iterations=8, record=ARCHIVED, readout=READOUT)):
        run = gol_plan.experiment_runs("E91")[0]
        trials = gol_plan.readout_trials("E91")
        gol_lab.request(run="E91", workers=1)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            assert gol_lab.run_lab() == 0
        status = gol_lab.status()["experiments"]["E91"]
        assert status["state"] == "finished", status
        with open(os.path.join(gol_store.run_dir(run.run_id), "provenance.json")) as f:
            sessions = [(s["from"], s["exit"]) for s in json.load(f)["sessions"]]
        assert sessions == [(0, "target"), (4, "target")], sessions
        started = [line.split("  started ")[1].split(" at ")[0] for line in log.getvalue().splitlines()
                   if "  started " in line]
        resumed = started.index(run.run_id, 1)
        assert set(started[1:resumed]) == {t.run_id for t in trials if t.after == 4}, started
        assert set(started[resumed + 1:]) == {t.run_id for t in trials if t.after == 8}, started
        for t in trials:
            with open(os.path.join(gol_store.run_dir(t.run_id), "result.json")) as f:
                result = json.load(f)["result"]
            assert 1 <= len(result["shares"]) <= 3, result

        rows = gol_readout.summary("E91")[run.run_id]
        assert [(r["era"], r["against"], r["coins"], r["contests"]) for r in rows] == \
            [(4, 0, 2, 4), (8, 0, 2, 4), (8, 4, 2, 4)], rows
        assert all(0 <= r["low"] <= r["score"] <= r["high"] <= 1 for r in rows), rows
        assert status["readout"] == {"plan": gol_plan.readout_of("E91"), "runs": gol_readout.summary("E91")}


def test_a_readout_contest_goes_first_even_on_one_worker_and_even_if_a_run_looks_quicker():
    """
    Round 4 (12 December 2026): kept to one worker, the lab plays an experiment's quickest jobs first,
    and its prediction put a fresh world below a contest, so the contests of a finished world waited
    behind the next world, and behind every world after it. A contest that can be played goes first.
    """
    with lab(plan("E91", seeds="1..2", iterations=8, record=ARCHIVED, readout=READOUT, workers=1)):
        first = gol_plan.experiment_runs("E91")[0]
        assert work(first, 4) == 0
        real = gol_lab.predict

        def runs_look_quick(config, iterations, known, frames=False):
            got = dict(real(config, iterations, known, frames=frames))
            got["seconds"] = 1.0 if config.get("checkpoint_every") else 1000.0
            return got

        with mock.patch.object(gol_lab, "predict", runs_look_quick):
            order = [j.spec.trial is not None for j in gol_lab.jobs(["E91"], "x")]
        assert order[0] and order == sorted(order, reverse=True), order


def test_a_readout_scores_the_later_era_from_either_place():
    """
    A contest's result is place B's share; the readout scores the later era,
    whichever place it had, and averages each coin's two contests. A coin with
    one contest played, or with one whose world died out, does not count. One
    coin's spread is taken from all the run's pairings of one kind at once:
    those one lag back, and those against one fixed era, each on their own.
    """
    import gol_readout
    assert gol_readout.spread([[0.5], [1.0]]) is None, "no pairing with two coins: no spread to measure"
    assert abs(gol_readout.spread([[0.0, 1.0], [0.5, 0.5, 0.5]]) - (0.5 / 3) ** 0.5) < 1e-12
    with lab(plan("E91", seeds="1", iterations=4, record=ARCHIVED, readout={**READOUT, "lags": [], "eras": [0]})):
        run = gol_plan.experiment_runs("E91")[0]
        coin = {gol_plan.deal_seed(run.run_id, 4, 0, k): k for k in (1, 2)}
        shares = {(0, 4, 1): 0.9, (4, 0, 1): 0.3, (0, 4, 2): 1.0, (4, 0, 2): 0.0}

        def write(played):
            for t in gol_plan.readout_trials("E91"):
                key = (t.trial["a"], t.trial["b"], coin[t.trial["seed"]])
                if key in played:
                    os.makedirs(gol_store.run_dir(t.run_id), exist_ok=True)
                    gol_store.write_json(os.path.join(gol_store.run_dir(t.run_id), "result.json"),
                                         {"trial": t.trial, "result": {"share": played[key]}})

        # One contest of each coin: no coin is whole, so the pairing has nothing to say yet.
        write({k: v for k, v in shares.items() if k[0] == 0})
        assert gol_readout.summary("E91").get(run.run_id, []) == []
        # Coin 2's other contest died out: only coin 1 counts, and with one coin the widest spread stands in.
        write({(4, 0, 1): 0.3, (4, 0, 2): None})
        [row] = gol_readout.summary("E91")[run.run_id]
        assert row["coins"] == 1 and row["contests"] == 3 and abs(row["score"] - 0.8) < 1e-12, row
        assert row["low"] == 0.0 and row["high"] == 1.0 and not row["measured"], row
        write(shares)
        [row] = gol_readout.summary("E91")[run.run_id]
        # Coin 1: 0.9 in place B and 1 - 0.3 in place A, so 0.8; coin 2: 1.0 and 1 - 0.0, so 1.0.
        # One coin's spread is then 0.1 * sqrt(2), its standard error over two coins 0.1.
        assert row["coins"] == 2 and row["contests"] == 4 and abs(row["score"] - 0.9) < 1e-12, row
        assert row["high"] == 1.0 and abs(row["low"] - 0.7) < 1e-4 and row["measured"], row
    # Pairings one lag back share a spread, and so do those against one fixed era, each kind apart: the
    # pairings against era 0, won outright, do not narrow the band of those one lag back.
    assert gol_readout.kind(READOUT, 8, 4) == ("lag", 4) and gol_readout.kind(READOUT, 8, 0) == ("era", 0)
    assert gol_readout.kind(READOUT, 4, 0) == ("lag", 4), "a pairing that is both counts with its lag"
    with lab(plan("E91", seeds="1", iterations=8, record=ARCHIVED, readout=READOUT)):
        run = gol_plan.experiment_runs("E91")[0]
        coin = {gol_plan.deal_seed(run.run_id, era, other, k): k
                for era, other in ((4, 0), (8, 4), (8, 0)) for k in (1, 2)}
        for t in gol_plan.readout_trials("E91"):
            a, b, k = t.trial["a"], t.trial["b"], coin[t.trial["seed"]]
            later_is_b = b > a
            # Against era 0 from check 8 the later era holds everything; one lag back, coin 1 wins and coin 2 loses.
            score = 1.0 if (max(a, b), min(a, b)) == (8, 0) else float(k == 1)
            os.makedirs(gol_store.run_dir(t.run_id))
            gol_store.write_json(os.path.join(gol_store.run_dir(t.run_id), "result.json"),
                                 {"trial": t.trial, "result": {"share": score if later_is_b else 1.0 - score}})
        rows = {(r["era"], r["against"]): r for r in gol_readout.summary("E91")[run.run_id]}
        assert (rows[(8, 0)]["low"], rows[(8, 0)]["score"], rows[(8, 0)]["high"]) == (1.0, 1.0, 1.0), rows[(8, 0)]
        for pair in ((4, 0), (8, 4)):
            assert (rows[pair]["low"], rows[pair]["score"], rows[pair]["high"]) == (0.0, 0.5, 1.0), rows[pair]


# ---------------------------------------------------------------------------
# Screens
# ---------------------------------------------------------------------------

def screen_plan(name, worlds=4, budget_hours=None, forced=None, references=None, iterations=3):
    """A screen of tiny worlds, drawn on the tiny baseline written as B1 (screen_lab)."""
    screen = {"sampler": 1, "seed": 1, "worlds": worlds, "tokens": 400, "iterations": iterations,
              "record": {"checkpoint_every": 1, "heavy_every": 1}}
    if budget_hours is not None:
        screen["budget_hours"] = budget_hours
    if forced:
        screen["forced"] = forced
    if references:
        screen["references"] = references
    return {"id": name, "title": name, "thesis": {}, "screen": screen}


@contextlib.contextmanager
def screen_lab(*plans):
    """A lab whose B1 is the tiny baseline, as a screen's worlds are B1 changed as drawn."""
    with lab(*plans) as tmp:
        with open(os.path.join(tmp, "plans", "B1.json"), "w") as f:
            json.dump({"id": "B1", "settings": TINY}, f)
        yield tmp


def test_a_screen_may_keep_few_frames_count_its_lines_and_read_out_its_worlds():
    """
    Round 4's way of recording (the plan of 10 December 2026): a frame only every so many games, the
    lines of descent counted by the engine, and a readout of contests between each world's kept eras,
    as an ordinary plan has. Each world stops at every check; its contests count no lines; a readout
    that asks for worlds not kept is refused.
    """
    plan = screen_plan("E91", worlds=2, iterations=8)
    plan["screen"]["record"] = {"checkpoint_every": 2, "heavy_every": 2, "archive_every": 2, "frames_every": 2,
                                "lines": True}
    plan["screen"]["readout"] = READOUT
    with screen_lab(plan):
        runs = gol_plan.experiment_runs("E91")
        assert len(runs) == 2
        for run in runs:
            assert run.config["record_lines"] is True and run.config["export_every"] == 2
            assert run.record.get("frames_every") == 2
            assert run.targets == [4, 8]
        trials = gol_plan.readout_trials("E91")
        assert trials and all("record_lines" in t.config and not t.config["record_lines"] for t in trials)
        assert {t.after for t in trials} == {4, 8}
    plan["screen"]["readout"] = {**READOUT, "every": 3}
    with screen_lab(plan):
        try:
            gol_plan.experiment_runs("E91")
            gol_plan.readout_trials("E91")
        except gol_plan.LabError as e:
            assert "not a world the runs keep" in str(e)
        else:
            raise AssertionError("a readout of worlds not kept was let through")


def test_a_screen_draws_its_worlds_by_its_rules():
    """
    Switches on in half the worlds, numbers at their default in three of four, messages and noise
    absent in one of ten; every draw a world the engine plays, as plain values of B1's own types,
    none restating B1, none forced off, and no two the same world.
    """
    import gol_screen
    base = gol_plan.baseline("B1")
    forced = {"keep_home": [0.5], "allow_gifting": [True]}
    n = 2000
    worlds = [gol_screen.draw(1, 7, i, forced)[0] for i in range(1, n + 1)]
    full = [gol_screen.full(w) for w in worlds]
    share = lambda key, test: sum(1 for w in full if test(w[key])) / n
    assert 0.45 < share("allow_revolutions", lambda v: v) < 0.55
    assert 0.45 < share("mend_on_death", lambda v: v) < 0.55
    assert 0.70 < share("incumbency", lambda v: v == 1.0) < 0.80
    assert 0.70 < share("hidden_layers", lambda v: v == [16]) < 0.80
    assert 0.07 < share("message_amount", lambda v: v == 0) < 0.13
    assert 0.07 < share("random_input_amount", lambda v: v == 0) < 0.13
    assert 0.13 < share("redistribution", lambda v: v == "uniform") < 0.20
    assert not any(w["keep_home"] == 0.5 or w["allow_gifting"] for w in full)
    for w in worlds:
        assert not any(k in base and v == base[k] for k, v in w.items()), w
        for k, v in w.items():
            assert type(v) is type(base[k]), (k, v)
        SimConfig.from_dict({**base, **w, "seed": 1}, stored=False)
    # Dependent settings only where they matter: no two names for one world.
    assert all(not w.get("buy_life") for w in full if w["max_age"] == 0)
    assert all(w["mix_mates"] == "any" for w in full if not w["mix_at_birth"])
    assert all(w["link_steering"] == "random" and w["link_consent"] == "mutual"
               for w in full if w["link_search"] == "off")
    assert all(not w["message_prepass"] and w["self_message"] == "own"
               for w in full if w["message_amount"] == 0)
    assert len({json.dumps(w, sort_keys=True) for w in worlds}) == n


def test_the_link_watch_finds_each_follow_up_world_in_round_3():
    """
    research/tools/watch_links.py sets a follow-up run's links against the round-3 world it plays again:
    the condition's name says which (a draw played a token at a time says weakest or strongest first).
    """
    path = os.path.join(runner.ROOT, "research", "tools", "watch_links.py")
    spec = importlib.util.spec_from_file_location("watch_links", path)
    watch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(watch)
    assert watch.world_of("s3042") == ("E40", 3042)
    assert watch.world_of("s4002 weakest first") == ("E41", 4002)
    assert watch.world_of("s4006 strongest first") == ("E42", 4006)


def test_the_third_sampler_keeps_every_worlds_links_in_check():
    """
    The third sampler draws as the second does, but a world whose links may be kept by payment has
    links that hold a token as well (the author, 2026-11-09: one of the rules that limits the links must
    be on), so no world it draws can hold more links than tokens. Where links are kept only by the
    tokens that cross them, whether they hold a token is still drawn.
    """
    import gol_screen
    n = 400
    worlds = [gol_screen.full(gol_screen.draw(3, 7, i)[0], 3) for i in range(1, n + 1)]
    paid = [w for w in worlds if w["link_upkeep"] != "off"]
    assert paid and all(w["link_token"] for w in paid), "a world could keep links by payment alone"
    used = [w["link_token"] for w in worlds if w["link_upkeep"] == "off"]
    assert True in used and False in used, "links that tokens must cross no longer draw whether they hold one"
    assert {s[0] for s in gol_screen.space(3)} == {s[0] for s in gol_screen.space(2)}
    # The second sampler is as it was: round 3 can be drawn again world for world.
    assert any(not w["link_token"] and w["link_upkeep"] != "off"
               for w in (gol_screen.full(gol_screen.draw(2, 7, i)[0], 2) for i in range(1, n + 1)))


def test_the_fourth_sampler_draws_every_setting_but_those_it_names():
    """
    Round 4 (the plan of 10 December 2026): every rule the engine has is drawn, but those the sampler's
    comment names as left at B1's value, so that a setting added later has to be decided on here. Each
    world is one the engine runs; every value of every drawn setting comes up; what applies only beside
    another keeps B1's value elsewhere; the lapsing of links follows the game and the network; and the
    earlier samplers draw what they drew.
    """
    import gol_config
    import gol_screen
    left = {"exchange_messages", "random_decisions", "tokens_created_per_phase", "source", "sink",
            "prune_after", "inactive_window", "incumbency", "birth_links", "prune_needs", "keep_home",
            "max_age", "min_child", "child_floor", "buy_life", "proto",
            "locks"}                    # added after round 4 was drawn (12 December 2026)
    drawn = {s[0] for s in gol_screen.space(4)}
    assert set(gol_config.MECHANICS) - left <= drawn, sorted(set(gol_config.MECHANICS) - left - drawn)
    assert not left & drawn
    base = gol_plan.baseline("B1")
    n = 400
    worlds = [gol_screen.draw(4, 11, i)[0] for i in range(1, n + 1)]
    full = [gol_screen.full(w, 4) for w in worlds]
    for w in worlds:
        SimConfig.from_dict({**base, **w, "seed": 1}, stored=False)
    for setting in gol_screen.space(4):
        name = setting[0]
        seen = {json.dumps(f[name]) for f in full}
        every = {json.dumps(v) for v in gol_screen.values_of(setting)}
        if setting[1] == "level":
            every.discard(json.dumps(gol_screen.values_of(setting)[0]))
        elif setting[1] == "fixed":
            every = {json.dumps(gol_screen.values_of(setting)[-1])}
        if name == "islands":                       # true, or the table of the switches that differ
            seen = {"false" if v == "false" else "true" for v in seen}
        assert every <= seen, f"{name}: {sorted(every - seen)} never drawn"
    assert all(w["prune_after"] == "never" for w in worlds if w.get("network") == "fixed")
    assert all(w["prune_after"] == "reproduction" for w in worlds if w.get("game") is False)
    assert all("prune_after" not in w for w in worlds if w.get("game", True) and w.get("network", "free") == "free")
    for f in full:
        if not f["game"]:
            assert f["contest"] == "largest" and f["pool"] == "off" and not f["islands"] and not f["sense_last_game"]
        if f["network"] == "fixed":
            assert not f["allow_gifting"] and f["link_search"] == "off" and f["cull"] == "largest"
        if f["islands"] is False:
            assert all(f[f"islands.{k}"] == v[0] for k, v in gol_config.ISLAND_SWITCHES.items())
    assert 0.05 < sum(not f["game"] for f in full) / n < 0.16
    assert {w["n_nodes"] for w in full} == {0, 50, 200}
    # The second and third samplers draw what they drew.
    assert gol_screen.draw(3, 7, 5) == gol_screen.draw(3, 7, 5) and "islands.births" not in gol_screen.full({}, 3)


def test_the_second_sampler_draws_the_authors_choices():
    """
    The author's walkthrough of 2026-10-24: tanh brains of three to five layers, mixing in one world
    of three with parents as mates, coalitions only in the largest-stake game, a paying mate only
    with mixing, where upkeep goes only with upkeep, the cap off in three worlds of four, founders
    drawn; and nothing the walkthrough fixed at B1's value is drawn at all. The first sampler's
    worlds are what they were.
    """
    import gol_screen
    base = gol_plan.baseline("B1")
    n = 2000
    worlds = [gol_screen.draw(2, 7, i)[0] for i in range(1, n + 1)]
    full = [gol_screen.full(w, 2) for w in worlds]
    share = lambda key, test: sum(1 for w in full if test(w[key])) / n
    assert all(w["hidden_activation"] == "tanh" for w in full)
    assert all(3 <= len(w["hidden_layers"]) <= 5 and len(set(w["hidden_layers"])) == 1
               and w["hidden_layers"][0] in (16, 32, 50) for w in full)
    assert 0.29 < share("mix_at_birth", lambda v: v) < 0.38
    assert all(w["mix_mates"] == ("parents" if w["mix_at_birth"] else "any") for w in full)
    assert all(not w["mate_pays"] for w in full if not w["mix_at_birth"])
    assert all(not w["allow_revolutions"] for w in full if w["contest"] == "lottery")
    assert all(w["upkeep_to"] == "end" for w in full if w["link_upkeep"] == "off")
    assert 0.70 < share("valence", lambda v: v == 0) < 0.80
    assert {w["n_nodes"] for w in full} == {0, 150, 600}
    assert {w["redistribution"] for w in full} == {"uniform", "poorest", "newborns", "parents", "children",
                                                  "local"}
    drawn = {s[0] for s in gol_screen.space(2)}
    for fixed in ("incumbency", "keep_home", "max_age", "min_child", "birth_links", "prune_needs",
                  "prune_after", "inactive_window", "child_floor", "buy_life", "proto"):
        assert fixed not in drawn, f"the second sampler draws {fixed}, which the author fixed"
    for w in worlds:
        SimConfig.from_dict({**base, **w, "seed": 1}, stored=False)
    # Round 1's fifty worlds, as its judgement recorded them, are drawn again exactly.
    with open(os.path.join(runner.ROOT, "research", "screen", "E38.json")) as f:
        round_1 = [w for w in json.load(f)["worlds"] if w.get("drawn")]
    assert len(round_1) == 50
    for w in round_1:
        assert gol_screen.draw(1, 1, w["seed"] - 1000)[0] == w["set"], w["id"]


def test_a_screened_world_carries_its_own_founders_and_a_withdrawn_round_never_runs():
    """
    A drawn world-level setting belongs to its world, which is a condition of its own; a plan
    withdrawn unplayed stays readable, shows as withdrawn with its reason, and the lab neither
    queues nor plays it.
    """
    second = screen_plan("E91", worlds=6)
    second["screen"]["sampler"] = 2
    withdrawn = screen_plan("E92", worlds=2)
    withdrawn["withdrawn"] = "Withdrawn unplayed, for a test."
    with screen_lab(second, withdrawn):
        for spec, draw in zip(gol_plan.experiment_runs("E91"), gol_plan.screen_draws("E91")):
            assert spec.config["n_nodes"] == draw["set"].get("n_nodes", 0)
            assert "n_nodes" not in spec.lab["set"]
        assert gol_plan.experiment_runs("E92"), "a withdrawn plan's worlds are still on record"
        refused(lambda: gol_lab.request(run="E92"), "withdrawn")
        status = gol_lab.status()["experiments"]["E92"]
        assert status["state"] == "withdrawn" and "for a test" in status["reason"], status
        assert gol_lab.jobs(["E92"], None) == []


def test_a_screen_keeps_its_worlds_as_it_grows_and_names_them_for_what_they_are():
    """
    Each world is drawn from its own hash, so a round grown by more worlds keeps the ones it had,
    with the same names; a round's worlds are runs of B1 changed as drawn, its references runs of
    their own baselines, and every one carries the round's budget.
    """
    with screen_lab(screen_plan("E91", worlds=5, budget_hours=2, references={"B9": 1}),
                    screen_plan("E92", worlds=8)):
        five = gol_plan.experiment_runs("E91")
        eight = gol_plan.experiment_runs("E92")
        assert [s.run_id for s in five[:5]] == [s.run_id for s in eight[:5]]
        assert [s.lab["seed"] for s in eight] == list(range(1001, 1009))
        assert all(s.run_id.startswith("B1-400-") and s.lab["baseline"] == "B1" for s in five[:5])
        assert five[5].run_id == "B9-400-s1901" and five[5].lab["baseline"] == "B9"
        assert all(s.budget == 7200.0 for s in five) and all(s.budget is None for s in eight)
        draws = gol_plan.screen_draws("E91")
        assert [s.lab["set"] for s in five[:5]] == [d["set"] for d in draws]


def test_a_screen_that_says_what_no_screen_reads_is_refused():
    with screen_lab({"id": "E91", "title": "E91", "thesis": {},
                     "screen": {**screen_plan("E91")["screen"], "worldz": 3}},
                    {"id": "E92", "title": "E92", "thesis": {}},
                    screen_plan("E93", forced={"no_such_setting": [1]})):
        refused(lambda: gol_plan.experiment_runs("E91"), "worldz")
        refused(lambda: gol_plan.experiment_runs("E92"), "runs, its trials or its screen")
        refused(lambda: gol_plan.experiment_runs("E93"), "no_such_setting")


def test_a_world_past_its_budget_stops_as_too_slow_and_is_finished():
    """
    A screen's world may take no longer than its budget: past it, the worker stops it as too slow,
    the lab counts it finished and never plays it again, and the Book tab says so.
    """
    with screen_lab(screen_plan("E91", worlds=1, budget_hours=1e-9)):
        gol_lab.request(run="E91")
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        spec = gol_plan.experiment_runs("E91")[0]
        assert gol_store.load_meta(spec.run_id)["status"] == "too_slow"
        sessions = json.load(open(os.path.join(gol_store.run_dir(spec.run_id), "provenance.json")))["sessions"]
        assert sessions[-1]["exit"] == "too slow" and sessions[-1]["budget"] > 0
        status = gol_lab.status()["experiments"]["E91"]
        assert status["state"] == "finished", status
        assert status["runs"][0]["slowAt"] is not None and status["done"] == status["total"]
        gol_lab.request(run="E91")
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        again = json.load(open(os.path.join(gol_store.run_dir(spec.run_id), "provenance.json")))["sessions"]
        assert len(again) == len(sessions)


def open_round(name, worlds=6, iterations=12, after=4, audit=0):
    """A screen played in turn whose worlds draw their size, count their lines and may settle."""
    p = screen_plan(name, worlds=worlds, iterations=iterations)
    p["screen"].update(tokens={"from": 1000, "to": 3000}, in_turn=True, workers=2,
                       record={"checkpoint_every": 2, "heavy_every": 2, "archive_every": 2, "frames_every": 2,
                               "lines": True},
                       settle={"after": after, **({"audit": audit} if audit else {})})
    return p


def test_an_open_round_draws_each_world_its_size_and_plays_its_worlds_in_turn():
    """
    Round 4 as the author asked on 11 December 2026: each world draws its own size, in whole thousands
    from the first to the last of the plan's range, without touching the draw of its settings; the
    worlds are offered in the order of the draw, as many as may play at once, so that those finished at
    any time are the first of the draw; and a round whose worlds draw their size plays no references.
    """
    with screen_lab(open_round("E91", worlds=30), screen_plan("E92", worlds=30),
                    {**open_round("E93"), "screen": {**open_round("E93")["screen"], "references": {"B9": 1}}},
                    {**open_round("E94"), "screen": {**open_round("E94")["screen"], "workers": None}}):
        drawn, fixed = gol_plan.screen_draws("E91"), gol_plan.screen_draws("E92")
        assert [d["set"] for d in drawn] == [d["set"] for d in fixed]
        sizes = [d["tokens"] for d in drawn]
        assert set(sizes) == {1000, 2000, 3000}, sizes
        specs = gol_plan.experiment_runs("E91")
        assert [s.config["total_tokens"] for s in specs] == sizes
        assert [j.spec.condition for j in gol_lab.jobs(["E91"], "x")] == ["world 1", "world 2"]
        assert work(specs[0], specs[0].until) == 0
        assert [j.spec.condition for j in gol_lab.jobs(["E91"], "x")] == ["world 2", "world 3"]
        refused(lambda: gol_plan.experiment_runs("E93"), "reference")
        refused(lambda: gol_plan.experiment_runs("E94"), "workers")


def test_a_world_ends_itself_once_its_lines_change_no_faster_than_chance():
    """
    An open round's world plays to its plan's `after` and then, kept world by kept world, as long as its
    lasting lines over the second half of the run so far changed faster than chance gives them
    (gol_settle.py); once they do not, it ends as settled and the lab counts it done. Every audit-th
    world plays to the end whatever its lines do.
    """
    import gol_settle
    with screen_lab(open_round("E91", worlds=6, iterations=16, after=4, audit=3)):
        specs = gol_plan.experiment_runs("E91")
        assert [("settle" in s.lab) for s in specs] == [True, True, False, True, True, False]
        assert specs[0].lab["settle"] == {"after": 4, "every": 2}
        gol_lab.request(run="E91")
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        status = gol_lab.status()["experiments"]["E91"]
        assert status["state"] == "finished", status
        settled = 0
        for spec, shown in zip(specs, status["runs"]):
            meta = gol_store.load_meta(spec.run_id)
            config = gol_store.load_config(spec.run_id)
            in_place = not config.mutate_on_replication
            end = meta["iteration"]
            if meta["status"] == "extinct":
                continue
            # Every check it went on at had lines that changed faster than chance.
            for at in range(4, end, 2):
                got = gol_settle.reading(spec.run_id, at, 2, in_place)
                assert "settle" not in spec.lab or got["changes"] > got["chance"], (spec.condition, at, got)
            if meta["status"] == gol_settle.SETTLED:
                settled += 1
                got = gol_settle.reading(spec.run_id, end, 2, in_place)
                assert "settle" in spec.lab and end >= 4 and got["changes"] <= got["chance"], got
                assert shown["settledAt"] == end and shown["state"] == "done", shown
            else:
                assert end == 16, (spec.condition, meta["status"], end)
        assert settled, "no world settled: the test shows nothing"


def test_a_run_moved_to_a_disk_that_is_not_there_is_blocked_not_made_again():
    """A run whose folder is a link to a disk that is not mounted is blocked, and the worker refuses it."""
    with lab(plan("E91", seeds="1")) as tmp:
        spec = gol_plan.experiment_runs("E91")[0]
        os.symlink(os.path.join(tmp, "elsewhere", spec.run_id), gol_store.run_dir(spec.run_id))
        state = gol_lab.run_state(spec, None)
        assert state["state"] == "blocked" and "not mounted" in state["reason"], state
        assert gol_lab.jobs(["E91"], "x") == []
        assert work(spec, 2) == gol_lab.EXIT_REFUSED


def test_a_run_on_a_drive_that_fails_is_blocked_and_the_lab_plays_the_rest():
    """
    A drive that sleeps, fails or turns read-only under a moved run answers with errors, not with
    nothing (2026-10-29: input/output errors stopped the lab and every run it played). Such a run is
    blocked while it cannot be read, the lab plans the others, and the costs are fitted without it.
    """
    import errno
    import gol_costs
    with lab(plan("E91", seeds="1..2", iterations=4)) as tmp:
        one, two = gol_plan.experiment_runs("E91")
        assert work(one, 4) == 0
        real_meta, real_rows = gol_store.load_meta, gol_costs.tail_rows

        def failing_meta(run_id):
            if run_id == one.run_id:
                raise OSError(errno.EIO, "Input/output error")
            return real_meta(run_id)

        def failing_rows(path, count=400):
            if one.run_id in path:
                raise OSError(errno.EIO, "Input/output error")
            return real_rows(path, count)

        gol_store.load_meta, gol_costs.tail_rows = failing_meta, failing_rows
        try:
            state = gol_lab.run_state(one, None)
            assert state["state"] == "blocked" and "cannot be read now" in state["reason"], state
            assert [j.spec.run_id for j in gol_lab.jobs(["E91"], "x")] == [two.run_id]
            gol_costs.fit_costs()
        finally:
            gol_store.load_meta, gol_costs.tail_rows = real_meta, real_rows


def test_a_record_that_ends_in_empty_bytes_does_not_stop_the_lab():
    """
    A computer that goes down while a run writes can leave a run of NUL bytes at the end of the run's
    record (2026-12-05: two worlds of Experiment 48, and the lab then fell over every time it was
    started). Such a line is no row: the costs are fitted without it, and the run goes on from its
    checkpoint with a record that is whole again.
    """
    import gol_costs
    import gol_record
    with lab(plan("E91", seeds="1", iterations=8)):
        (one,) = gol_plan.experiment_runs("E91")
        assert work(one, 4) == 0
        path = gol_record.stats_path(one.run_id)
        rows = gol_record.read_stats(one.run_id)
        assert rows, "the plan records statistics"
        with open(path, "ab") as f:
            f.write(b"\x00" * 2593)
        assert len(gol_costs.tail_rows(path)) == len(rows)
        gol_costs.fit_costs()
        assert work(one, 8) == 0
        after = gol_record.read_stats(one.run_id)
        assert after[:len(rows)] == rows and after[-1]["iteration"] == 7, (len(rows), len(after))


def test_a_run_moved_away_is_remembered_and_done_without_its_disk():
    """
    Moved to another disk and done, a run stays done when the disk is unplugged, and is not read again
    while it is there (the author, 2026-10-29: a finished world only waits to be analysed). One moved
    away before it was done is blocked while its disk is away: only the disk can carry it on.
    """
    with lab(plan("E91", seeds="1..2", iterations=4)) as tmp:
        done, unfinished = gol_plan.experiment_runs("E91")
        assert work(done, 4) == 0 and work(unfinished, 2) == 0
        disk = os.path.join(tmp, "drive")
        for spec in (done, unfinished):
            folder = gol_store.run_dir(spec.run_id)
            shutil.move(folder, os.path.join(disk, spec.run_id))
            os.symlink(os.path.join(disk, spec.run_id), folder)
        assert sorted(gol_lab.remember_moved([done.run_id, unfinished.run_id, "B9-400-s999"])) == \
            sorted([done.run_id, unfinished.run_id])
        real = gol_store.load_meta
        gol_store.load_meta = lambda run_id: (_ for _ in ()).throw(AssertionError(f"{run_id} read again"))
        try:
            assert gol_lab.run_state(done, None)["state"] == "done"
        finally:
            gol_store.load_meta = real
        os.rename(disk, disk + ".unplugged")
        assert gol_lab.run_state(done, None) == {"state": "done", "iteration": 4, "status": "stopped",
                                                 "checkpoint": 4}
        blocked = gol_lab.run_state(unfinished, None)
        assert blocked["state"] == "blocked" and "not mounted" in blocked["reason"], blocked
        assert gol_lab.jobs(["E91"], "x") == []


def _mover():
    """research/tools/move_finished_runs.py, which cron runs while the lab plays."""
    spec = importlib.util.spec_from_file_location(
        "move_finished_runs", os.path.join(runner.ROOT, "research", "tools", "move_finished_runs.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_finished_run_moves_to_another_disk_while_the_lab_plays():
    """
    The mover takes only a run the lab is done with and nobody is advancing, and leaves a link to a checked
    copy in its place, the two trading places in one step (the author, 2026-11-09: the automatic mover to
    Speicher2); the run is then remembered as done. A move cut short is finished the next time.
    """
    mover = _mover()
    with lab(plan("E91", seeds="1..2", iterations=4)) as tmp:
        done, unfinished = gol_plan.experiment_runs("E91")
        assert work(done, 4) == 0 and work(unfinished, 2) == 0
        disk = os.path.join(tmp, "drive")
        os.makedirs(disk)
        folder = gol_store.run_dir(done.run_id)
        assert mover.move_finished(unfinished, disk) is None                    # the lab has more to do with it
        with gol_store.hold(done.run_id):                                      # a worker is advancing it
            assert "being played" in mover.move_finished(done, disk)
        files = mover._files(folder)
        assert "moved" in mover.move_finished(done, disk)
        assert os.path.islink(folder) and os.path.realpath(folder) == os.path.realpath(os.path.join(disk, done.run_id))
        assert mover._files(folder) == files and not os.path.lexists(folder + ".moving")
        assert gol_lab.run_state(done, None) == {"state": "done", "iteration": 4, "status": "stopped",
                                                 "checkpoint": 4}
        assert mover.move_finished(done, disk) is None                          # moved already
        # Cut short after the swap, the folder set aside is removed the next time; a link never swapped in, too.
        os.makedirs(folder + ".moving")
        mover.tidy(folder)
        assert not os.path.lexists(folder + ".moving") and os.path.islink(folder)
        other = gol_store.run_dir(unfinished.run_id)
        os.symlink(os.path.join(disk, unfinished.run_id), other + ".moving")
        mover.tidy(other)
        assert not os.path.lexists(other + ".moving") and os.path.isdir(other) and not os.path.islink(other)


def test_trials_already_played_stay_finished_while_their_source_is_away():
    """
    A plan of trials reads each source run's settings, and the source may move to a drive that is
    unplugged later. Every trial played keeps those settings in its own record, so the plan reads
    them there and the experiment stays finished (2026-10-29); one not played yet still needs its source.
    """
    with lab(plan("E91", seeds="1", iterations=4, record=ARCHIVED)) as tmp:
        assert work(gol_plan.experiment_runs("E91")[0], 4) == 0
        p = trials_plan("E92", "contest", CONTESTS)
        with open(os.path.join(tmp, "plans", "E92.json"), "w") as f:
            json.dump(p, f)
        gol_lab.request(run="E92")
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        before = [(s.run_id, gol_plan.what_it_is(s.config)) for s in gol_plan.experiment_runs("E92")]
        source = gol_store.run_dir("B9-400-s001")
        shutil.move(source, os.path.join(tmp, "unplugged"))
        os.symlink(os.path.join(tmp, "elsewhere", "B9-400-s001"), source)
        assert [(s.run_id, gol_plan.what_it_is(s.config)) for s in gol_plan.experiment_runs("E92")] == before
        assert gol_lab.status()["experiments"]["E92"]["state"] == "finished"
        p["trials"]["sets"][0]["grid"]["seed"] = [17, 18]            # a trial not yet played
        with open(os.path.join(tmp, "plans", "E92.json"), "w") as f:
            json.dump(p, f)
        refused(lambda: gol_plan.experiment_runs("E92"), "not mounted")


def test_an_experiment_that_cannot_be_read_holds_up_no_other():
    """
    Trials whose world sits on a disk that is not mounted cannot be read: the lab passes that
    experiment over, says why in its panel and its log, and plays the rest of the queue.
    """
    with lab(plan("E90", seeds="1", iterations=4, record=ARCHIVED), plan("E91", seeds="2", iterations=2),
             trials_plan("E92", "invasion", CONTROLS)) as tmp:
        assert work(gol_plan.experiment_runs("E90")[0], 4) == 0
        gol_lab.request(run="E92")
        gol_lab.request(run="E91")
        # Then its world is moved to another disk, which is not mounted when the lab starts.
        source = gol_store.run_dir("B9-400-s001")
        shutil.move(source, os.path.join(tmp, "unplugged"))
        os.symlink(os.path.join(tmp, "elsewhere", "B9-400-s001"), source)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            assert gol_lab.run_lab() == 0
        status = gol_lab.status()["experiments"]
        assert status["E91"]["state"] == "finished", status["E91"]
        assert status["E92"]["state"] == "invalid" and "not mounted" in status["E92"]["reason"], status["E92"]
        assert "passed over E92" in said.getvalue(), said.getvalue()


def test_a_screens_worlds_are_listed_in_its_chapter():
    """The book lists every world a screen draws, what differs from B1, and what was forced off."""
    import book_fill
    with screen_lab(screen_plan("E91", worlds=3, forced={"allow_gifting": [True]})):
        text = book_fill.screen("pages/x.md", "E91", gol_plan.read_plan("E91"))
        assert "**3 worlds**" in text and "Forced off in this round" in text
        assert text.count("| `B1-400-") == 3, text


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

def test_a_worker_imports_only_its_snapshot():
    """
    A worker that found its engine somewhere other than beside it would run
    today's code under a snapshot's name. It refuses — and one where it should
    be records the snapshot's hash and commit in the run's provenance.
    """
    with lab(plan("E91", seeds="1", iterations=1)) as tmp:
        spec = gol_plan.experiment_runs("E91")[0]
        assert work(spec, 1) == 0
        with open(os.path.join(gol_store.run_dir(spec.run_id), "provenance.json")) as f:
            session = json.load(f)["sessions"][0]
        assert session["engine"]["hash"] == gol_lab.engine_hash()
        assert session["engine"]["commit"] == "test-commit"
        assert session["exit"] == "target" and session["to"] == 1
        assert session["environment"]["threads"]["OPENBLAS_NUM_THREADS"] == "1", \
            "a worker has to keep the matrix library to one thread"

        alone = os.path.join(tmp, "alone")
        os.makedirs(alone)
        shutil.copy(os.path.join(runner.ROOT, "gol_worker.py"), alone)
        done = subprocess.run([sys.executable, "-B", os.path.join(alone, "gol_worker.py"),
                               spec.run_id, "--until", "2"],
                              env={**os.environ, "PYTHONPATH": runner.ROOT,
                                   "GOL_RUNS_DIR": gol_store.BASE_DIR},
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == gol_lab.EXIT_REFUSED, done.stderr
        assert "refusing" in done.stderr


def test_a_changed_environment_pauses_the_lab_and_leaves_the_run_as_it_was():
    """
    A run started on one numpy does not go on under another: a last-bit
    difference in a sum is a different history. Its worker refuses, and marks
    the run as blocked, as the worker of every snapshot does. But it is the lab
    that runs under the wrong libraries, not the run (17 December 2026: started
    by a server on python3.11, the lab blocked a run of python3.12 for good).
    The mark does not block the run; the lab pauses and says which library
    moved; and back under the libraries the run was made with, it goes on.
    """
    with lab(plan("E91", seeds="1", iterations=4)):
        spec = gol_plan.experiment_runs("E91")[0]
        assert work(spec, 2) == 0
        path = os.path.join(gol_store.run_dir(spec.run_id), "provenance.json")
        with open(path) as f:
            provenance = json.load(f)
        made_with = provenance["sessions"][0]["environment"]["numpy"]
        provenance["sessions"][0]["environment"]["numpy"] = "0.0.1"
        with open(path, "w") as f:
            json.dump(provenance, f)

        assert work(spec, 4) == gol_lab.EXIT_REFUSED                    # the worker's check holds
        assert gol_lab.run_state(spec, None)["state"] == "waiting", "the worker's mark blocked the run"
        gol_lab.request(run="E91")
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        control = gol_lab.read_control()
        assert control["paused"] and spec.run_id in control["reason"], control
        assert f"numpy 0.0.1 → {made_with}" in control["reason"], control["reason"]
        meta = gol_store.load_meta(spec.run_id)
        assert not meta.get("lab_blocked") and meta["checkpoint_iteration"] == 2, meta

        provenance["sessions"][0]["environment"]["numpy"] = made_with
        with open(path, "w") as f:
            json.dump(provenance, f)
        gol_lab.request(run="E91")
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        assert gol_store.load_meta(spec.run_id)["iteration"] == 4
        assert gol_lab.status()["experiments"]["E91"]["state"] == "finished"


def test_a_lab_under_other_libraries_than_its_own_starts_nothing():
    """
    The lab keeps its own Python, and the libraries it had when it became the
    lab's (17 December 2026: the server's ▶ started the lab on the server's
    python3.11, and it made new runs and trials under it, which the lab's own
    python3.12 would then refuse to go on with). Under any other libraries it
    starts nothing, not even a new run, and says which moved and what to do.
    """
    with lab(plan("E91", seeds="1", iterations=2)) as tmp:
        here = gol_lab._environment()
        gol_lab._update_control(lambda control: control["environment"].update(numpy="0.0.1"))
        gol_lab.request(run="E91")
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        control = gol_lab.read_control()
        assert control["paused"] and f"numpy 0.0.1 → {here['numpy']}" in control["reason"], control
        assert "gol_lab.py python" in control["reason"], control["reason"]
        assert not os.path.exists(gol_store.run_dir(gol_plan.experiment_runs("E91")[0].run_id))

        # Started on another Python than its own, the lab is told to start there; one that is gone is named so.
        other = os.path.join(tmp, "python")
        with open(other, "w") as f:
            f.write("#!/bin/sh\n")
        os.chmod(other, 0o755)
        kept = {**here, "numpy": "0.0.1"}
        assert "press ▶" in gol_lab._environment_problem({"python": other, "environment": kept})
        assert "is not there" in gol_lab._environment_problem({"python": other + "-gone", "environment": kept})
        # The libraries are what count, not where the Python is.
        assert gol_lab._environment_problem({"python": other + "-gone", "environment": here}) is None


def test_a_lab_finds_a_python_with_the_libraries_its_runs_were_made_with():
    """
    A lab that has made no run takes the Python it runs on as its own. One that
    has made runs and has no Python of its own finds one by itself (the author,
    17 December 2026: python3.12, with no setup step): a Python of the laptop
    with the libraries most of its runs were made with, the one running it if it
    has them, or else the first on the PATH. Most, not the newest: the newest had
    been made on the server's python3.11 by mistake. If no Python has them, the
    lab starts nothing and says which libraries it needs.
    """
    with lab(plan("E91", seeds="1", iterations=2)):
        gol_lab._update_control(lambda control: control.update(python=None, environment=None))
        gol_lab.request(run="E91")
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        control = gol_lab.read_control()
        assert control["python"] == sys.executable and control["environment"] == gol_lab._environment()
        assert gol_lab.status()["experiments"]["E91"]["state"] == "finished"

    with lab(plan("E91", seeds="1..3", iterations=4)) as tmp:
        here = gol_lab._environment()
        specs = gol_plan.experiment_runs("E91")
        for spec in specs:
            assert work(spec, 2) == 0
        gol_lab._update_control(lambda control: control.update(python=None, environment=None))
        gol_lab.request(run="E91")
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        assert gol_lab.read_control()["python"] == sys.executable, "the Python running the lab has them"
        assert [gol_store.load_meta(s.run_id)["iteration"] for s in specs] == [4, 4, 4]

        path = os.path.join(gol_store.run_dir(specs[-1].run_id), "provenance.json")
        with open(path) as f:
            provenance = json.load(f)
        provenance["sessions"][0]["environment"]["numpy"] = "0.0.1"
        with open(path, "w") as f:
            json.dump(provenance, f)
        assert gol_lab._runs_made_with() == here, "one run made under other libraries outvoted the rest"

        # Another Python has them and the one running the lab has not: the lab takes that one, asked by running it.
        other = os.path.join(tmp, "bin", "python3.99")
        os.makedirs(os.path.dirname(other))
        with open(other, "w") as f:
            f.write(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        os.chmod(other, 0o755)
        gol_lab._update_control(lambda control: control.update(python=None, environment=None))
        with mock.patch.dict(os.environ, {"PATH": os.path.dirname(other)}), \
                mock.patch.object(gol_lab, "_environment", lambda: {**here, "numpy": "0.0.2"}):
            assert gol_lab._pythons() == [sys.executable, other]
            assert gol_lab._own_python() is None
            control = gol_lab.read_control()
            assert control["python"] == other and control["environment"] == here, control

            # No Python has them.
            gol_lab._update_control(lambda control: control.update(python=None, environment=None))
            os.remove(other)
            said = gol_lab._own_python()
            assert said and "no Python on this laptop" in said and f"numpy {here['numpy']}" in said, said
            assert gol_lab.read_control()["environment"] is None


def test_every_command_starts_again_on_the_labs_own_python():
    """
    The server's ▶ starts the lab with the server's Python, and a command typed
    by hand runs on whatever Python the shell finds. Each starts itself again
    on the lab's own, once: here a stand-in for it, which notes that it was used
    and hands on to the tests' Python. The command that chooses the lab's Python
    is the one that runs where it was started.
    """
    with lab() as tmp:
        used, python = os.path.join(tmp, "used"), os.path.join(tmp, "python")
        with open(python, "w") as f:
            f.write(f'#!/bin/sh\necho "$@" >> "{used}"\nexec "{sys.executable}" "$@"\n')
        os.chmod(python, 0o755)
        gol_lab._update_control(lambda control: control.update(python=python))
        env = {k: v for k, v in os.environ.items() if k != gol_lab.MOVED}
        env["GOL_RUNS_DIR"] = gol_store.BASE_DIR
        script = os.path.join(runner.ROOT, "gol_lab.py")

        done = subprocess.run([sys.executable, "-B", script, "pause"], env=env,
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        with open(used) as f:
            assert f.read().split() == ["-B", script, "pause"], "not started again, or more than once"
        assert gol_lab.read_control()["paused"]

        os.remove(used)
        done = subprocess.run([sys.executable, "-B", script, "python"], env=env,
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0 and not os.path.exists(used), done.stderr
        assert gol_lab.read_control()["python"] == sys.executable
        assert gol_lab.read_control()["environment"] == gol_lab._environment()


def test_a_terminated_worker_resumes_to_the_same_run():
    """
    Pausing the lab sends its workers SIGTERM. A worker finishes the iteration
    in hand, saves, and says it was paused; the next one picks up from there,
    and the run is the run a worker left alone would have made.
    """
    with lab(plan("E91", [{"name": "straight"}, {"name": "paused", "stops": []}],
                  seeds="1", iterations=40)):
        straight, paused = gol_plan.experiment_runs("E91")
        assert work(straight, 40) == 0

        engine = gol_lab.snapshot()
        proc = gol_lab._start(gol_lab.Job(paused, 40, engine, False, None, 0))
        meta = os.path.join(gol_store.run_dir(paused.run_id), "meta.json")
        deadline = time.time() + 60
        while time.time() < deadline:
            if os.path.exists(meta) and gol_store.load_meta(paused.run_id).get("iteration", 0) >= 3:
                break
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=60) == 0
        stopped_at = gol_store.load_meta(paused.run_id)
        assert 3 <= stopped_at["iteration"] < 40, stopped_at["iteration"]
        assert stopped_at["checkpoint_iteration"] == stopped_at["iteration"]

        assert work(paused, 40) == 0
        with open(os.path.join(gol_store.run_dir(paused.run_id), "provenance.json")) as f:
            exits = [s["exit"] for s in json.load(f)["sessions"]]
        assert exits == ["paused", "target"], exits
        folder = gol_store.BASE_DIR
        same = gol_lab.compare((folder, straight.run_id), (folder, paused.run_id))
        assert same["same"], same


def test_an_engine_that_does_not_remake_a_run_is_caught():
    """
    Before runs made by different snapshots are compared with each other, the
    newer snapshot has to make the older one's runs again, exactly. An engine
    whose agents hear their noise a hundred times louder is caught.
    """
    with lab(plan("E91", seeds="1", iterations=3)):
        spec = gol_plan.experiment_runs("E91")[0]
        assert work(spec, 3) == 0
        engine = gol_lab.snapshot()
        assert gol_lab.reproduce(spec.run_id, engine, 3)["same"]

        other = gol_lab.engine_dir("0123456789abcdef")
        shutil.copytree(gol_lab.engine_dir(engine), other)
        source = os.path.join(other, "GraphOfLife.py")
        with open(source) as f:
            text = f.read()
        with open(source, "w") as f:
            f.write(text.replace("rng.uniform(-2.0, 2.0,", "rng.uniform(-200.0, 200.0,"))
        answer = gol_lab.reproduce(spec.run_id, "0123456789abcdef", 3)
        assert not answer["same"] and "firstFrame" in answer, answer


# ---------------------------------------------------------------------------
# The lab
# ---------------------------------------------------------------------------

def test_the_lab_works_through_a_queue():
    """
    Queued, run, and left alone: every run reaches what its plan asks, a run
    stopped on the way is continued in a new process, a run cut off without a
    checkpoint is resumed from the last one, and every one of them records
    exactly what the run left alone records.
    """
    conditions = [{"name": "straight"}, {"name": "stopped", "stops": [3]},
                  {"name": "cut", "fault_at": 5}, {"name": "threads", "threads": "default"}]
    with lab(plan("E91", conditions, seeds="1..2", iterations=8)):
        gol_lab.request(run="E91", workers=3)
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0

        status = gol_lab.status()["experiments"]["E91"]
        assert status["state"] == "finished", status
        assert status["done"] == status["total"] == 8 * 8

        folder = gol_store.BASE_DIR
        for seed in (1, 2):
            reference = f"B9-400-s{seed:03d}"
            for variant in ("stopped", "cut", "threads"):
                same = gol_lab.compare((folder, reference), (folder, f"{reference}-{variant}"))
                assert same["same"], (variant, same)

            def exits(run_id):
                with open(os.path.join(gol_store.run_dir(run_id), "provenance.json")) as f:
                    return [(s["from"], s["exit"]) for s in json.load(f)["sessions"]]
            assert exits(f"{reference}-stopped") == [(0, "target"), (3, "target")]
            with open(os.path.join(gol_store.run_dir(f"{reference}-threads"),
                                   "provenance.json")) as f:
                threads = json.load(f)["sessions"][0]["environment"]["threads"]
            assert threads["OPENBLAS_NUM_THREADS"] is None, threads
            assert exits(f"{reference}-cut") == [(0, "fault"), (5, "target")]
            assert gol_store.load_meta(f"{reference}-cut")["checkpoint_iteration"] == 8


def test_what_a_simulation_costs_is_fitted_to_what_runs_recorded():
    """
    The estimates are fitted, not guessed: time is every recorded second over
    every agent-iteration it bought, so the biggest stretches of a run count
    for most, and each measure says whether it was measured. Agents per token
    waits until a world has settled, which a short run never does.
    """
    from GraphOfLife import brain_shape
    import gol_record
    with lab(plan("E91", seeds="1..2", iterations=5)):
        gol_lab.request(run="E91", workers=2)
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        costs = gol_costs.fit_costs()
        seconds = work = 0.0
        for spec in gol_plan.experiment_runs("E91"):
            weights = brain_shape(SimConfig.from_dict(spec.config))["weights"]
            for row in gol_record.read_stats(spec.run_id):
                if row.get("_seconds"):
                    seconds += row["_seconds"]
                    work += row["nodes"] * weights / 1e4
        assert abs(costs["secondsPerAgentIteration"] - seconds / work) < 1e-12, costs
        assert costs["measured"]["secondsPerAgentIteration"] and costs["runs"] == 2
        assert not costs["measured"]["agentsPerToken"], "a five-iteration run taught the size of a world"
        assert costs["agentsPerToken"] == gol_costs.CALIBRATION["agentsPerToken"]
        assert gol_costs.costs() == costs, "the fit was not kept for the estimates"

        # A run of the kind measured is estimated from that kind's own speed,
        # not from all runs scaled by the size of their brains.
        spec = gol_plan.experiment_runs("E91")[0]
        kind = costs["kinds"][gol_costs.kind_of(spec.config)]
        nodes = sum(r["nodes"] for s in gol_plan.experiment_runs("E91")
                    for r in gol_record.read_stats(s.run_id) if r.get("_seconds"))
        assert abs(kind["secondsPerAgent"] - seconds / nodes) < 1e-12, kind
        guess = gol_costs.predict(spec.config, 10, costs)
        assert abs(guess["seconds"] - 10 * guess["agents"] * kind["secondsPerAgent"]) < 1e-9
        other = {**spec.config, "message_amount": 7}
        assert gol_costs.kind_of(other) != gol_costs.kind_of(spec.config)
        assert gol_costs.kind_of({**spec.config, "total_tokens": 999, "seed": 4}) \
            == gol_costs.kind_of(spec.config), "world size and seed made another kind"


def test_the_memory_estimate_bounds_every_run_and_is_not_inflated_by_small_ones():
    """
    Small runs are nearly all fixed overhead; read as a multiple of their tiny
    brains, they once made a world of 100,000 tokens look like 28 GB, and the
    lab would have run it alone. The multiple comes from runs of many sizes,
    and the base is raised until no recorded run lies above the line.
    """
    # (MB of brains, MB at the peak): an overhead of about 100 MB, then five times the brains.
    runs = [(0.3, 62.0), (3.0, 220.0), (30.0, 260.0), (300.0, 1600.0), (2000.0, 10100.0)]
    slope, base = gol_costs._memory_line(runs)
    assert 4.5 < slope < 5.5, slope
    assert all(peak <= base + slope * brains + 1e-9 for brains, peak in runs), (slope, base)
    assert any(abs(peak - (base + slope * brains)) < 1e-9 for brains, peak in runs), "the bound is loose"
    # Runs of one size cannot tell base from brains: the calibration's multiple stands.
    slope, base = gol_costs._memory_line([(3.0, 220.0), (3.1, 230.0), (3.2, 210.0)])
    assert slope == gol_costs.CALIBRATION["peakBytesPerWeightByte"], slope
    assert gol_costs._memory_line([]) == (None, None)


def test_a_disk_that_would_fill_pauses_the_lab_and_says_why():
    """
    A run that would not fit on the disk is not started, to fail halfway. The
    lab pauses before it begins and the control file says what it needed.
    """
    with lab(plan("E91", seeds="1", iterations=4)):
        real = gol_lab.shutil.disk_usage
        gol_lab.shutil.disk_usage = lambda path: real(path)._replace(free=gol_lab.DISK_MARGIN)
        try:
            gol_lab.request(run="E91")
            with contextlib.redirect_stdout(io.StringIO()):
                assert gol_lab.run_lab() == 0
        finally:
            gol_lab.shutil.disk_usage = real
        control = gol_lab.read_control()
        assert control["paused"] and "disk" in control["reason"], control
        assert not os.path.exists(gol_store.run_dir("B9-400-s001"))


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def test_bands_count_who_is_left():
    """
    A band over runs that do not all last is a band over fewer runs at the end,
    and says so: the median of two is between them, of one is that one, and
    the count of runs behind each point falls when one stops.
    """
    import numpy as np
    import gol_analysis
    longer = (np.arange(10.0), np.arange(10.0))
    shorter = (np.arange(5.0), np.arange(5.0) + 100)
    band = gol_analysis.bands([longer, shorter], points=10)
    assert band["alive"] == [2] * 5 + [1] * 5, band["alive"]
    assert band["y"][0] == 50.0 and band["y"][9] == 9.0, band["y"]
    assert band["lo"][9] == band["hi"][9] == 9.0

    # One run measured every iteration and two every fifth: every stretch
    # holds all three, rather than most of them holding the first alone.
    often = (np.arange(50.0), np.arange(50.0))
    seldom = [(np.arange(0.0, 50.0, 5), np.arange(0.0, 50.0, 5)) for _ in range(2)]
    band = gol_analysis.bands([often] + seldom)
    assert band["alive"] == [3] * 10, band["alive"]


@contextlib.contextmanager
def _book(tmp):
    """Results and figures written somewhere other than the real book."""
    import gol_analysis
    saved = gol_analysis.BOOK
    gol_analysis.BOOK = os.path.join(tmp, "book")
    try:
        yield gol_analysis.BOOK
    finally:
        gol_analysis.BOOK = saved


def _strict(path):
    """Read JSON that a browser can read: no NaN, no infinity."""
    def refuse(token):
        raise AssertionError(f"{path} holds {token}")
    with open(path) as f:
        return json.load(f, parse_constant=refuse)


def _svg(path):
    """An SVG figure, which no undefined number may have reached."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    assert text.startswith("<svg") and "nan" not in text.lower() and "inf" not in text.lower(), path
    return text


def test_figures_hold_no_nan():
    """
    The analysis of a sweep writes a figure per statistic it was asked for and
    a results file with each condition's ending compared with the reference,
    paired by seed, interval and all — and nothing in either is a NaN, which
    the page could not read. Graph statistics are absent on most iterations,
    so there are plenty to turn up.
    """
    import gol_analysis
    sweep = plan("E91", [{"name": "baseline"}, {"name": "fast",
                                                "set": {"mutation_probability": 0.9}}],
                 seeds="1..3", iterations=6)
    sweep["analyse"] = {"kind": "series", "reference": "baseline", "seedsNeeded": True,
                        "figures": [{"name": "nodes", "stat": "nodes"},
                                    {"name": "bridges", "stat": "bridges"}],
                        "endpoints": ["nodes", "edges"]}
    with lab(sweep) as tmp, _book(tmp) as book:
        gol_lab.request(run="E91", workers=3)
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        results = gol_analysis.analyse("E91")
        assert results["figures"] == ["nodes", "bridges"]
        for name in ("nodes", "bridges"):
            figure = _svg(os.path.join(book, "figures", "E91", f"{name}.svg"))
            assert "of 3 runs" in figure, "the band was not drawn over all three runs"
        stored = _strict(os.path.join(book, "results", "E91.json"))
        fast = stored["comparisons"]["nodes"]["fast"]
        assert fast["paired"] and fast["n"] == 3 and fast["indicative"], fast
        assert fast["interval"][0] <= fast["difference"] <= fast["interval"][1], fast
        assert all(stored["endings"]["nodes"][c]["seedsNeeded"]["10%"] > 0 for c in ("baseline", "fast"))
        assert len(stored["citation"]["runs"]) == 6
        assert stored["citation"]["runs"][0]["environment"]["numpy"]
        assert stored == _strict(os.path.join(book, "results", "E91.json"))
        again = gol_analysis.analyse("E91")
        assert again["comparisons"] == results["comparisons"], "the same runs gave other numbers"

        # A statistic undefined in some runs — a spectral gap of a graph in
        # pieces, a ratio over nothing — reaches the writer as NaN or infinity.
        import numpy as np
        odd = os.path.join(book, "odd.json")
        gol_stats.write_json(odd, {"gap": float("nan"), "ratio": [np.float64("inf"), 1.0]})
        assert _strict(odd) == {"gap": None, "ratio": [None, 1.0]}


def test_a_world_that_died_is_counted_apart():
    """
    A world that dies out did not end up anywhere: the last fifth of its life
    is its dying. Where runs ended up is measured over the runs that reached
    the end, over the stretch the plan names, and the dead are counted as an
    outcome of their own; so is any other stretch, over the runs that lived
    through it. Lineages read off the frames say how big the biggest
    genotype got, how long genotypes and agents last and how far back the
    living share an ancestor, and are compared between conditions.
    """
    import gol_analysis
    sweep = plan("E91", [{"name": "baseline"},
                         {"name": "doomed", "set": {"extinction_threshold": 10_000}}],
                 seeds="1..3", iterations=6)
    sweep["analyse"] = {"kind": "series", "reference": "baseline", "endpoints": ["nodes"],
                        "figures": [{"name": "nodes", "stat": "nodes", "seeds": [1],
                                     "seedsOf": "baseline"}],
                        "settledFrom": 2, "seedsNeeded": True, "lineage": True,
                        "windows": [{"name": "start", "from": 0, "to": 2},
                                    {"name": "lowest", "from": 1, "of": "min"}]}
    with lab(sweep) as tmp, _book(tmp) as book:
        gol_lab.request(run="E91", workers=3)
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        results = gol_analysis.analyse("E91")
        assert results["reached"] == {"baseline": 3, "doomed": 0}, results["reached"]
        assert [x["seed"] for x in results["extinct"]["doomed"]] == [1, 2, 3]
        assert results["endings"]["nodes"]["doomed"]["n"] == 0, "a dead world's dying was averaged in"
        assert results["endingsFrom"] == 2
        drawn = _svg(os.path.join(book, "figures", "E91", "nodes.svg"))
        assert "baseline, seed 1" in drawn and "doomed, seed" not in drawn, drawn
        ended = results["endings"]["nodes"]["baseline"]
        assert ended["n"] == 3 and sorted(ended["bySeed"]) == [1, 2, 3], ended
        assert set(ended["seedsNeeded"]) == {"5%", "10%", "20%"}
        start = results["windows"]["start"]["nodes"]
        assert start["baseline"]["n"] == 3 and start["doomed"]["n"] == 0, start
        lowest = results["windows"]["lowest"]["nodes"]["baseline"]
        assert lowest["max"] <= ended["max"] + 1e-9, "the lowest of a stretch above its mean"

        lineage = results["lineage"]["baseline"]
        assert lineage["reached"] == 3
        for run in lineage["runs"].values():
            assert 0 < run["topShare"]["max"] <= 1 and run["end"] == 5
            assert run["genotypeLife"]["n"] > 0 and run["genotypeLife"]["median"] >= 1
            assert run["topShare"]["longestOverATenth"] <= 6
            assert set(run["ancestor"]) >= {"allFrom500", "moves", "oneFounder"}
        assert 0 <= lineage["largestFrom100"]["0.1"] <= 3
        assert results["lineageComparisons"]["ancestor.moves"]["doomed"]["n"] == 0


def test_the_common_ancestor_is_the_newest_that_holds_the_share():
    """
    Climbing the tree of genotypes from the living finds, for each share of
    the living agents, the newest genotype they all descend from — and none
    while they descend from more than one founder.
    """
    from gol_analysis import shared_ancestors
    #        1       2        founders
    #        |       |
    #        3       6
    #       / \
    #      4   5
    parent = {1: -1, 2: -1, 3: 1, 4: 3, 5: 3, 6: 2}
    assert shared_ancestors(parent, {4: 2, 5: 1}) == [3, 3, 4]
    assert shared_ancestors(parent, {4: 1, 5: 1}) == [3, 3, 5]
    assert shared_ancestors(parent, {4: 9, 6: 1}) == [None, 4, 4]
    assert shared_ancestors(parent, {4: 3, 6: 1}) == [None, None, 4]
    assert shared_ancestors(parent, {4: 1, 6: 1}) == [None, None, 6]
    assert shared_ancestors(parent, {3: 2}) == [3, 3, 3]


def test_an_identity_experiment_reports_every_variant():
    """
    The reproducibility experiment's analysis compares every variant with the
    reference run of its seed, and says so per run, with how much it compared.
    """
    import gol_analysis
    identity = plan("E91", [{"name": "straight"}, {"name": "stopped", "stops": [3]},
                            {"name": "cut", "fault_at": 4}], seeds="1..2", iterations=6)
    identity["analyse"] = {"kind": "identity", "reference": "straight"}
    with lab(identity) as tmp, _book(tmp):
        gol_lab.request(run="E91", workers=3)
        with contextlib.redirect_stdout(io.StringIO()):
            assert gol_lab.run_lab() == 0
        results = gol_analysis.analyse("E91")
        assert results["allSame"], results["comparisons"]
        assert len(results["comparisons"]) == 4
        assert all(c["frames"] == 12 and c["rows"] == 12 for c in results["comparisons"])


def test_an_evolving_plant_follows_its_whole_line_and_leaves_the_world_as_it_was():
    # Experiment 89's planting: the patch gets an ordinary brain of one new genotype, which copies and changes.
    # Planted in every node, every brain alive later must be counted in its line; and following the line, and
    # drawing the situations it is read in, must leave the world's play exactly as without them.
    import gol_trial
    from worlds import small
    from GraphOfLife import new_world
    cfg = small(mutate_on_replication=True, mutation_probability=0.5)
    followed, plain = new_world(cfg), new_world(cfg)
    everyone = sorted(followed.G.nodes())
    line = gol_trial.Line(followed, everyone, {"place": 1, "situations": 20})
    first = followed.brains[everyone[0]]
    assert first.brain_id == plain.next_brain_id and len(line.asked) == 20
    plain.next_brain_id += 1
    for u in everyone:
        plain.brains[u] = first.copy()
    assert line.read(everyone)["agreement"] == 1.0
    grew = False
    for _ in range(15):
        followed.step(record_decisions=False)
        plain.step(record_decisions=False)
        line.follow()
        assert all(b.brain_id in line.ids for b in followed.brains.values())
        assert dict(followed.tokens) == dict(plain.tokens)
        grew = grew or len(line.ids) > 1
    assert grew, "no brain changed in fifteen iterations"
    reading = line.read(sorted(followed.G.nodes()))
    assert 0.0 <= reading["agreement"] <= 1.0 and reading["genotypes"] >= 1


if __name__ == "__main__":
    sys.exit(runner.main(globals()))

"""
Invariants the simulation must not break.

These are properties rather than fixed expected values. A simulation whose
whole point is that nobody knows what it will do cannot be tested by writing
down what it should do — but it can be held to the things that must be true
whatever it does. Tokens are conserved. The
result does not depend on the order agents happen to be visited in.

Every one of these was found by hand while chasing a bug. They are here so
that finding them a second time is the test suite's job rather than someone's
afternoon.

    python3 -m pytest tests/          # if you have pytest
    python3 tests/test_engine.py      # if you do not

The statistics a run records are held to theirs in test_series.py, the two
ways the site is served in test_site.py, and the teaching script in
test_explain_minimal.py.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import os
import re
import sys
from collections import Counter

import runner  # first: the repository on the path, and a runs folder of the tests' own

import networkx as nx
import numpy as np

import gol_series
from gol_config import ISLAND_SWITCHES, ISLAND_VIEW, SimConfig
from GraphOfLife import GraphOfLife, _apportion_as_one, make_brain, new_world
from GraphOfLife import _choose_binary as G_choose_binary
from worlds import adjacency, advanced_run, scratch_runs, small, unrecorded_run, write_frames


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

def test_tokens_are_conserved():
    """
    Nothing creates or destroys tokens unless the configuration says so.

    Reproduction moves them from parent to child, the game moves them between
    neighbours, and cleanup redistributes what the dead leave behind. None of
    that changes the total.
    """
    cfg = small()
    world = new_world(cfg)
    expected = sum(world.tokens.values())

    for _ in range(12):
        for frame in world.step(record_decisions=False):
            assert frame["summary"]["tokens"] == expected, (
                f"total moved to {frame['summary']['tokens']} at iteration "
                f"{frame['iteration']}, phase {frame['phase']}"
            )


def test_tokens_grow_only_when_asked():
    cfg = small(tokens_created_per_phase=5)
    world = new_world(cfg)
    start = sum(world.tokens.values())

    frames = world.step(record_decisions=False)
    assert frames[-1]["summary"]["tokens"] == start + 5 * len(frames)


def test_no_agent_is_ever_in_debt():
    cfg = small()
    world = new_world(cfg)
    for _ in range(10):
        for frame in world.step(record_decisions=False):
            assert min(frame["tokens"]) >= 0


def test_a_pool_with_no_heirs_is_not_reported_as_redistributed():
    """
    The pool is only redistributed if somebody was left to receive it.

    When the last agent dies the pool is dropped and a fresh world's worth is
    minted for the resurrected one instead. Reporting it as redistributed put a
    number on a chart — it is shown in the viewer's General panel and plotted
    per run — for tokens that went nowhere.

    Minting is what makes the pool non-empty here: agents that starve are by
    definition holding nothing, so an emptied world's pool is whatever the
    phase created and not one token more.
    """
    cfg = small(tokens_created_per_phase=5)
    world = new_world(cfg)

    # Everyone broke at once, which is the only route to an empty world.
    for u in list(world.G.nodes()):
        world.tokens[u] = 0
    report = world._cleanup_and_redistribute()

    assert report["resurrected"], "a world emptied of agents should resurrect one"
    assert report["redistributed"] == 0, (
        f"reported {report['redistributed']} tokens redistributed with nobody "
        f"alive to receive them")
    assert sum(world.tokens.values()) == cfg.total_tokens, (
        "the resurrected agent should hold the whole world, minted fresh")


def test_a_pool_with_heirs_is_reported_in_full():
    """
    The other half: what is actually shared out is still counted.

    The estate comes from an agent cut off from the largest component rather
    than a starved one, because only the disconnected die with anything left.
    """
    cfg = small()
    world = new_world(cfg)

    stranded = max(world.G.nodes(), key=lambda u: world.tokens[u])
    world.G.remove_edges_from(list(world.G.edges(stranded)))
    estate = world.tokens[stranded]
    assert estate > 0, "the test needs an agent that dies holding something"

    before = sum(world.tokens.values())
    report = world._cleanup_and_redistribute()

    assert not report["resurrected"], "the rest of the world is still standing"
    assert stranded not in world.G, "an agent on its own island should be culled"
    assert report["redistributed"] == estate, (
        f"reported {report['redistributed']} redistributed, but {estate} was recovered")
    assert sum(world.tokens.values()) == before, "tokens are conserved across cleanup"


# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------

def test_no_self_loops_survive_a_phase():
    cfg = small(allow_handover=True)
    world = new_world(cfg)
    for _ in range(10):
        world.step(record_decisions=False)
        assert not list(nx.selfloop_edges(world.G))


# ---------------------------------------------------------------------------
# Topology: what a cut would cost
# ---------------------------------------------------------------------------

def test_a_path_is_all_bridges_and_the_middle_one_is_the_worst():
    """
    Every edge of a path splits it, and the worst split is the middle.

    0-1-2-3: cutting the outer edges strands one node, cutting the middle one
    strands two of four. So the worst single cut costs half the population,
    which is the largest a cut can ever cost.
    """
    import GraphOfLife as G

    edges = [(0, 1), (1, 2), (2, 3)]
    ids, adj = [0, 1, 2, 3], adjacency(edges)

    splits = G.bridge_splits(ids, adj)
    assert len(splits) == 3, f"a path of four has three bridges, got {len(splits)}"
    sides = sorted(min(b, 4 - b) for _, _, b in splits)
    assert sides == [1, 1, 2], f"expected splits of 1, 1 and 2, got {sides}"
    assert G.worst_cut_share(ids, adj) == 0.5


def test_a_cycle_has_no_bridges_at_all():
    """Every edge of a cycle lies on a loop, so nothing can be cut in two."""
    import GraphOfLife as G

    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    ids, adj = [0, 1, 2, 3], adjacency(edges)

    assert G.bridge_splits(ids, adj) == []
    assert G.worst_cut_share(ids, adj) == 0.0
    # And nothing peels: a cycle is its own 2-core.
    assert G.two_core_size(ids, adj) == 4


def test_two_blobs_on_one_edge_is_the_worst_case_the_thesis_is_about():
    """
    Two triangles joined by a single edge: one bridge, half the world behind it.

    This is the shape `Graphs.md` §6 says is a mass extinction waiting to
    happen — cleanup keeps only the largest component, so cutting that edge
    kills three of six. A bridge *count* cannot tell this apart from a triangle
    with three leaves stuck on it, which also has three bridges and costs one
    node each. That is the whole reason for measuring the split.
    """
    import GraphOfLife as G

    dumbbell = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3)]
    ids, adj = list(range(6)), adjacency(dumbbell)
    assert len(G.bridge_splits(ids, adj)) == 1
    assert G.worst_cut_share(ids, adj) == 0.5

    fringed = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 4), (2, 5)]
    ids, adj = list(range(6)), adjacency(fringed)
    assert len(G.bridge_splits(ids, adj)) == 3, "same bridge count as the dumbbell"
    assert abs(G.worst_cut_share(ids, adj) - 1 / 6) < 1e-12, (
        "three leaves cost one node each, and the count alone cannot say so")


def test_the_worst_node_cut_is_the_biggest_piece_one_agent_holds_on():
    from GraphOfLife import worst_node_cut_share
    # A path of five: the middle agent holds two pairs together.
    path = adjacency([(0, 1), (1, 2), (2, 3), (3, 4)])
    assert worst_node_cut_share(list(path), path) == 2 / 5
    # A cycle has no cut vertex at all.
    ring = adjacency([(i, (i + 1) % 10) for i in range(10)])
    assert worst_node_cut_share(list(ring), ring) == 0
    # A ring with a two-agent tail: agent 0 alone holds the tail on.
    tail = adjacency([(i, (i + 1) % 10) for i in range(10)] + [(0, 10), (10, 11)])
    assert worst_node_cut_share(list(tail), tail) == 2 / 12


def test_peeling_leaves_leaves_the_core():
    """
    The 2-core is what survives stripping hanging trees, however deep.

    A triangle with a two-node tail loses both tail nodes, not just the leaf —
    peeling the leaf makes its neighbour a leaf in turn.
    """
    import GraphOfLife as G

    edges = [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4)]
    ids, adj = list(range(5)), adjacency(edges)
    assert G.two_core_size(ids, adj) == 3

    # A tree has no core at all: peeling never stops until nothing is left.
    edges = [(0, 1), (1, 2), (1, 3), (3, 4)]
    ids, adj = list(range(5)), adjacency(edges)
    assert G.two_core_size(ids, adj) == 0


def test_the_cut_risk_is_recorded_before_the_cull_not_after():
    """
    The engine's own reading has to come from the graph the cull has not touched.

    Measured afterwards it is a consequence of the cull, and the thesis it
    exists to test — that fragility predicts the cull — becomes untestable,
    which is exactly how the first attempt at it stalled.
    """
    world = new_world(SimConfig(total_tokens=600, n_nodes=40, k_neighbors=4,
                                seed=5, hidden_layers=[6]))
    seen = 0
    for _ in range(6):
        for frame in world.step(record_decisions=False):
            risk = frame["cleanup"]["cutRiskBefore"]
            assert risk is not None, "the engine did not record it"
            assert 0.0 <= risk <= 0.5, f"a share of the population, got {risk}"
            seen += 1
    assert seen >= 12, f"both phases of six iterations, got {seen}"


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def test_same_seed_gives_the_same_run():
    """
    A seed has to reach the starting graph as well as the brains. It did not
    for a long time: numpy's seed does not touch networkx, which draws the
    Watts-Strogatz graph from the `random` module, so two seeded runs diverged
    at the very first phase.
    """
    def trace():
        world = new_world(small(seed=99))
        return [(f["summary"]["nodes"], f["summary"]["edges"])
                for _ in range(6) for f in world.step(record_decisions=False)]

    assert trace() == trace()


def test_different_seeds_diverge():
    def trace(seed):
        world = new_world(small(seed=seed))
        return [f["summary"]["nodes"]
                for _ in range(6) for f in world.step(record_decisions=False)]

    assert trace(1) != trace(2)


def test_a_checkpoint_restores_the_whole_world():
    """
    Everything the world is made of has to come back: the graph, the tokens,
    the brains, the messages in flight and the random stream.

    Messages were missing for a long time, so a resumed run began deaf for a
    phase while the run it claimed to continue did not.
    """
    cfg = small(seed=31)
    world = new_world(cfg)
    for _ in range(5):
        world.step(record_decisions=False)

    blob = {k: v.copy() for k, v in world.to_checkpoint().items()}
    restored = GraphOfLife.from_checkpoint(blob, cfg)

    assert set(restored.G.nodes()) == set(world.G.nodes())
    assert (set(map(frozenset, restored.G.edges()))
            == set(map(frozenset, world.G.edges())))
    assert restored.tokens == world.tokens
    assert restored.iteration == world.iteration
    assert restored.next_agent_id == world.next_agent_id
    assert restored.messages == world.messages, "messages in flight were lost"

    for node in world.G.nodes():
        for live, back in zip(world.brains[node].weights, restored.brains[node].weights):
            assert (live == back).all(), "a brain came back different"


def test_resuming_continues_the_same_run():
    """
    A resumed run must be the same run, not a plausible one.

    It was not, for a long time, and nothing about the state was to blame:
    the graph, the tokens, the brains and the random stream all came back
    correctly. What did not was the *order* of each node's neighbours.
    networkx keeps adjacency in insertion order, so a graph rebuilt from an
    edge list presents its neighbours differently from the one it was copied
    from — and the engine reads neighbours as the columns of a matrix, so a
    column meant a different agent and every decision naming a neighbour by
    column landed elsewhere.

    Sorting the neighbours fixed it. This checks the whole point of that.
    """
    cfg = small(seed=31)
    world = new_world(cfg)
    for _ in range(5):
        world.step(record_decisions=False)

    blob = {k: v.copy() for k, v in world.to_checkpoint().items()}
    straight_on = [(f["summary"]["nodes"], f["summary"]["edges"], f["summary"]["tokens"])
                   for _ in range(6) for f in world.step(record_decisions=False)]

    restored = GraphOfLife.from_checkpoint(blob, cfg)
    after_restore = [(f["summary"]["nodes"], f["summary"]["edges"], f["summary"]["tokens"])
                     for _ in range(6) for f in restored.step(record_decisions=False)]

    assert straight_on == after_restore, "the resumed run diverged from the original"


def _recorded(world, iterations):
    """Every frame a world records over some iterations, as canonical JSON."""
    import json
    return [json.dumps(frame, sort_keys=True)
            for _ in range(iterations) for frame in world.step(record_decisions=True)]


def test_two_worlds_stepped_in_turn_record_what_each_records_alone():
    """
    The server runs simulations as threads of one process, and the browser
    runs them in one interpreter. Their worlds drew from numpy's one global
    stream, so a run going beside another could not be reproduced from its
    seed — and starting a run reseeded that stream for every run already
    going. Each world draws from a stream of its own now.
    """
    def binary(seed):
        return small(seed=seed, brain_kind="binary", hidden_layers=[24, 16])

    alone_a = _recorded(new_world(small(seed=41)), 5)
    alone_b = _recorded(new_world(binary(42)), 5)

    a, b = new_world(small(seed=41)), new_world(binary(42))
    together_a, together_b = [], []
    for _ in range(5):
        together_a += _recorded(a, 1)
        together_b += _recorded(b, 1)
        new_world(small(seed=43))            # a third run starting meanwhile

    assert together_a == alone_a, "a float world was moved by the worlds beside it"
    assert together_b == alone_b, "a binary world was moved by the worlds beside it"


def test_the_own_generator_draws_the_global_stream():
    """
    A world's stream is a RandomState seeded the way np.random.seed seeded the
    global one, so a run made before each world owned its stream is the same
    run now, and a checkpoint holding the global stream's state resumes into
    the world's. Checked for every kind of draw the engine makes, ending on an
    odd count of normals, whose spare the state has to carry.
    """
    import numpy as np

    def draws(source):
        return [source.random(), source.random((2, 3)),
                source.normal(0.0, 0.5, size=(3, 2)), source.uniform(-2.0, 2.0, size=(2, 2)),
                source.randint(0, 2, size=5),
                source.choice(np.array([-1, 1], dtype=np.int8), size=4),
                source.choice([5, 9, 13]), source.multinomial(10, [0.25] * 4),
                source.standard_normal((3,))]

    np.random.seed(2024)
    global_draws = draws(np.random)
    global_state = np.random.get_state()
    own = np.random.RandomState(2024)
    own_draws = draws(own)
    own_state = own.get_state()

    for theirs, ours in zip(global_draws, own_draws):
        assert np.array_equal(theirs, ours), (theirs, ours)
    assert np.array_equal(global_state[1], own_state[1])
    assert global_state[2:] == own_state[2:], "the half-drawn normal was not carried"


def test_the_engine_calls_no_module_level_random():
    """
    One call to numpy's module-level random functions would put the global
    stream back into every run, and the coupling between runs sharing a
    process with it. Nothing else would say so: a run with nobody beside it
    is unchanged either way.
    """
    for name in ("GraphOfLife.py", "gol_config.py", "gol_series.py",
                 "gol_lineage.py", "gol_spectral.py", "gol_lightning.py"):
        with open(os.path.join(runner.ROOT, name)) as f:
            found = re.findall(r"np\.random\.(?!RandomState\b)\w+", f.read())
        assert not found, f"{name} draws from the global stream: {found}"


def test_a_checkpoint_carries_the_worlds_own_stream():
    """
    A checkpoint holds the world's stream and a restore puts it back into
    that world alone: neither touches numpy's global stream, and nothing drawn
    by anyone else in between reaches the resumed world.
    """
    import numpy as np

    cfg = small(seed=51)
    world = new_world(cfg)
    _recorded(world, 3)
    blob = {k: v.copy() for k, v in world.to_checkpoint().items()}
    straight_on = _recorded(world, 3)

    np.random.seed(1)
    untouched = np.random.get_state()[1].copy()
    restored = GraphOfLife.from_checkpoint(blob, cfg)
    assert np.array_equal(np.random.get_state()[1], untouched), \
        "restoring a world reseeded the global stream"

    new_world(small(seed=52)).step(record_decisions=False)
    np.random.random(1000)
    assert _recorded(restored, 3) == straight_on, \
        "the resumed world drew from something other than its own stream"


def _what_was_recorded(run_id):
    """A run's frames as canonical JSON, and the bytes of every checkpoint array."""
    import json
    import numpy as np
    import gol_store
    frames = [json.dumps(gol_store.read_frame(run_id, i), sort_keys=True)
              for i in range(gol_store.count_frames(run_id))]
    with np.load(gol_store.checkpoint_path(run_id)) as blob:
        arrays = {key: blob[key].tobytes() for key in blob.files}
    return frames, arrays


def test_a_stopped_and_resumed_run_is_the_run_that_never_stopped():
    """
    A run stopped part-way and taken up again from its checkpoint on disk —
    through the store, the truncation and the loop the server and the lab
    share — records exactly what a run left alone records: every frame, and a
    final checkpoint whose every array, the random stream included, is the
    same. This was only ever checked on a few totals, in memory.
    """
    import gol_run
    import gol_store

    cfg = small(seed=61, checkpoint_every=4)
    with scratch_runs():
        straight = gol_store.create_run("straight", cfg)["id"]
        assert gol_run.advance(straight, until=10) == "stopped"

        paused = gol_store.create_run("paused", cfg)["id"]
        gol_run.advance(paused, until=6)
        assert gol_store.load_meta(paused)["checkpoint_iteration"] == 6
        gol_run.advance(paused, until=10)

        assert _what_was_recorded(paused) == _what_was_recorded(straight)


def test_a_run_keeps_a_frame_only_as_often_as_its_plan_asks():
    """
    A long run that would not fit on the disk keeps a whole frame only every
    frames_every-th iteration. Its statistics are those frames', its families
    are left absent rather than counted on a broken chain, what an iteration
    cost is still per iteration, and stopped and taken up again it records what
    a run left alone records. A run whose frames_every is not its export_every
    refuses to go.
    """
    import gol_record
    import gol_run
    import gol_store

    cfg = small(seed=63, checkpoint_every=4, export_every=3)
    policy = {"heavy_every": 3, "frames_every": 3}
    with scratch_runs():
        straight = advanced_run(cfg, 10, policy, "straight")
        rows = gol_record.read_stats(straight)
        assert sorted({row["iteration"] for row in rows}) == [0, 3, 6, 9]
        assert gol_store.count_frames(straight) == 8
        assert all(row["cladesInWindow"] is None for row in rows)
        assert all(row["_seconds"] >= 0 for row in rows if row["phase"] == 2)

        paused = gol_store.create_run("paused", cfg, record=policy)["id"]
        gol_run.advance(paused, until=5)
        gol_run.advance(paused, until=10)
        assert _what_was_recorded(paused) == _what_was_recorded(straight)
        keep = lambda run: [{k: v for k, v in row.items() if k not in ("_seconds", "_cpu", "_peakMB")}
                            for row in gol_record.read_stats(run)]
        assert keep(paused) == keep(straight)

        wrong = gol_store.create_run("wrong", small(seed=63), record=policy)["id"]
        try:
            gol_run.advance(wrong, until=2)
        except ValueError as exc:
            assert "frames_every" in str(exc), str(exc)
        else:
            raise AssertionError("a run kept every frame although its plan asked for every third")


def test_a_run_cut_between_checkpoints_resumes_to_the_same_run():
    """
    A run that dies between checkpoints — the machine switched off, the
    process killed — leaves frames its checkpoint does not account for. Taken
    up again it drops them, goes back to the checkpoint, lives those
    iterations again, and ends exactly where a run never cut off ends.
    """
    import gol_run
    import gol_store

    class PowerCut(Exception):
        pass

    def at_seven(world):
        if world.iteration == 7:
            raise PowerCut
        return False

    cfg = small(seed=62, checkpoint_every=4)
    with scratch_runs():
        straight = gol_store.create_run("straight", cfg)["id"]
        gol_run.advance(straight, until=10)

        cut = gol_store.create_run("cut", cfg)["id"]
        try:
            gol_run.advance(cut, at_seven)
        except PowerCut:
            pass
        meta = gol_store.load_meta(cut)
        assert (meta["iteration"], meta["checkpoint_iteration"]) == (7, 4), meta
        assert gol_store.count_frames(cut) == 14, "the frames past the checkpoint were not there"

        gol_run.advance(cut, until=10)
        assert _what_was_recorded(cut) == _what_was_recorded(straight)


def test_a_run_keeps_a_whole_world_every_archive_every():
    """
    The archive is what a cross-time tournament plays from: whole worlds from
    along a run, kept, unlike the checkpoint, which is overwritten. A run cut
    off between checkpoints and taken up again keeps exactly the worlds a run
    left alone keeps — the ones from its lost future are forgotten and made
    again.
    """
    import gol_run
    import gol_store

    class PowerCut(Exception):
        pass

    def at_seven(world):
        if world.iteration == 7:
            raise PowerCut
        return False

    cfg = small(seed=64, checkpoint_every=4, archive_every=3)
    with scratch_runs():
        straight = gol_store.create_run("straight", cfg)["id"]
        gol_run.advance(straight, until=10)
        assert gol_store.archived(straight) == [0, 3, 6, 9]
        kept = GraphOfLife.from_checkpoint(gol_store.load_archive(straight, 6), cfg)
        assert kept.iteration == 6

        cut = gol_store.create_run("cut", cfg)["id"]
        try:
            gol_run.advance(cut, at_seven)
        except PowerCut:
            pass
        assert gol_store.archived(cut) == [0, 3, 6]
        gol_run.advance(cut, until=10)
        assert gol_store.archived(cut) == [0, 3, 6, 9]
        for it in (0, 3, 6, 9):
            a, b = gol_store.load_archive(straight, it), gol_store.load_archive(cut, it)
            assert set(a) == set(b)
            assert all((a[k] == b[k]).all() for k in a), f"the world kept at {it} differs"

        assert gol_store.truncate_archive_after(cut, 5) == 2
        assert gol_store.archived(cut) == [0, 3]


def test_two_runs_in_two_threads_match_each_alone():
    """
    The server advances every run it is asked to from a thread of one process.
    Two going at once record exactly what each records alone.
    """
    import threading
    import gol_run
    import gol_store

    with scratch_runs():
        made = {seed: [gol_store.create_run(f"{seed}", small(seed=seed))["id"]
                       for _ in range(2)] for seed in (71, 72)}
        for seed, (alone, _) in made.items():
            gol_run.advance(alone, until=6)

        threads = [threading.Thread(target=gol_run.advance, args=(together,),
                                    kwargs={"until": 6})
                   for _, together in made.values()]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        for seed, (alone, together) in made.items():
            assert _what_was_recorded(together) == _what_was_recorded(alone), \
                f"seed {seed} recorded something else beside another run"


def _rows_without_costs(run_id):
    """A run's recorded rows, without what the iteration cost, which differs every time."""
    import gol_record
    return [{k: v for k, v in row.items() if k not in ("_seconds", "_cpu", "_peakMB")}
            for row in gol_record.read_stats(run_id)]


def test_the_recorder_summarises_a_frame_as_the_series_does():
    """
    A row recorded as the run goes is the row the charts would make of that
    frame from disk — every statistic, the graph ones on the iterations they
    are due, and the families — so a chapter and a chart never disagree.
    """
    import gol_record

    with scratch_runs():
        run_id = advanced_run(small(seed=81), 6, {"heavy_every": 2})
        rows = gol_record.read_stats(run_id)
        assert [row["_frame"] for row in rows] == list(range(12))
        assert [row["_heavy"] for row in rows] == [row["iteration"] % 2 == 0 for row in rows]
        assert all("_seconds" in row for row in rows if row["phase"] == 2)

        series = gol_record.build_series(run_id)["series"]
        for row in rows:
            frame = row["_frame"]
            for key, value in row.items():
                if key.startswith("_") or (key in gol_series.HEAVY_KEYS and not row["_heavy"]):
                    continue
                assert series[key][frame] == value, (frame, key, series[key][frame], value)


def test_the_recorder_reads_stored_frames_as_it_reads_live_ones():
    """
    A run recorded afterwards from its stored frames — any run made before
    runs recorded themselves — gets the rows it would have got live, apart
    from what the iterations cost, which only a live run can know.
    """
    import gol_record
    import gol_store

    with scratch_runs():
        live = advanced_run(small(seed=82), 6, {"heavy_every": 3}, "live")
        later = advanced_run(small(seed=82), 6, None, "later")
        assert gol_record.read_stats(later) == []

        assert gol_record.record_stored(later, heavy_every=3) == 12
        assert _rows_without_costs(later) == _rows_without_costs(live)
        assert not any("_seconds" in row for row in gol_record.read_stats(later))
        assert gol_record.record_stored(later, heavy_every=3) == 12, "a second pass added rows"

        # A run from before deltas were kept works its token changes out from
        # the frame before, so one summarised in two sittings has to pick that
        # frame up again where the first sitting stopped.
        old = [advanced_run(small(seed=85), 5, None, name) for name in ("once", "twice")]
        for run_id in old:
            for index in range(gol_store.count_frames(run_id)):
                frame = gol_store.read_frame(run_id, index)
                frame.pop("delta")
                gol_store.write_frame(run_id, index, frame)
        gol_record.record_stored(old[0])
        sitting = iter(range(100))
        gol_record.record_stored(old[1], cancelled=lambda: next(sitting) >= 5)
        assert len(gol_record.read_stats(old[1])) == 5
        gol_record.record_stored(old[1])
        assert gol_record.read_stats(old[1]) == gol_record.read_stats(old[0])


def test_resuming_drops_frames_and_stats_rows_past_the_checkpoint():
    """
    A run cut off between checkpoints has recorded rows for iterations it is
    about to live again, and maybe half of one more line. Taken up again, its
    record is cut back with its frames and continues exactly as an uncut run's
    does — families included, which need the iterations before the cut.
    """
    import gol_record
    import gol_run
    import gol_store

    class PowerCut(Exception):
        pass

    def cut_at(iteration):
        def cut(world):
            if world.iteration == iteration:
                raise PowerCut
            return False
        return cut

    cfg = small(seed=83, checkpoint_every=7)
    with scratch_runs():
        straight = advanced_run(cfg, 24, {"heavy_every": 5}, "straight")

        # Cut between checkpoints, and cut just after one: the second leaves no
        # whole row to drop, only the line being written when it died.
        for when, rows in ((19, 38), (14, 28)):
            cut = gol_store.create_run(f"cut at {when}", cfg, record={"heavy_every": 5})["id"]
            try:
                gol_run.advance(cut, cut_at(when))
            except PowerCut:
                pass
            assert len(gol_record.read_stats(cut)) == rows
            with open(gol_record.stats_path(cut), "a") as f:
                f.write(f'{{"_frame": {rows}, "nodes"')

            gol_run.advance(cut, until=24)
            assert _rows_without_costs(cut) == _rows_without_costs(straight), when
            assert _what_was_recorded(cut) == _what_was_recorded(straight), when


def test_a_checkpoint_timeline_ends_where_its_frames_do():
    """
    Both backends drop the frames a resume abandons, from the same rule: two
    frames for every recorded iteration below the checkpoint's.
    """
    every = SimConfig(export_every=1)
    assert [every.frames_before(i) for i in (0, 1, 5)] == [0, 2, 10]
    sparse = SimConfig(export_every=3)
    assert [i for i in range(10) if sparse.records(i)] == [0, 3, 6, 9]
    assert sparse.frames_before(7) == 6 and sparse.frames_before(6) == 4


def test_recording_decisions_does_not_change_the_run():
    """
    What the agents decided is recorded or not as a run is configured, and
    recording it must not change what they decide: the lab keeps it for every
    run, and a run without it has to be the same run.
    """
    import json

    def recorded(keep):
        world = new_world(small(seed=84))
        return [json.dumps({k: v for k, v in frame.items() if k != "decisions"}, sort_keys=True)
                for _ in range(5) for frame in world.step(record_decisions=keep)]

    assert recorded(True) == recorded(False)


def test_neighbour_order_does_not_depend_on_graph_history():
    """
    The same graph must present the same neighbours in the same order however
    it was built, since that order is what the brain's columns refer to.
    """
    import networkx as nx_local

    grown = nx_local.Graph()
    grown.add_edges_from([(3, 1), (3, 7), (1, 7), (7, 2), (2, 3)])

    # The same graph, assembled in a different order.
    rebuilt = nx_local.Graph()
    rebuilt.add_edges_from([(2, 3), (7, 2), (1, 7), (3, 7), (3, 1)])

    for node in grown.nodes():
        assert sorted(grown.neighbors(node)) == sorted(rebuilt.neighbors(node))

    # Insertion order genuinely differs; sorting is what removes the dependence.
    differs = any(list(grown[n]) != list(rebuilt[n]) for n in grown.nodes())
    assert differs, "this test is not exercising what it claims to"


# ---------------------------------------------------------------------------
# The runs folder
# ---------------------------------------------------------------------------

def test_a_held_run_cannot_be_advanced_twice():
    """
    One run, one advancer. A second — Start pressed twice, or the server and
    the lab reaching for the same run — is refused rather than let loose on
    the same frames, and anyone asking sees the run is going.
    """
    import gol_run
    import gol_server
    import gol_store

    with scratch_runs():
        run_id = gol_store.create_run("x", small(seed=73))["id"]
        assert not gol_store.held(run_id)
        with gol_store.hold(run_id):
            assert gol_store.held(run_id)
            try:
                gol_run.advance(run_id, until=2)
                raise AssertionError("a held run was advanced a second time")
            except gol_store.RunBusy:
                pass
            assert not gol_server.POOL.start(run_id), "the server started a held run"
            assert gol_server.Handler._decorate(gol_store.load_meta(run_id))["running"]
        assert not gol_store.held(run_id)


def test_a_lock_dies_with_its_process():
    """
    A run whose advancer was killed must not stay locked, since nobody is left
    to let go. The system releases the lock when its holder dies, so the run
    is free at once — and the runs folder is wherever GOL_RUNS_DIR says.
    """
    import signal
    import subprocess
    import gol_store

    with scratch_runs() as tmp:
        run_id = gol_store.create_run("x", small(seed=74))["id"]
        script = ("import gol_store, time\n"
                  f"with gol_store.hold({run_id!r}):\n"
                  "    print('held', flush=True)\n"
                  "    time.sleep(60)\n")
        holder = subprocess.Popen([sys.executable, "-B", "-c", script], cwd=runner.ROOT,
                                  env={**os.environ, "GOL_RUNS_DIR": tmp},
                                  stdout=subprocess.PIPE, text=True)
        try:
            assert holder.stdout.readline().strip() == "held"
            assert gol_store.held(run_id), "another process's hold was not seen"
            holder.send_signal(signal.SIGKILL)
            holder.wait(timeout=10)
            assert not gol_store.held(run_id), "a dead holder still held the run"
        finally:
            if holder.poll() is None:
                holder.kill()
            holder.stdout.close()


def test_meta_written_from_two_threads_is_never_torn():
    """
    A running run rewrites its metadata every iteration while the page may
    rename it, both by reading the file, changing it and writing it back.
    Unlocked, the later write carried the earlier read and the rename was
    lost; with one temporary name for both, a write could fail outright.
    """
    import threading
    import gol_store

    with scratch_runs():
        run_id = gol_store.create_run("x", small(seed=75))["id"]

        def write(key):
            for i in range(150):
                gol_store.update_meta(run_id, **{key: i})

        threads = [threading.Thread(target=write, args=(key,)) for key in ("iteration", "name")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        meta = gol_store.load_meta(run_id)
        assert (meta["iteration"], meta["name"]) == (149, 149), meta


def test_a_frame_index_survives_growing_past_five_digits():
    """
    Frame names are zero-padded to five digits, but padding is a minimum.

    At index 100000 the name grows a digit. Reading the index from a fixed
    five-character slice turned that into 10000, which is not a harmless
    misreading: truncating a resumed run walks the directory asking whether
    each frame is at or after the cut, and a frame claiming to be 10000 when it
    is really 100000 is stepped straight over. Frames from a timeline the
    resumed world never lived through would stay on disk, which is the one
    thing the store promises cannot happen.
    """
    import gol_store

    for index in (0, 1, 99999, 100000, 123456, 9999999):
        name = os.path.basename(gol_store.frame_path("GOL_00_00_00_n001", index))
        assert gol_store.frame_index(name) == index, name

    for other in ("checkpoint.npz", "meta.json", "frame_.json.gz",
                  "frame_00001.json.gz.tmp", "frame_abc.json.gz"):
        assert gol_store.frame_index(other) is None, other


def test_a_truncated_resume_removes_frames_past_a_hundred_thousand():
    """The same thing, exercised through the call that actually matters."""
    import gol_store

    with scratch_runs():
        run_id = "GOL_00_00_00_n001"
        os.makedirs(gol_store.frames_dir(run_id))
        kept, cut = 99998, 100001
        for index in (kept, cut):
            with open(gol_store.frame_path(run_id, index), "w") as f:
                f.write("{}")

        gol_store.truncate_frames_from(run_id, 100000)

        assert os.path.exists(gol_store.frame_path(run_id, kept)), \
            "a frame before the cut was deleted"
        assert not os.path.exists(gol_store.frame_path(run_id, cut)), \
            "a frame past the cut survived the truncation"


def test_copying_a_run_forks_it_rather_than_backing_it_up():
    """
    A duplicate is a run in its own right, starting where the original is.

    Its own id, its own directory, its own creation time — but every frame and
    the checkpoint, so it can be resumed and taken somewhere else while the
    original carries on. Whatever the original was doing, the copy is doing
    nothing: nothing is advancing it.
    """
    import gol_store

    with scratch_runs():
        meta = gol_store.create_run("first world", SimConfig())
        run_id = meta["id"]
        for index in range(4):
            gol_store.write_frame(run_id, index, {"ids": [1, 2], "at": index})
        gol_store.update_meta(run_id, status="running", iteration=42,
                              frame_count=4, error="something went wrong")

        copy = gol_store.copy_run(run_id)

        assert copy["id"] != run_id, "a copy must not share the original's id"
        assert copy["iteration"] == 42, "the copy should start where the original is"
        assert copy["status"] == "idle" and copy["error"] is None, \
            "nothing is advancing the copy, and it did not inherit the failure"
        assert gol_store.count_frames(copy["id"]) == 4, "the frames did not come along"
        assert gol_store.read_frame(copy["id"], 3) == gol_store.read_frame(run_id, 3)
        assert gol_store.load_meta(run_id)["status"] == "running", \
            "copying changed the original"

        # Independent from here on.
        gol_store.write_frame(copy["id"], 4, {"ids": [1], "at": 4})
        assert gol_store.count_frames(run_id) == 4
        assert gol_store.count_frames(copy["id"]) == 5


def test_a_run_size_is_kept_until_the_run_changes():
    """
    The size is cached against the run's folders, so it has to notice a write.
    A stale size would say a run takes less room than it does.
    """
    import gol_store

    with scratch_runs():
        run_id, world, written = unrecorded_run(3)
        before = gol_store.run_size_bytes(run_id)
        assert gol_store.run_size_bytes(run_id) == before
        write_frames(run_id, world, written, 2)
        after = gol_store.run_size_bytes(run_id)
        walked = sum(os.path.getsize(os.path.join(r, f))
                     for r, _, fs in os.walk(gol_store.run_dir(run_id)) for f in fs)
        assert after == walked > before, (before, after, walked)


# ---------------------------------------------------------------------------
# Brains
# ---------------------------------------------------------------------------

def test_every_brain_kind_runs_and_conserves_tokens():
    """
    The three kinds differ in what a weight is, not in the rules. Whatever a
    brain decides, the economy is still closed.
    """
    for kind in ("float", "float16", "binary"):
        cfg = small(brain_kind=kind, hidden_layers=[24, 20], seed=13)
        world = new_world(cfg)
        expected = sum(world.tokens.values())
        for _ in range(6):
            for frame in world.step(record_decisions=False):
                assert frame["summary"]["tokens"] == expected, f"{kind} lost tokens"
        assert world.G.number_of_nodes() > 0, f"{kind} died out immediately"


def test_weights_stay_in_the_shape_their_kind_promises():
    """A binary brain that quietly grew a 0.5 would not be a binary brain."""
    import numpy as np

    cfg = small(brain_kind="binary", hidden_layers=[24, 20])
    world = new_world(cfg)
    for _ in range(4):
        world.step(record_decisions=False)
    for node in list(world.G.nodes())[:20]:
        for W in world.brains[node].weights:
            assert W.dtype == np.int8
            assert set(np.unique(W)).issubset({-1, 0, 1}), "a weight left -1, 0, 1"

    cfg = small(brain_kind="float16", hidden_layers=[24, 20])
    world = new_world(cfg)
    for _ in range(4):
        world.step(record_decisions=False)
    for node in list(world.G.nodes())[:20]:
        for W in world.brains[node].weights:
            assert W.dtype == np.float16


def test_a_checkpoint_keeps_the_brain_kind():
    """
    Weights come back as the type they were saved as, or a binary brain
    resumes as something else entirely.
    """
    import numpy as np

    for kind, dtype in (("float", np.float64), ("float16", np.float16),
                        ("binary", np.int8)):
        cfg = small(brain_kind=kind, hidden_layers=[24, 20], seed=7)
        world = new_world(cfg)
        for _ in range(4):
            world.step(record_decisions=False)

        blob = {k: v.copy() for k, v in world.to_checkpoint().items()}

        # Run the original on before restoring. Restoring puts the random
        # stream back to where the checkpoint was taken, so doing it first
        # would leave the original consuming the stream the copy needs.
        straight_on = [f["summary"]["nodes"]
                       for _ in range(3) for f in world.step(record_decisions=False)]

        restored = GraphOfLife.from_checkpoint(blob, cfg)
        node = next(iter(restored.G.nodes()))
        assert restored.brains[node].weights[0].dtype == dtype, f"{kind} came back wrong"

        resumed = [f["summary"]["nodes"]
                   for _ in range(3) for f in restored.step(record_decisions=False)]
        assert straight_on == resumed, f"{kind} did not resume the same run"


def test_a_tie_is_not_a_no():
    """
    Integer outputs tie constantly where floats never do. Answering no to every
    tie would be a bias a lineage could not evolve out of, so an undetermined
    maximum falls back to a coin.
    """
    import numpy as np

    rng = np.random.RandomState(3)
    # mode says "take the maximum", and the two sides are equal.
    outcomes = {G_choose_binary(5.0, 5.0, 0.0, 1.0, rng) for _ in range(200)}
    assert outcomes == {True, False}, "a tie always fell the same way"

    # A clear preference is still obeyed exactly.
    assert G_choose_binary(5.0, 1.0, 0.0, 1.0, rng) is True
    assert G_choose_binary(1.0, 5.0, 0.0, 1.0, rng) is False


def test_a_binary_brain_with_gifting_reads_the_at_risk_flag_as_a_flag():
    """
    The binary encoder cuts an observation where the input layout says. It
    used to cut one flag in, always; with gifting there are two, so the
    at-risk flag was laddered as a magnitude and the last magnitude went in as
    a raw number — the same count of rows, so no shape check noticed.
    """
    import numpy as np
    cfg = small(brain_kind="binary", allow_gifting=True)
    brain = make_brain(cfg, 0, np.random.RandomState(0))
    kinds = cfg.input_kinds()
    x = np.zeros((cfg.n_inputs(), 1))
    x[kinds["flag"].stop - 1, 0] = 1.0              # the at-risk flag
    x[kinds["magnitude"].stop - 1, 0] = 5.0         # the last magnitude
    encoded = brain.encode(x)[:, 0]
    assert len(encoded) == cfg.binary_rows()
    assert encoded[:kinds["flag"].stop].tolist() == [0, 1], "the flags pass straight through"
    assert encoded.max() <= 1, "something reached the brain that is not a bit"
    magnitudes = kinds["magnitude"].stop - kinds["magnitude"].start
    last = encoded[kinds["flag"].stop + (magnitudes - 1) * cfg.brain_bits:
                   kinds["flag"].stop + magnitudes * cfg.brain_bits]
    assert last.sum() > 1, "the last magnitude is spread over its ladder"


def test_a_binary_checkpoint_says_how_many_flags_its_brains_read():
    """
    A binary+gifting checkpoint written before the encoder read the layout
    holds weights trained on the old cut, and nothing about their shape says
    so: it is refused. A binary checkpoint without gifting was never wrong,
    and still loads.
    """
    with_gifts = small(brain_kind="binary", allow_gifting=True)
    blob = dict(new_world(with_gifts).to_checkpoint())
    assert int(blob["flags"]) == 2
    del blob["flags"]
    try:
        GraphOfLife.from_checkpoint(blob, with_gifts)
    except ValueError as exc:
        assert "flag" in str(exc), str(exc)
    else:
        raise AssertionError("an old binary+gifting checkpoint was resumed")

    plain = small(brain_kind="binary")
    old = dict(new_world(plain).to_checkpoint())
    del old["flags"]
    GraphOfLife.from_checkpoint(old, plain)


def test_the_form_is_told_the_shape_of_the_brain_it_would_build():
    """
    brain_shape reads an unallocated brain, so a built one has to agree with
    it. The new-run form used to do this arithmetic itself, and missed the
    input and six outputs gifting adds.
    """
    import numpy as np
    from GraphOfLife import brain_shape, make_brain
    for overrides in ({}, {"brain_kind": "float16"}, {"brain_kind": "binary"},
                      {"allow_gifting": False, "allow_revolutions": False,
                       "allow_handover": False}):
        cfg = SimConfig.for_new_run(**overrides)
        shape = brain_shape(cfg)
        brain = make_brain(cfg, 1, np.random.RandomState(1))
        built = sum(W.size for W in brain.weights) + sum(b.size for b in brain.biases)
        assert shape["weights"] == built, (overrides, shape["weights"], built)
        assert shape["firstLayer"] == brain.weights[0].shape[1], overrides
        assert shape["outputs"] == brain.weights[-1].shape[0], overrides
        assert shape["bytesPerWeight"] == brain.weights[0].dtype.itemsize, overrides


def test_every_brain_kind_has_a_preset_that_validates():
    """
    Choosing a brain should not also mean knowing what else to change.

    A binary brain needs wider layers and a gentler mutation rate, and getting
    the second one wrong kills runs rather than merely making them worse. The
    presets live with the engine so the form cannot drift from them.
    """
    kinds = SimConfig.MODES["brain_kind"]
    assert set(SimConfig.BRAIN_PRESETS) == set(kinds), \
        "every brain kind the engine accepts needs a preset"

    for kind in kinds:
        preset = SimConfig.BRAIN_PRESETS[kind]
        cfg = SimConfig(brain_kind=kind, **preset)
        cfg.validate()
        world = new_world(cfg)
        world.step(record_decisions=False)
        assert sum(world.tokens.values()) == cfg.total_tokens

    binary = SimConfig.BRAIN_PRESETS["binary"]
    floaty = SimConfig.BRAIN_PRESETS["float"]
    assert sum(binary["hidden_layers"]) > sum(floaty["hidden_layers"]), \
        "a binary unit carries a bit where a float carries many; it needs the room"
    assert binary["mutation_sparsity"] < floaty["mutation_sparsity"], \
        "a binary brain's smallest move is a whole step, so its rate must be gentler"


def test_a_binary_brain_spends_no_rows_on_things_that_are_already_bits():
    """
    The ladder is for magnitudes. Nothing else should be on it.

    Every input used to be spread across `brain_bits` thresholds spanning
    roughly -2 to 12, which is right for a logged token count and absurd for a
    value that is only ever 0 or 1: fifteen of its sixteen rows could never
    change. Three hundred of the first layer's eight hundred and sixty-four
    rows were permanently zero, carrying weights that were mutated for the
    whole of a run and could never affect anything.

    Now the is-self flag, the message channels and the noise are one row each,
    and every one of those rows does something.
    """
    import numpy as np

    cfg = small(brain_kind="binary", brain_bits=16, hidden_layers=[24, 16],
                message_amount=5, random_input_amount=5, seed=4)
    world = new_world(cfg)
    for _ in range(4):
        world.step(record_decisions=False)

    magnitudes = cfg.input_kinds()["magnitude"]
    assert cfg.binary_rows() == ((magnitudes.stop - magnitudes.start) * cfg.brain_bits
                                 + cfg.bit_inputs())
    brain = next(iter(world.brains.values()))
    assert brain.layer_sizes()[0] == cfg.binary_rows()

    rows = []
    original = world._observe

    def spy(u, candidates, *rest):
        x = world._inputs(u, candidates, *rest)
        rows.append(world.brains[u].encode(x))
        return original(u, candidates, *rest)

    world._observe = spy
    try:
        world.reproduction_phase(record_decisions=False)
    finally:
        world._observe = original

    encoded = np.hstack(rows)
    assert encoded.shape[0] == cfg.binary_rows()

    # Everything after the ladder is a bit that stands for itself.
    kinds = cfg.input_kinds()
    start = kinds["flag"].stop + (kinds["magnitude"].stop - kinds["magnitude"].start) * cfg.brain_bits
    tail = encoded[start:]
    assert tail.shape[0] == 4 * cfg.message_amount + cfg.random_input_amount
    dead = int((tail.max(axis=1) == tail.min(axis=1)).sum())
    assert dead == 0, f"{dead} message or noise rows can never change"
    assert set(np.unique(tail).tolist()) <= {0, 1}


def test_a_binary_checkpoint_refuses_a_ladder_it_was_not_written_for():
    """
    Splitting a magnitude's rows into a band and a place inside it keeps their
    number and changes what each means, so the shape check cannot see it: the
    binary brain writes its split into the checkpoint and checks it on the way
    back. Weights read under the wrong split would be nonsense that loads.
    """
    import numpy as np
    from GraphOfLife import GraphOfLife

    cfg = small(brain_kind="binary", seed=5)
    world = new_world(cfg)
    world.step(record_decisions=False)
    blob = world.to_checkpoint()
    assert tuple(int(v) for v in blob["ladder"]) == cfg.ladder_split()
    GraphOfLife.from_checkpoint(dict(blob), cfg)             # its own split loads

    for other in ({k: v for k, v in blob.items() if k != "ladder"},        # before the split
                  {**blob, "ladder": np.array([13, 3], dtype=np.int64)}):  # another split
        try:
            GraphOfLife.from_checkpoint(other, cfg)
        except ValueError as err:
            assert "cannot be carried across" in str(err)
        else:
            raise AssertionError("weights written under another ladder were loaded")

    # A float brain has no ladder, and its checkpoint carries none.
    floaty = small(seed=5)
    float_world = new_world(floaty)
    float_world.step(record_decisions=False)
    float_blob = float_world.to_checkpoint()
    assert "ladder" not in float_blob
    GraphOfLife.from_checkpoint(dict(float_blob), floaty)


def test_the_ladder_starts_where_its_values_start():
    """
    Nothing on the ladder can be negative, so the ladder should not be.

    It began at -2 because the noise and message inputs ran a little under
    zero. They are not on it any more — everything left is log1p of a count or
    a quantile of one — and three of its sixteen rungs sat under zero where
    nothing could ever reach them.
    """
    import numpy as np

    cfg = small(brain_kind="binary", brain_bits=16, hidden_layers=[24, 16], seed=8)
    world = new_world(cfg)
    for _ in range(3):
        world.step(record_decisions=False)

    log_deg, _neighs, q_tok, q_deg, log_tok, _risk = world._precompute_features()
    lowest = np.inf
    for u in sorted(world.G.nodes())[:20]:
        seen = world._inputs(u, [u] + sorted(world.G.neighbors(u)),
                             log_deg, q_tok, q_deg, log_tok, _risk)
        span = seen[cfg.input_kinds()["magnitude"]]
        lowest = min(lowest, float(span.min()))
    assert lowest >= 0.0, f"a laddered input went to {lowest}"

    thresholds = make_brain(cfg, 0).thresholds()
    assert thresholds.min() >= 0.0, \
        f"the ladder starts at {thresholds.min()}, below anything that can reach it"


def test_looking_at_many_candidates_is_looking_at_each_in_turn():
    """
    An agent's inputs are filled a row at a time across all its candidates,
    which is faster than building them one candidate at a time. It must still
    sense exactly what a look at each candidate in turn would, down to the
    noise: that is what keeps a seed giving the run it always gave.
    """
    import numpy as np

    for kind in ("float", "binary"):
        world = new_world(small(brain_kind=kind, allow_gifting=True, seed=4))
        for _ in range(3):
            world.step(record_decisions=False)
        log_deg, _neighs, q_tok, q_deg, log_tok, at_risk = world._precompute_features()
        rest = (log_deg, q_tok, q_deg, log_tok, at_risk)
        u = max(world.G.nodes(), key=lambda n: world.G.degree[n])
        candidates = [u] + sorted(world.G.neighbors(u))

        stream = world.rng.get_state()
        together = world._inputs(u, candidates, *rest)
        world.rng.set_state(stream)
        in_turn = np.column_stack([world._inputs(u, [v], *rest)[:, 0] for v in candidates])
        assert np.array_equal(together, in_turn), \
            f"{kind}: looking at every candidate at once sensed something different"


def test_a_binary_world_says_bits_and_hears_bits():
    """
    Its output layer hands back a count, and squashing that through tanh gave
    a value that was neither a bit nor a useful magnitude — eleven distinct
    values across a whole phase, then read back through a ladder that could
    only see the bottom of it. A binary world's messages are bits, and so is
    its noise.
    """

    cfg = small(brain_kind="binary", brain_bits=16, hidden_layers=[24, 16], seed=6)
    world = new_world(cfg)
    for _ in range(4):
        world.step(record_decisions=False)

    sent = [v for notes in world.messages.values() for vec in notes.values() for v in vec]
    assert sent, "wanted some messages to look at"
    assert set(sent) <= {0.0, 1.0}, f"a binary world sent non-bits: {sorted(set(sent))[:6]}"

    log_deg, _neighs, q_tok, q_deg, log_tok, _risk = world._precompute_features()
    u, v = sorted(world.G.nodes())[:2]
    looks = world._inputs(u, [v] * 40, log_deg, q_tok, q_deg, log_tok, _risk)
    seen = set(looks[-cfg.random_input_amount:].ravel().tolist())
    assert seen <= {0.0, 1.0}, f"a binary world's noise was not bits: {sorted(seen)[:6]}"


def test_the_float_brains_do_not_ladder_anything():
    """The ladder belongs to the binary brain; the others read values whole."""
    for kind in ("float", "float16"):
        cfg = small(brain_kind=kind)
        brain = new_world(cfg).brains[sorted(new_world(cfg).G.nodes())[0]]
        assert brain.layer_sizes()[0] == cfg.n_inputs(), \
            f"{kind} should take one row per input"

    cfg = small(brain_kind="float", random_input_amount=6, seed=2)
    world = new_world(cfg)
    features = world._precompute_features()
    u, v = sorted(world.G.nodes())[:2]
    vec = world._inputs(u, [v], features[0], features[2], features[3], features[4],
                        features[5])[:, 0]
    noise = vec[-cfg.random_input_amount:]
    assert not set(noise.tolist()) <= {0.0, 1.0}, \
        "a float world's noise should be a spread of magnitudes, not coins"


def test_a_checkpoint_refuses_a_brain_it_does_not_fit():
    """
    Weights are saved; the shape they were for is not. Loading them into a
    different architecture used to succeed and then die inside a matrix
    multiply several steps later, saying nothing about why.
    """
    import io
    import numpy as np

    cfg = small(brain_kind="binary", brain_bits=16, hidden_layers=[24, 16], seed=5)
    world = new_world(cfg)
    world.step(record_decisions=False)

    buffer = io.BytesIO()
    np.savez_compressed(buffer, **world.to_checkpoint())
    buffer.seek(0)

    wider = small(brain_kind="binary", brain_bits=16, hidden_layers=[40, 16], seed=5)
    with np.load(buffer) as blob:
        try:
            GraphOfLife.from_checkpoint(blob, wider)
        except ValueError as exc:
            assert "shape" in str(exc), exc
        else:
            raise AssertionError("a checkpoint loaded into the wrong architecture")

    buffer.seek(0)
    with np.load(buffer) as blob:
        again = GraphOfLife.from_checkpoint(blob, cfg)
    assert sum(again.tokens.values()) == sum(world.tokens.values())


def test_the_ladder_resolves_a_band_and_a_place_inside_it():
    """
    Two monotone fields beat one, because their resolutions multiply.

    One ladder of sixteen rungs resolves fifteen levels across a range of e^12
    in tokens, which makes a level a factor of 2.23 — an agent could not tell a
    hundred tokens from a hundred and eighty. Splitting the same sixteen rows
    into twelve for the band and four for the place inside it resolves
    thirty-six, and a level becomes a factor of about 1.4.

    The constraint the split has to respect is that a binary unit computes a
    sum of weights in -1, 0 and +1 and thresholds it, and that sum cannot
    weight a row by two to its position. Both fields stay monotone in the
    value, so a plain sum can still find the magnitude — which a place-value
    encoding would not allow, however much more it could in principle say.
    """
    import numpy as np

    cfg = SimConfig(brain_kind="binary", brain_bits=16)
    bands, within = cfg.ladder_split()
    assert bands + within == cfg.brain_bits, "the split must not change the width"
    assert within >= 1 and bands > within

    brain = make_brain(cfg, 0)
    edges = brain.thresholds()
    assert len(edges) == bands
    assert np.allclose(np.diff(edges), brain.band_width()), \
        "the reported edges must be the ones the encoder uses"

    def code(value):
        x = np.zeros((cfg.n_inputs(), 1))
        first = cfg.input_kinds()["magnitude"].start
        x[first, 0] = value
        rows = brain.encode(x)[first:first + cfg.brain_bits, 0]
        return tuple(int(v) for v in rows)

    seen = {code(v) for v in np.linspace(0.0, 12.0, 4000)}
    assert len(seen) >= 30, f"only {len(seen)} distinct codes; the split bought nothing"

    # The band field alone is still a ladder: monotone, and never skipping.
    for value in np.linspace(0.0, 12.0, 400):
        band = code(value)[:bands]
        assert list(band) == sorted(band, reverse=True), \
            f"the band field is not a ladder at {value}"

    # Saturates rather than wrapping.
    assert code(40.0) == code(12.0), "a value above the range must pin at the top"
    assert sum(code(0.0)) < sum(code(11.0)), "the bottom must read lower than the top"


def test_a_split_ladder_stays_readable_by_a_ternary_sum():
    """
    The measurement that decided the design, kept so it cannot quietly rot.

    Random units, because that is what evolution starts from: if the magnitude
    is not in reach of a random ternary sum, mutation has to find it with no
    gradient and no head start. A plain ladder scores about 0.53 and a
    place-value code about 0.19; the split has to stay near the ladder.
    """
    import numpy as np

    rng = np.random.default_rng(7)
    cfg = SimConfig(brain_kind="binary", brain_bits=16)
    brain = make_brain(cfg, 0)

    values = rng.uniform(0.0, 12.0, size=2000)
    x = np.zeros((cfg.n_inputs(), values.size))
    first = cfg.input_kinds()["magnitude"].start
    x[first] = values
    rows = brain.encode(x)[first:first + cfg.brain_bits].T.astype(float)

    draw = rng.random((300, cfg.brain_bits))
    weights = np.zeros_like(draw)
    weights[draw < 1 / 6] = -1
    weights[draw > 5 / 6] = 1

    def rank_corr(a, b):
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        ra -= ra.mean()
        rb -= rb.mean()
        denom = np.sqrt((ra @ ra) * (rb @ rb))
        return 0.0 if denom == 0 else float((ra @ rb) / denom)

    sums = rows @ weights.T
    readable = np.mean([abs(rank_corr(values, sums[:, u])) > 0.3
                        for u in range(sums.shape[1])])
    assert readable > 0.55, (
        f"only {100*readable:.0f}% of random ternary units can read the magnitude; "
        f"a plain ladder manages about 73% and place value about 26%")

    assert abs(rank_corr(values, rows.sum(axis=1))) > 0.9, \
        "the row count should still track the value"


def test_a_checkpoint_knows_how_it_encoded_its_magnitudes():
    """
    The row count did not change when the ladder was split, and the meaning of
    every row did. Weights written under one split are nonsense under another
    and nothing about their shape says so, so the split is written down.
    """
    import io
    import numpy as np

    cfg = small(brain_kind="binary", brain_bits=16, hidden_layers=[24, 16], seed=5)
    world = new_world(cfg)
    world.step(record_decisions=False)

    buffer = io.BytesIO()
    np.savez_compressed(buffer, **world.to_checkpoint())

    buffer.seek(0)
    with np.load(buffer) as blob:
        assert "ladder" in blob, "a binary checkpoint must record its split"
        stale = {k: blob[k] for k in blob.files if k != "ladder"}

    older = io.BytesIO()
    np.savez_compressed(older, **stale)
    older.seek(0)
    with np.load(older) as blob:
        try:
            GraphOfLife.from_checkpoint(blob, cfg)
        except ValueError as exc:
            assert "ladder" in str(exc) or "encoded" in str(exc), exc
        else:
            raise AssertionError("a checkpoint from before the split loaded silently")

    buffer.seek(0)
    with np.load(buffer) as blob:
        again = GraphOfLife.from_checkpoint(blob, cfg)
    assert sum(again.tokens.values()) == sum(world.tokens.values())


def test_a_brain_id_names_a_genotype_not_an_allocation():
    """
    A copy is the same genotype, so it keeps the same name.

    An id used to be handed out on every copy as well as every mutation, which
    made it an allocation counter: two agents holding byte-identical weights
    were recorded as unrelated, and the id linking one recorded brain to the
    next was itself never recorded, because a copy was mutated immediately and
    only the mutation reached a frame. Half the ids a run created never
    appeared in any frame and the genealogy could not be rebuilt from what was
    written down.

    Now an id changes only where the weights change.
    """
    cfg = small(seed=4)
    world = new_world(cfg)
    source = next(iter(world.brains.values()))

    clone = world._copy_brain(source)
    assert clone.brain_id == source.brain_id, "a copy is the same genotype"
    assert clone.parent_brain_id == source.parent_brain_id, "and the same ancestry"
    assert clone is not source and clone.weights[0] is not source.weights[0]
    assert all((a == b).all() for a, b in zip(clone.weights, source.weights))

    before = world.next_brain_id
    world._copy_brain(source)
    assert world.next_brain_id == before, "copying must not allocate an id"

    # Mutation is the only thing that makes a new genotype, and it records
    # where it came from.
    was = clone.brain_id
    while clone.brain_id == was:
        world._mutate_brain(clone)
    assert clone.parent_brain_id == was
    assert world.next_brain_id > before


def test_copies_of_one_genotype_are_counted_once():
    """
    `distinctBrains` counts genotypes now, so it has to be able to fall.

    While an id was handed out per copy it tracked the population almost
    exactly and could not report diversity at all.
    """
    cfg = small(seed=8)
    world = new_world(cfg)
    for _ in range(8):
        world.step(record_decisions=False)

    agents = world.G.number_of_nodes()
    genotypes = len({b.brain_id for b in world.brains.values()})
    assert genotypes <= agents
    assert genotypes < agents, (
        f"{genotypes} genotypes among {agents} agents — no two agents share "
        f"one, which is what the old allocation-per-copy behaviour looked like")


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------

def test_frame_arrays_stay_aligned():
    cfg = small()
    world = new_world(cfg)
    for _ in range(6):
        for frame in world.step(record_decisions=True):
            n = len(frame["ids"])
            for key in ("tokens", "brain_ids", "parent_brain_ids", "parent_ids", "delta"):
                assert len(frame[key]) == n, f"{key} is out of step with ids"


def test_delta_is_the_change_across_the_phase():
    cfg = small()
    world = new_world(cfg)
    previous = dict(world.tokens)   # the phase before the first one is the start
    for _ in range(6):
        for frame in world.step(record_decisions=False):
            for i, node in enumerate(frame["ids"]):
                before = previous.get(node, 0)
                assert frame["delta"][i] == frame["tokens"][i] - before
            previous = dict(zip(frame["ids"], frame["tokens"]))


def test_edges_only_reference_present_nodes():
    cfg = small()
    world = new_world(cfg)
    for _ in range(6):
        for frame in world.step(record_decisions=False):
            present = set(frame["ids"])
            for a, b in frame["edges"]:
                assert a in present and b in present


def test_a_frame_records_the_decisions_its_mechanics_say_it_does():
    """
    Every combination of the mechanics that add or take away a decision, a
    few iterations each: every record holds exactly the keys the engine's own
    statement of the contract, decision_keys, says it does.
    """
    from GraphOfLife import decision_keys
    for gifting, handover, revolutions, prune in itertools.product(
            (False, True), (False, True), (False, True), ("blotto", "reproduction", "both")):
        cfg = small(allow_gifting=gifting, allow_handover=handover,
                    allow_revolutions=revolutions, prune_after=prune, seed=5)
        expected = decision_keys(cfg)
        world = new_world(cfg)
        seen = set()
        for _ in range(4):
            for frame in world.step(record_decisions=True):
                decisions = frame["decisions"]
                if frame["phase"] == 1:
                    records = [("reproduction", decisions)]
                    records += [("birth", b) for b in decisions["births"]]
                else:
                    records = [("game", decisions)]
                    records += [("allocation", a) for a in decisions["allocations"]]
                    records += [("winner", w) for w in decisions["winners"]]
                for kind, record in records:
                    assert set(record) == expected[kind], (
                        f"{cfg.strain_id()}, prune after {prune}: a {kind} record holds "
                        f"{sorted(record)}, not {sorted(expected[kind])}")
                    seen.add(kind)
        assert seen == set(expected), f"{cfg.strain_id()}: never saw {set(expected) - seen}"


def test_a_frame_names_only_ancestors_that_were_themselves_recorded():
    """
    The genealogy has to be rebuildable from what is written down.

    Every parent a frame names should be a genotype that appeared in an
    earlier frame — otherwise the chain breaks there and the agent looks like
    a founder. A few strays are expected: a genotype made and killed inside one
    iteration never reaches a frame at all.
    """
    cfg = small(seed=6)
    world = new_world(cfg)

    seen = set()
    dangling = 0
    total = 0
    for _ in range(12):
        for frame in world.step(record_decisions=False):
            for brain, parent in zip(frame["brain_ids"], frame["parent_brain_ids"]):
                total += 1
                if parent != -1 and parent not in seen:
                    dangling += 1
            seen.update(frame["brain_ids"])

    share = dangling / max(1, total)
    assert share < 0.05, (
        f"{share:.0%} of the parents named in frames were never recorded "
        f"themselves; the genealogy cannot be rebuilt from the frames")


# ---------------------------------------------------------------------------
# Optional mechanics
# ---------------------------------------------------------------------------

def test_a_mechanic_can_be_switched_off():
    """Switching a rule off changes the brain, so the run must still start."""
    for mechanic in ("allow_handover", "allow_revolutions"):
        world = new_world(small(**{mechanic: False}))
        for _ in range(3):
            world.step(record_decisions=True)
        assert world.G.number_of_nodes() > 0, f"a run with {mechanic} off died immediately"


def test_output_layout_matches_the_configuration():
    for handover in (True, False):
        for revolutions in (True, False):
            cfg = small(allow_handover=handover, allow_revolutions=revolutions)
            world = new_world(cfg)
            node = next(iter(world.G.nodes()))
            rows = world.brains[node].weights[-1].shape[0]
            assert rows == cfg.n_outputs()


def test_statistics_absent_rather_than_zero_when_a_rule_is_off():
    """
    "Not part of these rules" and "allowed but nobody did it" are different
    findings, and a zero cannot tell them apart.
    """
    world = new_world(small(allow_revolutions=False))
    _, game = world.step(record_decisions=True)
    stats = gol_series.frame_stats(game)
    assert stats["revolutions"] is None
    assert stats["revoltShare"] is None


def test_every_agent_in_a_phase_reads_the_same_messages():
    """
    A phase must not let its own writes change what it is reading.

    Messages used to be written straight into the store the observation loop
    was reading from, so an agent saw a mixture: some signals from last phase,
    some written moments earlier in this one, and which it got depended on
    where its id fell in the loop. Seventeen per cent of all reads in a phase
    were of values written during that same phase — low ids systematically
    reading stale signals and high ids fresh ones, for no reason anyone chose.

    Writes now go to an outbox delivered once the phase is over.

    The pre-pass adds a delivery partway through, on purpose — that is the
    whole option — so with it on the rule is per pass rather than per phase:
    within any one sweep of the population, nobody's read changes under them.
    Checked both ways, because the property being protected is that a read
    never depends on where an id fell in a loop, and that holds either way.
    """
    import copy

    for prepass in (False, True):
        world = new_world(small(seed=3, message_prepass=prepass))
        for _ in range(3):
            world.step()

        for run in (world.reproduction_phase, world.blotto_phase):
            baseline = {"at": copy.deepcopy(world.messages)}
            changed = []
            original_input = world._inputs
            original_deliver = world._deliver_messages

            def watching(u, candidates, *args, **kwargs):
                for v in candidates:
                    for src, dst in ((u, u), (u, v), (v, u), (v, v)):
                        if world.messages.get(src, {}).get(dst) != baseline["at"].get(src, {}).get(dst):
                            changed.append((src, dst))
                return original_input(u, candidates, *args, **kwargs)

            # A delivery ends one sweep and begins the next, so that is where
            # the comparison is allowed to move on.
            def delivering(outbox):
                original_deliver(outbox)
                baseline["at"] = copy.deepcopy(world.messages)

            world._inputs = watching
            world._deliver_messages = delivering
            try:
                run(record_decisions=False)
            finally:
                world._inputs = original_input
                world._deliver_messages = original_deliver

            assert not changed, (
                f"with message_prepass={prepass}, {len(changed)} reads returned a "
                f"message that had changed mid-sweep, e.g. {changed[:3]}")


def test_a_phase_looks_exactly_as_often_as_it_was_asked_to():
    """
    One pass per agent, or two if a pre-pass was asked for. Never a spare one.

    The game phase used to observe twice unconditionally: once to write
    messages, once to place stakes. That second look is now a choice, and the
    cost of the choice is exactly one extra forward pass per agent per phase —
    so the count is worth pinning down, in both directions.

    Reproduction's acting pass skips agents who cannot afford a child, so it
    looks no more than once each; the pre-pass gives everyone a turn, which is
    why the counts are compared against a ceiling rather than an equality.
    """
    for prepass, passes in ((False, 1), (True, 2)):
        world = new_world(small(seed=3, message_prepass=prepass))
        world.step()

        for name, run in (("reproduction", world.reproduction_phase),
                          ("game", world.blotto_phase)):
            present = world.G.number_of_nodes()
            calls = []
            original = world._observe

            def counting(*args, **kwargs):
                calls.append(1)
                return original(*args, **kwargs)

            world._observe = counting
            try:
                run(record_decisions=False)
            finally:
                world._observe = original

            assert len(calls) <= present * passes, (
                f"the {name} phase made {len(calls)} forward passes for {present} "
                f"agents with message_prepass={prepass}, wanted at most "
                f"{present * passes}")
            if prepass:
                assert len(calls) > present, (
                    f"the {name} phase made {len(calls)} forward passes for "
                    f"{present} agents, which is not enough for a pre-pass")


def test_a_child_is_never_poorer_than_the_neighbours_it_is_born_among():
    """
    Under child_floor = neighbours, an endowment below the median holding of the
    parent's neighbours is no child, however much above min_child it is; under the
    old rule, fixed, only min_child counts.
    """
    for rule, given in (("neighbours", (0, 9)), ("fixed", (8, 9))):
        world = new_world(small(seed=7, child_floor=rule, min_child=1, keep_home=0.0, valence=0))
        parent = next(u for u in world.G.nodes() if world.G.degree(u) >= 3)
        neighbours = sorted(world.G.neighbors(parent))
        for v, held in zip(neighbours, [5, 9, 20] + [9] * (len(neighbours) - 3)):
            world.tokens[v] = held
        assert (world._endowment(parent, 100, 8), world._endowment(parent, 100, 9)) == given, rule


def test_a_message_to_itself_can_carry_what_any_column_marked():
    """
    Under self_message = largest, what an agent writes to itself is the largest,
    number by number, of what it writes to any candidate, itself included; its
    neighbours read it as what it wrote to itself, so a mark one column makes
    reaches all of them. Under the old rule, own, some agent somewhere writes
    to itself less than it writes to a neighbour, or the option would change
    nothing. Either way the world keeps the same inputs and the same brains.
    """
    def messages(rule):
        world = new_world(small(seed=5, self_message=rule))
        for _ in range(3):
            world.step(record_decisions=False)
        # Read straight after a game, before anything is pruned: every agent's
        # notes as they were written.
        outbox_seen = {}
        deliver = world._deliver_messages

        def keep(outbox):
            outbox_seen.update({u: dict(notes) for u, notes in outbox.items()})
            deliver(outbox)
        world._deliver_messages = keep
        world.blotto_phase(record_decisions=False)
        return outbox_seen

    largest, own = messages("largest"), messages("own")
    assert largest and own
    for u, notes in largest.items():
        top = np.max(np.array(list(notes.values())), axis=0)
        assert np.allclose(notes[u], top), (u, notes[u], top)
    assert any(np.any(np.array(notes[u]) < np.max(np.array(list(notes.values())), axis=0) - 1e-9)
               for u, notes in own.items()), "under own every agent already wrote itself the largest"


def test_the_message_prepass_gives_the_acting_pass_messages_from_this_graph():
    """
    The whole point of the option, stated as the thing it changes.

    Without it a phase is one pass — observe, speak, act — so what an agent
    acts on was written by its neighbours a phase ago, before the births,
    deaths and conquests since. With it, everyone speaks first, that is
    delivered, and the pass that acts reads a generation written from the graph
    as it stands.

    Checked by watching what is actually in front of the acting pass rather
    than by counting deliveries, because a delivery that happened is not
    evidence that anybody read it.
    """
    import copy

    def what_the_acting_pass_sees(prepass):
        cfg = SimConfig(total_tokens=4000, message_prepass=prepass, seed=3)
        world = new_world(cfg)
        for _ in range(6):
            world.step(record_decisions=False)

        before = copy.deepcopy(world.messages)
        seen = {"in_prepass": False}

        real_prepass = world._message_prepass
        def prepass_wrap(step, features):
            seen["in_prepass"] = True
            real_prepass(step, features)
            seen["in_prepass"] = False
            seen["after_prepass"] = copy.deepcopy(world.messages)
        world._message_prepass = prepass_wrap

        real_observe = world._observe
        def observe(u, candidates, *rest):
            if "at_act" not in seen and not seen["in_prepass"]:
                seen["at_act"] = copy.deepcopy(world.messages)
            return real_observe(u, candidates, *rest)
        world._observe = observe

        world.reproduction_phase(False)
        return before, seen, copy.deepcopy(world.messages)

    before, seen, after = what_the_acting_pass_sees(False)
    assert seen["at_act"] == before, \
        "without the pre-pass the acting pass should be reading last phase's messages"
    assert after != seen["at_act"], "the acting pass should still write messages"

    before, seen, after = what_the_acting_pass_sees(True)
    assert seen["at_act"] == seen["after_prepass"], \
        "with the pre-pass the acting pass should be reading what the pre-pass just delivered"
    assert seen["at_act"] != before, \
        "with the pre-pass the acting pass should not be reading last phase's messages"
    assert after != seen["at_act"], \
        "the acting pass must keep writing its own messages, not only consume the pre-pass's"


def test_the_message_prepass_speaks_for_everyone_including_the_broke():
    """
    An agent with nothing is still there and can still be seen.

    The reproduction phase's acting pass skips anyone who cannot afford a
    child, so leaving the pre-pass to follow that rule would silence exactly
    the agents whose neighbours most need to know about them.
    """

    cfg = SimConfig(total_tokens=4000, message_prepass=True, seed=7)
    world = new_world(cfg)
    for _ in range(6):
        world.step(record_decisions=False)

    world.tokens[sorted(world.G.nodes())[0]] = 0
    broke = [u for u in world.G.nodes() if world.tokens.get(u, 0) <= 0]
    assert broke, "wanted at least one agent holding nothing"

    spoke = []
    real_emit = world._emit_messages
    world._emit_messages = lambda u, t, Y, o: (spoke.append(u), real_emit(u, t, Y, o))[1]
    world._message_prepass("repro.messages", world._precompute_features())

    for u in broke:
        assert u in spoke, f"agent {u} holds nothing and was not given a turn to speak"


def test_the_message_prepass_changes_nothing_it_should_not():
    """Tokens stay conserved and a seeded run stays reproducible with it on."""

    for prepass in (False, True):
        cfg = SimConfig(total_tokens=3000, message_prepass=prepass, seed=11)
        world = new_world(cfg)
        for _ in range(8):
            world.step(record_decisions=False)
            assert sum(world.tokens.values()) == cfg.total_tokens, \
                f"tokens leaked with message_prepass={prepass}"

    def run():
        world = new_world(SimConfig(total_tokens=3000, message_prepass=True, seed=11))
        for _ in range(8):
            world.step(record_decisions=False)
        return sorted(world.tokens.items())

    assert run() == run(), "a seeded run with the pre-pass is not reproducible"


def test_a_prepass_without_messages_is_refused():
    """
    A pass that exists only to send messages has nothing to do without them.

    Refused rather than quietly ignored: a setting that is accepted and then
    does nothing is worse than one that says why it cannot be had.
    """
    try:
        SimConfig.from_dict({"message_prepass": True, "exchange_messages": False})
    except ValueError:
        pass
    else:
        raise AssertionError("a pre-pass without messages should not validate")

    assert SimConfig.from_dict({"message_prepass": True}).message_prepass
    assert SimConfig.from_dict({}).message_prepass is False, \
        "a run recorded before the option existed must read as having run without it"


def test_the_pre_pass_is_on_for_new_runs_and_off_for_old_ones():
    """
    Turning a default on must not reach backwards.

    A run recorded before the option existed ran one pass per phase. Reading
    its stored configuration as though it had used a pre-pass would change what
    a resumed run does, which is the whole reason LEGACY_WHEN_ABSENT exists.
    """
    assert SimConfig().message_prepass is True, "new runs should get the pre-pass"

    # Read back off disk: a key that is not there says what that run did.
    assert SimConfig.from_dict({"total_tokens": 10000}).message_prepass is False, \
        "a configuration written before the option existed must read as off"
    assert SimConfig.from_dict({"total_tokens": 10000,
                                "message_prepass": True}).message_prepass is True

    # Arriving from outside: a key that is not there says nothing about the
    # past, so it means today's default. Asking the API for a world without
    # naming the pre-pass used to quietly get one without it.
    assert SimConfig.from_dict({"total_tokens": 10000}, stored=False).message_prepass is True, \
        "a fresh request that omits the option should get the current default"
    assert SimConfig.from_dict({"total_tokens": 10000, "message_prepass": False},
                               stored=False).message_prepass is False, \
        "an explicit choice must survive either way"

    # The dangerous direction is the one that is not the default: a stored
    # config read as fresh would change what a resumed run does.
    import inspect
    assert inspect.signature(SimConfig.from_dict).parameters["stored"].default is True, \
        "reading a stored config must be what happens when nobody says otherwise"


# ---------------------------------------------------------------------------
# The control: decisions taken from noise
# ---------------------------------------------------------------------------

def test_a_random_world_never_asks_its_brains_anything():
    """
    The control has to actually bypass the brain, not merely disturb it.

    Checked by making the brain unusable: if anything still calls it, this
    raises. That is a stronger guarantee than comparing trajectories, which
    could match by luck or diverge for reasons that have nothing to do with
    whether the forward pass happened.
    """
    import GraphOfLife as G

    world = new_world(SimConfig(total_tokens=600, n_nodes=30, k_neighbors=4,
                                seed=3, hidden_layers=[6], random_decisions=True))

    def refuse(self, X):
        raise AssertionError("a control world consulted a brain")

    # Patched on the class: Brain has __slots__, so an instance cannot be given
    # a different method, and newborns would arrive with working ones anyway.
    original = G.Brain.forward
    G.Brain.forward = refuse
    try:
        for _ in range(8):
            world.step(record_decisions=False)
    finally:
        G.Brain.forward = original


def test_the_control_is_a_mechanic_and_says_so_in_the_name():
    """A run taken from noise must not be filed under the same algorithm."""
    assert SimConfig().strain_id() == "gol-1"
    assert SimConfig(random_decisions=True).strain_id() == "gol-1+random_decisions"
    # And it is off unless asked for, or every run ever made would be a control.
    assert SimConfig().random_decisions is False


def test_an_ordinary_world_still_reads_its_inputs():
    """
    The other half of the guarantee, or the test above would pass on a world
    that had stopped using its brains entirely.
    """
    import GraphOfLife as G

    world = new_world(SimConfig(total_tokens=600, n_nodes=30, k_neighbors=4,
                                seed=3, hidden_layers=[6]))
    asked = []
    original = G.Brain.forward

    def counted(self, X):
        asked.append(1)
        return original(self, X)

    G.Brain.forward = counted
    try:
        world.step(record_decisions=False)
    finally:
        G.Brain.forward = original
    assert asked, "an ordinary world went a whole iteration without a forward pass"


# ---------------------------------------------------------------------------
# Edge upkeep
# ---------------------------------------------------------------------------

def test_a_newborns_links_survive_the_first_accounting():
    """
    A connection counts as used for the phase it was made in.

    Judged on token flow alone a newborn's links carry nothing in the phase
    they are created, so the very next prune would cut them and reproduction
    would build a graph that the next step tears straight back down. Every
    schedule and both windows have to agree about this, since the phase a link
    is born in is a different one under each.
    """
    for when in ("reproduction", "blotto", "both"):
        for window in ("phase", "iteration"):
            world = new_world(small(allow_gifting=True, prune_after=when,
                                    inactive_window=window))
            world.phase_count = 7
            parent = sorted(world.G.nodes())[0]
            child = world.next_agent_id
            world.G.add_node(child)
            world._register_agent(child, 5, world._new_brain(), parent)
            world._add_edge(parent, child)

            stale = world._stale_edges()
            assert world._edge_key(parent, child) not in stale, (
                f"a link made this phase was already stale under "
                f"prune_after={when}, inactive_window={window}")


def test_the_window_decides_how_long_an_unused_link_survives():
    """
    `phase` judges the phase just ended; `iteration` gives it the last two.

    The difference is exactly one phase of grace, and it is what lets a
    connection that carried a game-phase bid still be in credit when the
    reproduction phase settles up.
    """
    for window, still_there in (("phase", False), ("iteration", True)):
        world = new_world(small(inactive_window=window))
        u, v = sorted(world.G.edges())[0]
        world.phase_count = 10
        world.edge_active_at[world._edge_key(u, v)] = 9   # used one phase ago

        stale = set(world._stale_edges())
        assert (world._edge_key(u, v) not in stale) == still_there, (
            f"a link last used one phase ago should "
            f"{'survive' if still_there else 'lapse'} under {window}")


def test_the_schedule_decides_which_phase_settles_up():
    world_repro = new_world(small(prune_after="reproduction"))
    world_game = new_world(small(prune_after="blotto"))
    world_both = new_world(small(prune_after="both"))

    assert world_repro._prunes_after(1) and not world_repro._prunes_after(2)
    assert world_game._prunes_after(2) and not world_game._prunes_after(1)
    assert world_both._prunes_after(1) and world_both._prunes_after(2)


def test_a_gift_keeps_a_link_that_would_otherwise_lapse():
    """
    The whole point of gifting: tokens crossing a connection are use of it.

    Built rather than waited for, because whether an evolved agent chooses to
    give is not something a test can arrange. Two agents, one connection, no
    flow across it for long enough that it is due to be cut — then a gift, and
    it is not.
    """
    world = new_world(small(allow_gifting=True, prune_after="reproduction",
                            inactive_window="iteration"))
    u, v = sorted(world.G.edges())[0]
    key = world._edge_key(u, v)
    world.phase_count = 20
    world.edge_active_at[key] = 5           # idle for fifteen phases

    assert key in set(world._stale_edges()), "the link should be due to be cut"

    world._mark_flow(u, v)                   # a gift crosses it
    assert key not in set(world._stale_edges()), (
        "tokens crossed this link; it should no longer be stale")


def test_gifts_are_paid_from_what_reproduction_left():
    """
    An agent cannot promise the same tokens to a child and to a neighbour.

    The gift budget is a share of the purse *after* reproduction has taken its
    cut, so however generous both heads are the two together can never exceed
    what the agent held.
    """
    import numpy as np

    world = new_world(small(allow_gifting=True))
    u = sorted(world.G.nodes())[0]
    candidates = [u] + sorted(world.G.neighbors(u))

    # Every gift head maximally in favour, so the split is as large as the rule
    # allows rather than as large as this agent happens to want.
    Y = np.zeros((world.cfg.n_outputs(), len(candidates)))
    Y[world.heads["GIFT_FRACTION"], :] = [[10.0], [-10.0]]
    Y[world.heads["GIFT"], :] = [[10.0], [-10.0]]
    Y[world.heads["GIFT_MODE"], :] = [[-10.0], [10.0]]

    purse = 40
    gifts = world._choose_gifts(u, purse, candidates, Y)
    assert gifts, "maximal gift heads should produce at least one gift"
    assert sum(amount for _, _, amount in gifts) <= purse, (
        "gifts together exceeded the purse they were paid from")
    assert all(taker != u for _, taker, _ in gifts), (
        "a gift to oneself crosses no connection and is not a gift")


def test_gifting_off_means_no_gift_heads_and_no_risk_input():
    """
    A mechanic that is off costs the brain nothing.

    Gifting adds three output heads and an input flag, so leaving them in place
    when it is off would change the architecture of every run that does not use
    it — and a checkpoint saved under one shape cannot be resumed under another.
    """
    off, on = small(allow_gifting=False), small(allow_gifting=True)

    assert not [k for k in off.head_layout() if k.startswith("GIFT")]
    assert len([k for k in on.head_layout() if k.startswith("GIFT")]) == 3
    assert on.n_outputs() == off.n_outputs() + 6
    assert on.n_inputs() == off.n_inputs() + 1
    assert off.flag_inputs() == 1 and on.flag_inputs() == 2


def test_the_risk_flag_says_which_links_are_about_to_lapse():
    """
    The input that makes a gift a decision rather than a guess.

    It is the second flag row, and it is set for exactly the neighbours whose
    connection would be cut if nothing more crossed it.
    """
    world = new_world(small(allow_gifting=True, inactive_window="phase"))
    world.phase_count = 12
    u = max(world.G.nodes(), key=lambda n: world.G.degree[n])
    neighbours = sorted(world.G.neighbors(u))

    # Everything idle, then one neighbour's link freshly used.
    for a, b in world.G.edges():
        world.edge_active_at[world._edge_key(a, b)] = 0
    safe = neighbours[0]
    world.edge_active_at[world._edge_key(u, safe)] = 12

    at_risk = set(world._stale_edges())
    features = world._precompute_features()
    log_deg, _n, q_tok, q_deg, log_tok, _ = features

    seen = world._inputs(u, neighbours + [u], log_deg, q_tok, q_deg, log_tok, at_risk)
    for i, v in enumerate(neighbours):
        expected = 0.0 if v == safe else 1.0
        assert seen[1, i] == expected, f"risk flag wrong for the link {u}-{v}"

    # And an agent looking at itself has no connection to be told about.
    assert seen[1, -1] == 0.0


def test_weighted_redistribution_conserves_tokens_and_favours_the_rich():
    """
    `by_tokens` changes who the estate goes to, not how much of it there is.

    Conservation is the part that must hold exactly; the tilt is the part that
    makes it a different mechanic, and over many culls it is what turns the
    cleanup from a leveller into an engine of concentration.
    """

    for mode in SimConfig.REDISTRIBUTIONS:
        world = new_world(small(redistribution=mode))
        for _ in range(6):
            world.step(record_decisions=False)
        assert sum(world.tokens.values()) == world.cfg.total_tokens, (
            f"{mode} redistribution did not conserve tokens")

    # The tilt itself, on one cleanup with a pool to share and a clear favourite.
    world = new_world(small(redistribution="by_tokens"))
    rich = sorted(world.G.nodes())[0]
    for u in world.G.nodes():
        world.tokens[u] = 1
    world.tokens[rich] = 10_000
    world.cfg.total_tokens = sum(world.tokens.values())

    before = world.tokens[rich]
    world._cleanup_and_redistribute()
    # Nothing died, so nothing was shared; give it something to share.
    world.cfg.tokens_created_per_phase = 5000
    world._cleanup_and_redistribute()
    assert world.tokens[rich] > before, (
        "weighting by holdings should send most of the pool to the largest holder")


def test_the_poorest_are_raised_to_one_level_before_anyone_else_gets_anything():
    """
    `poorest` pours the estate like water on an uneven floor.

    The lowest holdings rise to one common level, as high as the pool reaches;
    nobody already above it gets a token; and the whole tokens left over lift
    some of those at the level by one, never by more, since enough of them to
    lift everyone there would have raised the level itself.
    """
    world = new_world(small(redistribution="poorest"))
    nodes = sorted(world.G.nodes())
    for i, u in enumerate(nodes):
        world.tokens[u] = 1 + 3 * i
    before = dict(world.tokens)
    pool = 4 * len(nodes) + 1

    assert world._share_out(pool) == pool
    assert sum(world.tokens.values()) == sum(before.values()) + pool, "tokens are conserved"
    gained = [u for u in nodes if world.tokens[u] > before[u]]
    level = min(world.tokens.values())
    assert level > min(before.values()), "the poorest should have been raised"
    assert all(world.tokens[u] in (level, level + 1) for u in gained), (
        "everyone who was given something should end at the level or one above it")
    assert all(before[u] >= level for u in nodes if u not in gained), (
        "an agent below the level was passed over")


def test_newborns_and_parents_inherit_only_from_this_iterations_births():
    """
    `newborns` gives the estate to the children born this iteration, `parents`
    to their parents, once per child. A founder, a resurrected agent or an
    agent restored from a checkpoint has no parent and is nobody's newborn; a
    parent that has died receives nothing. With no birth at all both fall back
    to `uniform`, draw for draw.
    """
    def world_with_births(rule):
        world = new_world(small(redistribution=rule))
        nodes = sorted(world.G.nodes())
        first, second, lone = nodes[1], nodes[2], nodes[3]
        for child in nodes[4:7]:
            world.parent_of[child] = first
            world.born_at[child] = world.iteration
        world.parent_of[nodes[7]] = second
        world.born_at[nodes[7]] = world.iteration
        world.parent_of[nodes[8]] = 10 ** 9           # its parent is no longer alive
        world.born_at[nodes[8]] = world.iteration
        world.parent_of[lone] = first                  # born in an earlier iteration
        world.born_at[lone] = world.iteration - 1
        return world, nodes

    world, nodes = world_with_births("newborns")
    before = dict(world.tokens)
    assert world._share_out(600) == 600
    gained = {u for u in nodes if world.tokens[u] > before[u]}
    assert gained and gained <= set(nodes[4:9]), f"only this iteration's children may inherit: {gained}"
    assert sum(world.tokens.values()) == sum(before.values()) + 600

    world, nodes = world_with_births("parents")
    before = dict(world.tokens)
    assert world._share_out(600) == 600
    gained = {u: world.tokens[u] - before[u] for u in nodes if world.tokens[u] > before[u]}
    assert set(gained) == {nodes[1], nodes[2]}, f"only living parents may inherit: {gained}"
    assert gained[nodes[1]] > gained[nodes[2]], "three children should earn more than one"
    assert sum(world.tokens.values()) == sum(before.values()) + 600

    # Founders are nobody's children: the same draws as `uniform`.
    for rule in ("newborns", "parents"):
        a, b = new_world(small(redistribution=rule)), new_world(small(redistribution="uniform"))
        a._share_out(500)
        b._share_out(500)
        assert a.tokens == b.tokens, f"{rule} without a birth should share out as uniform does"


def test_a_life_past_max_age_is_bought_a_token_an_iteration():
    """
    Under buy_life an agent at max_age lives on by paying one token into the
    estate of the dead, once an iteration — at the first cleanup, not the
    second — and an agent that would have to give its last token dies.
    """
    world = new_world(small(max_age=5, buy_life=True))
    nodes = sorted(world.G.nodes())
    rich, poor = nodes[1], nodes[2]
    world.born_at[rich] = world.born_at[poor] = world.iteration - 5
    world.tokens[rich], world.tokens[poor] = 7, 1
    total = sum(world.tokens.values())
    report = world._cleanup_and_redistribute()
    assert report["bought"] >= 1 and world.G.has_node(rich) and not world.G.has_node(poor)
    assert world.tokens[rich] >= 6, "the old pay one token, and may receive a share of the estate"
    assert sum(world.tokens.values()) == total, "a bought life moves a token, it does not destroy one"
    held = world.tokens[rich]
    report = world._cleanup_and_redistribute()                # the second cleanup of the same iteration
    assert "bought" not in report and world.G.has_node(rich) and world.tokens[rich] >= held
    world.iteration += 1
    held = world.tokens[rich]
    world._cleanup_and_redistribute()
    assert world.G.has_node(rich) and world.tokens[rich] >= held - 1


def test_mates_among_the_parents_are_neighbours_with_a_living_child():
    """
    Under mix_mates = parents a newborn's brain is mixed only with a neighbour
    that has a living child of its own; with none, it is a copy of its parent's.
    """
    from GraphOfLife import NO_PARENT
    world = new_world(small(mix_at_birth=True, mix_mates="parents", hidden_layers=[16]))
    nodes = sorted(world.G.nodes())
    parent, mate, child = nodes[0], nodes[1], nodes[2]
    assert all(world.parent_of.get(u, NO_PARENT) == NO_PARENT for u in nodes), "founders have no parents"
    copy = world._inherit(parent, [parent, mate])
    assert copy.same_weights(world.brains[parent]), "with no parent among the neighbours, a copy"
    world.parent_of[child] = mate
    world._parents_at = -1                                  # the next phase works the parents out again
    mixed = world._inherit(parent, [parent, mate])
    assert not mixed.same_weights(world.brains[parent]), "a neighbour with a living child is a mate"


def test_a_world_whose_mates_are_parents_resumes_to_the_same_run():
    cfg = small(mix_at_birth=True, mix_mates="parents", hidden_layers=[16], seed=44)
    world = new_world(cfg)
    _recorded(world, 4)
    blob = {k: v.copy() for k, v in world.to_checkpoint().items()}
    straight_on = _recorded(world, 4)
    assert _recorded(GraphOfLife.from_checkpoint(blob, cfg), 4) == straight_on


def test_a_world_that_buys_lives_resumes_to_the_same_run():
    cfg = small(max_age=3, buy_life=True, seed=43)
    world = new_world(cfg)
    _recorded(world, 5)
    blob = {k: v.copy() for k, v in world.to_checkpoint().items()}
    straight_on = _recorded(world, 5)
    assert _recorded(GraphOfLife.from_checkpoint(blob, cfg), 5) == straight_on


def test_children_inherit_their_own_parents_estate():
    """
    `children` leaves each dead agent's estate to its own living children,
    whatever their age, and to nobody else; an estate with no living child, and
    a pool that is nobody's estate, are shared out as `uniform` does, draw for
    draw.
    """
    world = new_world(small(redistribution="children"))
    nodes = sorted(world.G.nodes())
    dead_a, dead_b, childless = 10 ** 9, 10 ** 9 + 1, 10 ** 9 + 2
    for child in nodes[1:4]:
        world.parent_of[child] = dead_a
        world.born_at[child] = world.iteration - 50     # grown up, a child all the same
    world.parent_of[nodes[4]] = dead_b
    before = dict(world.tokens)
    estates = {dead_a: 300, dead_b: 120, childless: 0}
    assert world._share_out(420, estates) == 420
    gained = {u: world.tokens[u] - before[u] for u in nodes if world.tokens[u] != before[u]}
    assert set(gained) <= set(nodes[1:5]), f"only the dead agents' children may inherit: {gained}"
    assert sum(gained[u] for u in nodes[1:4] if u in gained) == 300
    assert gained.get(nodes[4]) == 120
    assert sum(world.tokens.values()) == sum(before.values()) + 420

    # What has no heir — a childless estate, or a pool that is no one's — goes as uniform.
    for estates in ({childless: 500}, None):
        a, b = new_world(small(redistribution="children")), new_world(small(redistribution="uniform"))
        a._share_out(500, estates)
        b._share_out(500)
        assert a.tokens == b.tokens, "an estate without an heir should share out as uniform does"


def test_the_frozen_upkeep_settings_reproduce_the_old_engine():
    """
    `gol-1` has to keep meaning what it meant.

    These four mechanics change the engine's core loop — when edges are cut,
    what counts as use, an extra transfer step, an extra input row — so the
    frozen path through all of it has to be byte-identical to the path that
    existed before them. Anything else silently rewrites every result already
    recorded.
    """
    frozen = small(allow_gifting=False, prune_after="blotto",
                   inactive_window="phase", redistribution="uniform")
    assert frozen.strain_id() == "gol-1", "the frozen settings are not gol-1"
    assert frozen.n_inputs() == SimConfig(**{**dataclasses.asdict(frozen)}).n_inputs()

    # The engine takes the same route: no gift step, no risk flag, and the cut
    # falling after the game phase on the phase just ended.
    world = new_world(frozen)
    assert not world.cfg.allow_gifting
    assert world._window_phases() == 1
    assert world._prunes_after(2) and not world._prunes_after(1)
    assert "GIFT" not in world.heads


def test_the_head_layout_is_the_only_statement_of_where_the_rows_are():
    """
    build_heads reads cfg.head_layout() rather than counting the offsets again.

    It used to count them again, and the two drifted the moment a head was
    added: the layout gained the gift rows, this did not, and the run died
    reaching for a head that had no slice. One statement, checked here against
    every combination that changes the shape.
    """
    from GraphOfLife import build_heads

    for gifting in (False, True):
        for handover in (False, True):
            for revolutions in (False, True):
                cfg = small(allow_gifting=gifting, allow_handover=handover,
                            allow_revolutions=revolutions)
                layout = cfg.head_layout()
                heads = build_heads(cfg)

                assert set(heads) == (set(layout) - {"MESSAGE"}) | {"MESSAGE_START"}
                for name, (start, end) in layout.items():
                    if name == "MESSAGE":
                        assert heads["MESSAGE_START"] == start
                    elif name == "BLOTTO":
                        assert heads[name] == start
                    else:
                        assert heads[name] == slice(start, end), name

                # And the heads tile the output rows, each starting where the
                # one before it ends: a head laid over another, or past a gap,
                # would read rows that mean something else or nothing.
                spans = sorted(tuple(span) for span in layout.values())
                assert spans[0][0] == 0, spans
                assert all(a[1] == b[0] for a, b in zip(spans, spans[1:])), spans


def test_the_seed_graph_survives_its_first_accounting():
    """
    A connection cannot be cut before anybody has had a chance to use it.

    The seed graph is built before any phase has run. Stamped with the phase
    counter as it stands, every one of those connections arrives already a
    phase stale, and a run that settles up after reproduction against a
    single-phase window cut *the entire seed graph* at the end of its first
    reproduction phase — before one token had ever crossed it. The population
    then continued on newborn links alone.

    The same applies to a checkpoint written before upkeep was recorded: its
    connections have no history and must not be cut for lacking one.
    """
    for when in ("reproduction", "blotto", "both"):
        for window in ("phase", "iteration"):
            for gifting in (False, True):
                world = new_world(small(allow_gifting=gifting, prune_after=when,
                                        inactive_window=window))
                seeded = world.G.number_of_edges()
                assert seeded > 0

                # The very first accounting, whenever it falls due.
                world.phase_count += 1
                stale = world._stale_edges()
                assert not stale, (
                    f"{len(stale)} of {seeded} seed connections were stale at the "
                    f"first accounting under prune_after={when}, "
                    f"inactive_window={window}, allow_gifting={gifting}")


def test_a_resumed_run_does_not_cut_a_graph_it_has_no_history_for():
    """
    A checkpoint from before upkeep was tracked carries no activity record.

    Read as "never used", the first accounting after the resume would cut every
    connection in it at once.
    """
    world = new_world(small(prune_after="reproduction", inactive_window="phase"))
    for _ in range(2):
        world.step(record_decisions=False)

    blob = dict(world.to_checkpoint())
    del blob["edge_active_at"]          # as an older checkpoint would arrive

    resumed = GraphOfLife.from_checkpoint(blob, world.cfg)
    assert resumed.G.number_of_edges() > 0
    resumed.phase_count += 1
    assert not resumed._stale_edges(), (
        "a resumed run cut connections it simply had no history for")


def test_a_resumed_run_remembers_which_connections_were_used():
    """
    Which connections carried tokens, and when, is world state like any other.

    A resumed run has to know what the game phase before the checkpoint did,
    or its first accounting judges connections on a history it does not have —
    sparing everything, or cutting a graph that was busy moments earlier.
    Messages in flight are checkpointed for exactly this reason; this is the
    same argument about a different book.
    """
    world = new_world(small(allow_gifting=True, prune_after="reproduction",
                            inactive_window="iteration"))
    for _ in range(3):
        world.step(record_decisions=False)

    live = {e: at for e, at in world.edge_active_at.items() if world.G.has_edge(*e)}
    busy = {e for e, at in live.items() if at == world.phase_count}
    assert busy, "the game phase before the checkpoint moved nothing"

    resumed = GraphOfLife.from_checkpoint(dict(world.to_checkpoint()), world.cfg)

    assert resumed.phase_count == world.phase_count
    assert {e: at for e, at in resumed.edge_active_at.items()
            if resumed.G.has_edge(*e)} == live, "the activity record did not survive"
    assert busy == {e for e, at in resumed.edge_active_at.items()
                    if at == resumed.phase_count}, (
        "a resumed run forgot which connections the last game phase used")

    # And so the next accounting falls exactly as it would have.
    assert sorted(resumed._stale_edges()) == sorted(world._stale_edges())


def test_no_legacy_entry_restates_the_frozen_default():
    """
    A legacy entry that matches the frozen default is a line that does nothing.

    An absent key already resolves to the frozen default, so naming a mechanic
    whose pre-existing behaviour *is* that default changes no reading of any
    stored configuration. It is not merely noise: it buries the entries that do
    matter. The list reached seven such lines against two real ones, four of
    them added under a comment claiming they kept an old checkpoint loadable —
    the frozen defaults were what kept it loadable, and those entries were
    never consulted.

    So the rule is the assertion: an entry belongs here only if it differs.
    """
    import gol_config

    pointless = {
        name: value for name, value in SimConfig.LEGACY_WHEN_ABSENT.items()
        if name in gol_config.MECHANICS and gol_config.MECHANICS[name] == value
    }
    assert not pointless, (
        f"these legacy entries restate the frozen default and so do nothing: "
        f"{sorted(pointless)}. Delete them, or the two that matter cannot be "
        f"picked out from the ones that do not.")

    # And every entry has to name something that exists, or it is a typo that
    # silently never applies.
    unknown = set(SimConfig.LEGACY_WHEN_ABSENT) - {f.name for f in dataclasses.fields(SimConfig)}
    assert not unknown, f"legacy entries for fields that do not exist: {sorted(unknown)}"


# ---------------------------------------------------------------------------
# The rules of Part V: heredity, space and demography for open-ended evolution
# ---------------------------------------------------------------------------

#: Every rule of Part V switched on, at the values the pilots settled on.
PART_V = dict(mutate_on_replication=True, incumbency=1.5, birth_links=2,
              mend_on_death=True, prune_needs=2, valence=8, keep_home=0.3,
              max_age=12, min_child=4, allow_handover=False)


def test_the_rules_of_part_v_are_named_in_the_strain():
    cfg = small(**PART_V)
    name = cfg.strain_id()
    for part in ("birth_links=2", "incumbency=1.5", "keep_home=0.3", "max_age=12",
                 "mend_on_death", "min_child=4", "mutate_on_replication",
                 "prune_needs=2", "valence=8"):
        assert f"+{part}" in name, f"{part} is missing from {name}"


def test_the_rules_of_part_v_conserve_tokens_and_keep_one_world_alive():
    """
    With mending and redundant-only pruning, no death and no lapse can split
    the graph, so the cull never fires — and every agent keeps a token.
    """
    world = new_world(small(**PART_V))
    for _ in range(25):
        for frame in world.step(record_decisions=False):
            assert frame["summary"]["tokens"] == 3000
            assert frame["cleanup"]["orphaned"] == 0, "a piece was cut off"
            assert frame["cleanup"]["starved"] == 0, "keep_home let an agent starve"
        assert nx.is_connected(world.G)
        assert min(world.tokens.values()) >= 1


def test_the_rules_of_part_v_resume_to_the_same_run():
    """Every new rule reads only world state the checkpoint already carries."""
    cfg = small(seed=33, **PART_V)
    world = new_world(cfg)
    for _ in range(14):
        world.step(record_decisions=False)
    blob = {k: v.copy() for k, v in world.to_checkpoint().items()}
    straight_on = _recorded(world, 6)
    restored = GraphOfLife.from_checkpoint(blob, cfg)
    assert _recorded(restored, 6) == straight_on, "the resumed run diverged"


def test_without_world_wide_mutation_only_copies_change():
    """
    Under mutate_on_replication a brain that keeps its own node is the brain it
    was: only newborns and won nodes may carry a new genotype.
    """
    world = new_world(small(mutate_on_replication=True, mutation_probability=1.0))
    for _ in range(3):
        world.step(record_decisions=False)
    world.reproduction_phase(record_decisions=False)
    before = {u: world.brains[u].brain_id for u in world.G.nodes()}
    frame = world.blotto_phase(record_decisions=True)
    taken = {w["node"] for w in frame["decisions"]["winners"] if w["winner"] != w["node"]}
    kept = [u for u in world.G.nodes() if u in before and u not in taken]
    assert kept, "wanted agents that held their own nodes"
    for u in kept:
        assert world.brains[u].brain_id == before[u], "a brain changed where it sat"
    # And with mutation certain, every won node holds a new genotype.
    changed = [u for u in taken if world.G.has_node(u)
               and world.brains[u].parent_brain_id != -1
               and world.brains[u].brain_id not in before.values()]
    assert taken and changed, "no won node was a fresh copy"


def test_incumbency_weighs_only_the_home_stake():
    world = new_world(small(incumbency=1.5))
    offers = {7: 10, 3: 14}
    assert world._weighed(7, offers) == {7: 15.0, 3: 14}
    assert world._weighed(9, offers) == offers, "a node nobody defends is not weighed"
    assert new_world(small())._weighed(7, offers) is offers


def test_a_newborn_closes_triangles_with_its_parent():
    world = new_world(small(birth_links=2))
    frame = world.reproduction_phase(record_decisions=True)
    births = frame["decisions"]["births"]
    assert births, "wanted some births"
    for b in births:
        assert b["agent"] in b["links"], "a newborn was not joined to its parent"
        assert len(b["links"]) >= 3, "a newborn got fewer than two of its parent's neighbours"


def test_mending_rejoins_a_neighbourhood_split_by_a_death():
    """
    A star's centre dies: its five leaves would each be alone. Mending closes
    them in a ring, so they stay one piece and no new link is a bridge.
    """
    world = new_world(small(mend_on_death=True))
    G = world.G
    G.clear()
    centre, leaves = 0, [1, 2, 3, 4, 5]
    for v in leaves:
        world._add_edge(centre, v)
    made = world._remove_and_mend(centre)
    assert made == 5
    assert nx.is_connected(world.G) and set(world.G.nodes()) == set(leaves)
    assert not list(nx.bridges(world.G)), "a mended neighbourhood hangs on a bridge"

    # Two groups are joined once: a ring of two is the same link twice.
    world.G.clear()
    for a, b in [(0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (3, 4)]:
        world._add_edge(a, b)
    assert world._remove_and_mend(0) == 1 and nx.is_connected(world.G)


def test_mending_adds_nothing_to_a_neighbourhood_already_in_one_piece():
    world = new_world(small(mend_on_death=True))
    G = world.G
    G.clear()
    # A wheel: the rim is a cycle, so the hub's death splits nothing.
    rim = [1, 2, 3, 4, 5]
    for a, b in zip(rim, rim[1:] + rim[:1]):
        world._add_edge(a, b)
    for v in rim:
        world._add_edge(0, v)
    edges = world.G.number_of_edges()
    assert world._remove_and_mend(0) == 0
    assert world.G.number_of_edges() == edges - 5


def test_redundant_pruning_never_cuts_and_keeps_two_paths():
    """
    A square with one diagonal, every link unused. With prune_needs 1 a link
    may lapse when its ends share a neighbour; with 2, only when they share two.
    """
    def square(need):
        world = new_world(small(prune_needs=need))
        world.G.clear()
        world.edge_active_at.clear()
        for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]:
            world._add_edge(a, b, when=-10)
        return world

    one = square(1)
    gone = one._stale_edges()
    # The diagonal's ends share two neighbours; each side shares one. Taken in
    # order, (0, 1) goes, then (0, 2) no longer has 1 beside it, and so on —
    # whatever goes, what is left is connected.
    one._drop_edges(gone)
    assert gone and nx.is_connected(one.G)

    two = square(2)
    assert two._stale_edges() == [(0, 2)], "only the diagonal is doubly redundant"
    # And the old rule lets every unused link go, bridges or not.
    assert set(square(0)._stale_edges()) == {(0, 1), (1, 2), (2, 3), (0, 3), (0, 2)}


def test_valence_caps_the_links_a_brain_chooses_and_crowds_out_births():
    cfg = small(valence=8, allow_handover=False)
    world = new_world(cfg)
    start = dict(world.G.degree())
    born = 0
    for _ in range(8):
        frame = world.step(record_decisions=True)[0]
        born += len(frame["decisions"]["births"])
    assert born, "wanted some births"
    for u, d in world.G.degree():
        assert d <= max(8, start.get(u, 0)), f"agent {u} chose its way past its valence"


def test_keep_home_leaves_every_agent_a_token_and_a_parent_its_last():
    world = new_world(small(keep_home=0.01))
    for _ in range(10):
        repro, game = world.step(record_decisions=True)
        for b in repro["decisions"]["births"]:
            assert b["invested"] <= b["tokens_before"] - 1
        assert game["cleanup"]["starved"] == 0
        assert min(world.tokens.values()) >= 1


def test_nobody_outlives_max_age():
    world = new_world(small(max_age=5))
    aged = 0
    for _ in range(12):
        for frame in world.step(record_decisions=False):
            aged += frame["cleanup"]["aged"]
        assert max(world._age_of(u) for u in world.G.nodes()) <= 5
    assert aged > 0, "the founders should have died of age"


def test_no_child_is_born_with_less_than_min_child():
    world = new_world(small(min_child=7))
    seen = 0
    for _ in range(6):
        repro, _ = world.step(record_decisions=True)
        for b in repro["decisions"]["births"]:
            assert b["invested"] >= 7
            seen += 1
    assert seen, "wanted some births"


def test_a_mixed_brain_takes_each_unit_whole_from_one_brain_or_the_other():
    """
    mix_at_birth. With one hidden layer, a hidden unit's weights in, its bias
    and its weights out travel together, and each output's bias is drawn on
    its own; with more layers, each unit of every layer brings its weights in
    and its bias. Both brains give some units, and the mixture keeps the first
    brain's identity until the world gives it a new one.
    """
    import numpy as np

    rng = np.random.RandomState(3)
    for layers in ([9], [14, 12]):
        cfg = small(hidden_layers=layers)
        a, b = make_brain(cfg, 1, rng), make_brain(cfg, 2, rng)
        for x in (a, b):
            x.biases = [rng.normal(size=v.shape) for v in x.biases]   # founders' biases are all zero
        child = a.mixed_with(b, np.random.RandomState(5))
        assert child.brain_id == 1 and a.brain_id == 1 and b.brain_id == 2
        if len(layers) == 1:
            units = [lambda x, k=k: (x.weights[0][k], x.biases[0][k], x.weights[1][:, k])
                     for k in range(layers[0])]
            units += [lambda x, k=k: (x.biases[1][k],) for k in range(cfg.n_outputs())]
        else:
            units = [lambda x, i=i, k=k: (x.weights[i][k], x.biases[i][k])
                     for i, W in enumerate(a.weights) for k in range(W.shape[0])]
        sources = []
        for unit in units:
            from_a = all(np.array_equal(p, q) for p, q in zip(unit(child), unit(a)))
            from_b = all(np.array_equal(p, q) for p, q in zip(unit(child), unit(b)))
            assert from_a != from_b, "a unit is neither one brain's nor the other's, whole"
            sources.append(from_b)
        assert 0 < sum(sources) < len(sources), "one brain gave every unit"


def test_mixing_at_birth_makes_a_new_genotype_only_from_two_different_brains():
    """
    The mate is one of the parent's neighbours. A mixture of two different
    brains is a new genotype, the parent's its parent; with a mate of the
    parent's own genotype it is the parent's brain again and keeps its id;
    with no neighbour, and with mixing off, a birth copies without a draw.
    """
    import numpy as np

    world = new_world(small(mix_at_birth=True))
    parent, mate = sorted(world.G.nodes())[:2]
    pid = world.brains[parent].brain_id

    world.brains[mate] = world.brains[parent].copy()
    before = world.next_brain_id
    child = world._inherit(parent, [parent, mate])
    assert child.brain_id == pid and world.next_brain_id == before
    assert child.same_weights(world.brains[parent])

    world.brains[mate] = world._new_brain()
    before = world.next_brain_id
    child = world._inherit(parent, [parent, mate])
    assert child.brain_id == before and world.next_brain_id == before + 1
    assert child.parent_brain_id == pid and not child.same_weights(world.brains[parent])

    for w, candidates in ((world, [parent]), (new_world(small()), [parent, mate])):
        state = w.rng.get_state()[1].copy()
        copy = w._inherit(parent, candidates)
        assert copy.same_weights(w.brains[parent]) and copy.brain_id == w.brains[parent].brain_id
        assert np.array_equal(w.rng.get_state()[1], state), "a copy drew from the world's stream"


def test_mixing_at_birth_conserves_tokens_in_every_brain_kind():
    for kind in SimConfig.MODES["brain_kind"]:
        for layers in ([16], [24, 20]):
            world = new_world(small(mix_at_birth=True, brain_kind=kind, hidden_layers=layers, seed=13))
            expected = sum(world.tokens.values())
            for _ in range(6):
                for frame in world.step(record_decisions=False):
                    assert frame["summary"]["tokens"] == expected, f"{kind} {layers} lost tokens"
            assert world.G.number_of_nodes() > 0, f"{kind} {layers} died out"


def _decided(world, agent, **heads):
    """Make an agent's brain answer some heads the same way whatever it sees: (row values)."""
    import numpy as np
    brain = world.brains[agent].copy()
    W, b = brain.weights[-1], brain.biases[-1]
    for head, values in heads.items():
        rows = world.heads[head]
        W[rows] = 0
        b[rows] = np.array(values, dtype=b.dtype).reshape(-1, 1)
    world.brains[agent] = brain


def _line(world, n, tokens):
    """The world as a line of n agents, 0 - 1 - ... - n-1, each with these tokens."""
    world.G.remove_edges_from(list(world.G.edges()))
    for u in list(world.G.nodes()):
        if u >= n:
            world.G.remove_node(u)
            world._forget_agent(u)
    for u in range(n - 1):
        world._add_edge(u, u + 1)
    for u in range(n):
        world.tokens[u] = tokens


def test_a_search_pays_a_token_a_step_to_whom_it_enters_and_never_the_last():
    """link_search: a jump of k steps costs k tokens, each paid to the agent the step enters."""
    world = new_world(small(link_search="jump", hidden_layers=[16]))
    _line(world, 6, 10)
    total = sum(world.tokens.values())
    world._search_strangers([(0, 4)])
    assert sum(world.tokens.values()) == total, "a search made or lost tokens"
    assert world.tokens[0] <= 10 - 1, "a walk of four steps cost nothing"
    # A searcher with two tokens can pay for one step, whatever it asks for.
    world = new_world(small(link_search="jump", hidden_layers=[16]))
    _line(world, 6, 2)
    world._search_strangers([(0, 5)])
    assert world.tokens[0] == 1 and world.tokens[1] == 3, "the last token was spent"


def test_a_reach_costs_nothing_and_goes_as_far_as_the_tokens_would_pay():
    """link_search reach: a jump whose steps are free, as many as asked, the last token included."""
    world = new_world(small(link_search="reach", hidden_layers=[16]))
    _line(world, 8, 3)
    before = dict(world.tokens)
    for u in range(8):
        _decided(world, u, ACCEPT=[8, -8], LINK_MODE=[8, -8])
    found = world._search_strangers([(0, 3)])
    assert world.tokens == before, "a reach moved tokens"
    # Three free steps along the line end on 1 or 3: a stranger only at 3, which is linked.
    assert found in ([], [(0, 3, True)]), found


def test_a_link_to_a_stranger_needs_both_ends_unless_forced_and_room_at_both():
    import numpy as np

    def proposal(consent, target_says, valence=0):
        world = new_world(small(link_search="jump", link_consent=consent, valence=valence,
                                hidden_layers=[16]))
        _line(world, 4, 50)
        for u in range(4):
            _decided(world, u, ACCEPT=[8, -8], LINK_MODE=[8, -8])
        _decided(world, 2, ACCEPT=target_says, LINK_MODE=[8, -8])
        world.scouts.clear()
        # Two steps along the line can only end on 2, two links away, or back at 0.
        for seed in range(20):
            world.rng = np.random.RandomState(seed)
            before = world.G.number_of_edges()
            found = world._search_strangers([(0, 2)])
            if found:
                return found[0], world.G.number_of_edges() - before
        raise AssertionError("no walk ended on the stranger")

    (u, w, made), added = proposal("mutual", [8, -8])
    assert (u, w, made, added) == (0, 2, True, 1)
    (u, w, made), added = proposal("mutual", [-8, 8])
    assert (made, added) == (False, 0), "a stranger that said no was linked"
    (u, w, made), added = proposal("forced", [-8, 8])
    assert (made, added) == (True, 1), "a forced link waited for the stranger"
    (u, w, made), added = proposal("forced", [8, -8], valence=2)
    assert (made, added) == (False, 0), "a link was made to an agent at its valence"


def test_a_searcher_that_looks_steps_to_the_neighbour_it_likes_most():
    import numpy as np
    world = new_world(small(link_search="jump", link_steering="looking", hidden_layers=[16]))
    _line(world, 5, 10)
    features = world._precompute_features()
    start = world.heads["ACCEPT"].start

    def liking(scores):
        def observe(u, candidates, *rest):
            Y = np.zeros((world.output_rows, len(candidates)))
            Y[start, 1:] = scores
            return Y
        return observe
    world._observe = liking([0.5, 2.0])                       # 2's neighbours are 1 and 3
    assert world._search_step(0, 2, features) == 3
    world._observe = liking([2.0, 0.5])
    assert world._search_step(0, 2, features) == 1


def test_a_scout_goes_a_step_an_iteration_and_a_resumed_run_keeps_it():
    """link_search walk: one step a paid iteration, on from where the scout stood, kept in checkpoints."""
    world = new_world(small(link_search="walk", hidden_layers=[16]))
    _line(world, 7, 10)
    _decided(world, 0, ACCEPT=[-8, 8], LINK_MODE=[8, -8])     # never proposes: the scout walks on
    world.scouts.clear()
    world._search_strangers([(0, 1)])
    assert world.scouts == {0: 1}, "a first step goes to the only neighbour"
    for _ in range(6):
        was = world.scouts.get(0, 0)                         # a scout that walked home is home
        world._search_strangers([(0, 1)])
        assert abs(world.scouts.get(0, 0) - was) == 1, "a scout went more than one step"
    if 0 not in world.scouts:
        world._search_strangers([(0, 1)])
    was = world.scouts[0]
    world._search_strangers([])
    assert world.scouts[0] == was, "a scout moved in an iteration nobody paid for"

    cfg = small(link_search="walk", hidden_layers=[16], seed=23)
    world = new_world(cfg)
    for _ in range(4):
        world.step(record_decisions=False)
    assert world.scouts, "nobody sent a scout out"
    blob = {k: v.copy() for k, v in world.to_checkpoint().items()}
    straight_on = _recorded(world, 3)
    restored = GraphOfLife.from_checkpoint(blob, cfg)
    assert _recorded(restored, 3) == straight_on, "a resumed run lost its scouts"


def test_a_world_without_search_records_no_proposals():
    repro, _ = new_world(small()).step(record_decisions=True)
    assert "proposals" not in repro["decisions"]
    repro, _ = new_world(small(link_search="jump", hidden_layers=[16])).step(record_decisions=True)
    assert isinstance(repro["decisions"]["proposals"], list)


def test_a_world_that_mixes_at_birth_resumes_to_the_same_run():
    cfg = small(mix_at_birth=True, hidden_layers=[16], seed=41)
    world = new_world(cfg)
    _recorded(world, 4)
    blob = {k: v.copy() for k, v in world.to_checkpoint().items()}
    straight_on = _recorded(world, 4)
    assert _recorded(GraphOfLife.from_checkpoint(blob, cfg), 4) == straight_on


def test_a_tournament_plays_every_pair_home_and_away_and_rates_them():
    import gol_run
    import gol_store
    import gol_tournament as tour

    cfg = small(seed=65, archive_every=2, mutate_on_replication=True)
    with scratch_runs():
        run = gol_store.create_run("t", cfg)["id"]
        gol_run.advance(run, until=4)
        out = tour.play(run, T=2, coins=1)
        assert out["eras"] == [0, 2, 4]
        played = {(c["a"], c["b"], c["home"]) for c in out["contests"]}
        assert played == {(0, 2, 0), (0, 2, 2), (0, 4, 0), (0, 4, 4), (2, 4, 2), (2, 4, 4)}
        assert all(0 <= c["share"] <= 1 for c in out["contests"])
        assert out["elo"][0] == 0 and len(out["elo"]) == 3


def test_ratings_read_scores_as_odds():
    import gol_tournament as tour
    # B beats A three times in four, C beats B three times in four.
    results = [{"a": 0, "b": 1, "share": 0.75}, {"a": 1, "b": 2, "share": 0.75},
               {"a": 0, "b": 2, "share": 0.9}]
    elo, residual = tour.ratings([0, 1, 2], results)
    assert elo[0] == 0 and 150 < elo[1] < 250 and elo[2] > elo[1]
    # A tie is no difference at all.
    flat, _ = tour.ratings([0, 1], [{"a": 0, "b": 1, "share": 0.5}])
    assert abs(flat[1]) < 1e-9


def test_a_contest_cannot_change_a_brain():
    """Mutation is off in a contest, so every agent's brain is one of the two eras' own."""
    import gol_tournament as tour
    cfg = small(seed=66, mutate_on_replication=True, mutation_probability=1.0)
    world = new_world(cfg)
    early = world.to_checkpoint()
    for _ in range(3):
        world.step(record_decisions=False)
    late = world.to_checkpoint()
    import numpy as np
    blob = tour.mixed(late, early, late, cfg.message_amount, np.random.RandomState(1))
    ids = set(int(x) for x in blob["brain_ids"])
    contestant = GraphOfLife.from_checkpoint(blob, dataclasses.replace(cfg, mutation_probability=0.0))
    for _ in range(3):
        contestant.step(record_decisions=False)
    assert {contestant.brains[u].brain_id for u in contestant.G.nodes()} <= ids


def test_a_patch_contest_plants_each_era_as_one_region():
    """
    A patch contest deals era B's brains to one region, grown breadth-first
    from an agent drawn at random until it holds half the world, and era A's
    to the rest, so that a group which needs its own kind around it starts
    whole. A coin contest deals its brains exactly as it always has.
    """
    import numpy as np
    import gol_strategies
    import gol_tournament as tour
    cfg = small(seed=68)
    world = new_world(cfg)
    for _ in range(3):
        world.step(record_decisions=False)
    state = world.to_checkpoint()
    n = len(state["ids"])
    in_b = tour.halves(state, np.random.RandomState(5))
    assert in_b.sum() == n // 2
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(state["edges"].tolist())
    assert nx.is_connected(graph)
    assert nx.is_connected(graph.subgraph(np.flatnonzero(in_b).tolist())), "era B's region came apart"
    patch = tour.mixed(state, state, state, cfg.message_amount, np.random.RandomState(5), "patch")
    assert ((patch["brain_ids"] >= tour.LABEL_B) == in_b).all()
    coin = tour.mixed(state, state, state, cfg.message_amount, np.random.RandomState(5))
    flips = np.random.RandomState(5).random_sample(n) < 0.5
    assert ((coin["brain_ids"] >= tour.LABEL_B) == flips).all(), "the coin deal changed"
    assert tour.contest(cfg.to_dict(), state, state, state, 4, 5, plant="patch")["agents"] > 0
    trial = {"kind": "contest", "run": "r", "T": 4, "home": 0, "a": 0, "b": 1, "seed": 5}
    gol_strategies.check_trial({**trial, "plant": "patch"})
    try:
        gol_strategies.check_trial({**trial, "plant": "rows"})
    except ValueError:
        pass
    else:
        raise AssertionError("a contest dealt by neither coin nor patch was accepted")


def test_a_mask_changes_one_decision_of_a_resident():
    """
    A mask is a resident's own brain with its stakes written over: everything on
    its own node (home-hoarder) or on its poorest neighbour's (moving-hoarder).
    Every other number the brain answers is the resident's, the mask carries its
    strategy's id, and a world plays on with it.
    """
    import numpy as np
    import gol_strategies
    from GraphOfLife import build_heads
    cfg = small(seed=71)
    world = new_world(cfg)
    for _ in range(3):
        world.step(record_decisions=False)
    heads, lay = build_heads(cfg), cfg.input_layout()
    resident = next(iter(world.brains.values()))
    X = np.random.RandomState(2).normal(size=(cfg.n_inputs(), 5))
    X[lay["self"][0], :] = [1, 0, 0, 0, 0]
    X[lay["its_tokens"][0], :] = np.log1p([9, 7, 2, 5, 3])
    own = resident.forward(X)
    stakes = np.zeros(cfg.n_outputs(), dtype=bool)
    stakes[heads["BLOTTO"]] = stakes[heads["BLOTTO_MODE"]] = True
    for name, column in (("home-hoarder", 0), ("moving-hoarder", 2)):
        brain = gol_strategies.brain_for(cfg, name, resident)
        Y = brain.copy().forward(X)
        assert np.array_equal(Y[~stakes], own[~stakes]), f"{name} changed more than the stakes"
        scores = Y[heads["BLOTTO"], :].ravel()
        assert scores[column] > 0 and scores.sum() == scores[column], f"{name} staked elsewhere"
        assert Y[heads["BLOTTO_MODE"].start, 0] > Y[heads["BLOTTO_MODE"].start + 1, 0]
        assert brain.brain_id == gol_strategies.STRATEGY_IDS[name] and not brain.mutate(1, world.rng)
    assert np.array_equal(resident.forward(X), own), "the resident's own answer was written over"
    # A spreader hoards as its hoarder does while its neighbours together hold more (9 against 17) ...
    X[lay["own_tokens"][0], :] = np.log1p(9)
    for name, column in (("home-spreader", 0), ("moving-spreader", 2)):
        scores = gol_strategies.brain_for(cfg, name, resident).forward(X)[heads["BLOTTO"], :].ravel()
        assert scores[column] > 0 and scores.sum() == scores[column], f"{name} did not hoard"
    # ... and once it holds more than all of them, stakes on each of their nodes at least what its holder has.
    X[lay["own_tokens"][0], :] = np.log1p(18)
    for name in ("home-spreader", "moving-spreader"):
        Y = gol_strategies.brain_for(cfg, name, resident).forward(X)
        scores = Y[heads["BLOTTO"], :].ravel()
        assert scores[0] == 0 and np.allclose(scores[1:], [7, 2, 5, 3]), f"{name} did not spread"
        assert np.array_equal(Y[~stakes], resident.forward(X)[~stakes]), f"{name} changed more than the stakes"
        from GraphOfLife import _apportion
        assert (_apportion(scores, 18)[1:] >= np.array([7, 2, 5, 3])).all()
    alone = X[:, :1]
    assert gol_strategies.brain_for(cfg, "moving-hoarder", resident).forward(alone)[heads["BLOTTO"], 0] > 0
    patch = gol_strategies.plant(world, "home-hoarder", 1, 3)
    assert [world.brains[u].brain_id for u in patch] == [gol_strategies.STRATEGY_IDS["home-hoarder"]]
    before = world.tokens[patch[0]]
    world.step(record_decisions=False)
    if patch[0] in world.tokens:
        assert world.tokens[patch[0]] >= before, "an agent that staked everything at home ended with less"
    trial = {"kind": "invasion", "run": "r", "T": 4, "era": 0, "strategy": "moving-hoarder", "size": 1, "place": 1}
    gol_strategies.check_trial(trial)
    # A trial may change rules of the world it plays in, and play on once its strategy is gone.
    gol_strategies.check_trial({**trial, "rules": {"wealth_guard": "heads"}, "play_on": True})
    for rules in ({"no_such_rule": 1}, {"seed": 3}, "heads"):
        try:
            gol_strategies.check_trial({**trial, "rules": rules})
        except ValueError as exc:
            assert "rules" in str(exc)
        else:
            raise AssertionError(f"accepted the rules {rules!r}")


def test_a_contest_in_a_world_of_families_deals_each_brain_with_its_family():
    """
    Under pool = family a kept world holds every agent's family tag, and a
    contest deals brains away from the agents they were kept with. Each brain
    takes its family along, and the two eras' families are kept apart, so an
    era never pools its stakes with the other's, though both descend from the
    same founders.
    """
    import numpy as np
    import gol_tournament as tour
    cfg = small(seed=69, pool="family", tag_rate=0.5, mutation_probability=0.5)
    world = new_world(cfg)
    for _ in range(3):
        world.step(record_decisions=False)
    A = world.to_checkpoint()
    for _ in range(3):
        world.step(record_decisions=False)
    B = world.to_checkpoint()
    blob = tour.mixed(A, A, B, cfg.message_amount, np.random.RandomState(5))
    from_b = blob["brain_ids"] >= tour.LABEL_B
    picks = np.where(from_b, blob["brain_ids"] - tour.LABEL_B, blob["brain_ids"])
    assert from_b.any() and (~from_b).any()
    assert (blob["tags"][~from_b] == A["tags"][picks[~from_b]]).all(), "an era-A brain lost its family"
    assert (blob["tags"][from_b] == tour.LABEL_B + B["tags"][picks[from_b]]).all(), "an era-B brain lost its family"
    played = GraphOfLife.from_checkpoint(blob, cfg)
    sides = {played.family(b.brain_id) >= tour.LABEL_B for b in played.brains.values()
             if b.brain_id >= tour.LABEL_B}
    assert sides == {True}, "an era-B brain was counted in an era-A family"
    assert tour.contest(cfg.to_dict(), A, A, B, 3, 5)["agents"] > 0


def test_a_contest_ends_once_one_side_is_gone_with_the_result_it_would_have_had():
    """
    A contest keeps B's share after every iteration, and is decided once one
    side has no agent left: no brain changes and every copy keeps its side,
    so that side can never come back. It ends there, and played on to T the
    same contest ends exactly as it did.
    """
    import numpy as np
    import gol_tournament as tour
    cfg = small(seed=71, mutate_on_replication=True)
    world = new_world(cfg)
    A = world.to_checkpoint()
    for _ in range(10):
        world.step(record_decisions=False)
    B = world.to_checkpoint()
    T = 20
    out = tour.contest(cfg.to_dict(), B, A, B, T, 1)
    assert len(out["shares"]) < T and out["share"] in (0.0, 1.0), "not decided early: the test tests nothing"
    assert out["shares"][-1] == out["share"] and all(0 < s < 1 for s in out["shares"][:-1]), out["shares"]
    played = dataclasses.replace(cfg, mutation_probability=0.0, extinction_threshold=0)
    replay = GraphOfLife.from_checkpoint(tour.mixed(B, A, B, cfg.message_amount, np.random.RandomState(1)), played)
    replay.rng = np.random.RandomState(2)
    for _ in range(T):
        replay.step(record_decisions=False)
    ids = list(replay.G.nodes())
    is_b = np.array([replay.brains[u].brain_id >= tour.LABEL_B for u in ids])
    held = np.array([replay.tokens[u] for u in ids], dtype=float)
    assert ids and float(is_b.mean()) == out["share"]
    assert float(held[is_b].sum() / held.sum()) == out["tokens"]


def test_a_contest_whose_world_dies_out_has_no_result():
    """
    A world that empties is started again by the engine with one new agent,
    which is of neither era. Such a contest has no winner and no result; it
    used to count as place A holding every agent, because the new agent's
    brain has an id below place B's.
    """
    import gol_tournament as tour
    # Nobody can have a child and everybody dies at the age of two: the world empties in the contest.
    cfg = small(seed=72, max_age=2, min_child=10 ** 9)
    world = new_world(cfg)
    A = world.to_checkpoint()
    world.step(record_decisions=False)
    B = world.to_checkpoint()
    out = tour.contest(cfg.to_dict(), B, A, B, 10, 1)
    assert out["share"] is None and out["tokens"] is None and out["agents"] == 0, out
    assert out["shares"] and all(0 < s < 1 for s in out["shares"]), "one side was gone before the world died"
    assert tour.ratings([0, 1], [{"a": 0, "b": 1, **out}])[0] == [0.0, 0.0], "a contest without a result was rated"


def test_an_assay_of_controls_plays_the_world_as_it_was():
    """
    An assay marks some agents' brains and counts the agents that carry each
    mark. A mark changes nothing in the play: a world whose sites are all
    controls goes exactly as the kept world goes with mutation off.
    """
    import numpy as np
    import gol_tournament as tour
    cfg = small(seed=73, mutate_on_replication=True)
    world = new_world(cfg)
    for _ in range(5):
        world.step(record_decisions=False)
    kept = world.to_checkpoint()
    seen = []
    out = tour.assay(cfg.to_dict(), kept, 6, 9, "engine", 0, 12,
                     on_step=lambda w, t: seen.append(sorted(w.tokens.items())) and False)
    plain = GraphOfLife.from_checkpoint(dict(kept), dataclasses.replace(cfg, mutation_probability=0.0, extinction_threshold=0))
    plain.rng = np.random.RandomState(10)
    for t in range(6):
        plain.step(record_decisions=False)
        assert sorted(plain.tokens.items()) == seen[t], f"the marked world left the plain one at iteration {t + 1}"
    assert len(out["sites"]) == 12 and not any(s["mutant"] for s in out["sites"])
    assert all(len(s["series"]) == 7 and s["series"][0] == 1 and s["series"][-1] == s["count"] for s in out["sites"])
    assert out["agents"] == plain.G.number_of_nodes()
    # Every mark's count is the agents that carry it, so together they never exceed the world.
    assert 0 <= sum(s["count"] for s in out["sites"]) <= out["agents"]


def test_an_assay_changes_its_mutants_once_and_refuses_worlds_it_cannot_mark():
    """
    A mutant site's brain is changed once, by the engine's own mutation or in
    exactly so many of its numbers; a control's is not. Worlds that mix brains
    at birth or pool stakes are refused, and so is an operator that is neither.
    """
    import numpy as np
    import gol_tournament as tour
    cfg = small(seed=74, mutate_on_replication=True)
    world = new_world(cfg)
    kept = world.to_checkpoint()
    brain = world.brains[sorted(world.G.nodes())[0]]
    for k in (1, 7):
        copy = brain.copy()
        tour.nudged(copy, k, np.random.RandomState(k))
        changed = sum(int((a != b).sum()) for a, b in zip(copy.weights + copy.biases, brain.weights + brain.biases))
        assert 1 <= changed <= k, (k, changed)
    for operator in ("engine", 3):
        out = tour.assay(cfg.to_dict(), kept, 4, 5, operator, 6, 6)
        assert [s["mutant"] for s in out["sites"]] == [True] * 6 + [False] * 6
        assert all(s["tokens"] >= 1 and s["count"] >= 0 for s in out["sites"])
    for bad, words in (({"mix_at_birth": True}, "mixes brains"), ({"pool": "genotype"}, "pools stakes")):
        try:
            tour.assay({**cfg.to_dict(), **bad}, kept, 2, 1, "engine", 1, 1)
        except ValueError as exc:
            assert words in str(exc), exc
        else:
            raise AssertionError(f"an assay in a world with {bad} was played")
    for operator in ("gentle", 0, True):
        try:
            tour.assay(cfg.to_dict(), kept, 2, 1, operator, 1, 1)
        except ValueError as exc:
            assert "operator" in str(exc), exc
        else:
            raise AssertionError(f"an assay with operator {operator!r} was played")
    # The same seed marks the same agents; another world_seed plays them with other luck; a swap gives
    # every site another site's brain and says whose, with the site's own tokens and links.
    plain = tour.assay(cfg.to_dict(), kept, 4, 5, 1, 0, 8)
    again = tour.assay(cfg.to_dict(), kept, 4, 5, 1, 0, 8)
    other = tour.assay(cfg.to_dict(), kept, 4, 5, 1, 0, 8, world_seed=99)
    moved = tour.assay(cfg.to_dict(), kept, 4, 5, 1, 0, 8, swap=3)
    place = lambda out: [(s["tokens"], s["links"]) for s in out["sites"]]
    assert plain == again and place(other) == place(plain) == place(moved)
    assert [s["series"] for s in other["sites"]] != [s["series"] for s in plain["sites"]], "other luck, the same play"
    whose = [s["brain_of"] for s in moved["sites"]]
    assert sorted(whose) == list(range(8)) and all(w != j for j, w in enumerate(whose)), whose
    assert "brain_of" not in plain["sites"][0]
    # A world that dies out leaves no result.
    dying = small(seed=72, max_age=2, min_child=10 ** 9)
    w = new_world(dying)
    w.step(record_decisions=False)
    assert tour.assay(dying.to_dict(), w.to_checkpoint(), 10, 1, 1, 2, 2) == {"sites": None, "agents": 0}


def test_a_contest_counts_a_brain_mixed_at_birth_for_its_parents_era():
    """
    Where brains are mixed at birth, a newborn's brain is new even in a contest,
    with a fresh id below LABEL_B; it is of its parent's era. Here every brain
    is B's, so B must hold the whole world at the end, newborns and all.
    """
    import numpy as np
    import gol_tournament as tour
    cfg = small(seed=67, mix_at_birth=True, hidden_layers=[16])
    world = new_world(cfg)
    for _ in range(3):
        world.step(record_decisions=False)
    state = world.to_checkpoint()
    real = tour.mixed

    def every_brain_b(*args):
        blob = real(*args)
        blob["brain_ids"] = np.where(blob["brain_ids"] < tour.LABEL_B, blob["brain_ids"] + tour.LABEL_B,
                                     blob["brain_ids"])
        return blob

    tour.mixed = every_brain_b
    try:
        out = tour.contest(cfg.to_dict(), state, state, state, 8, 3)
    finally:
        tour.mixed = real
    assert out["agents"] > 0 and out["share"] == 1.0
    # The same contest played again shows that it had mixed newborns to count.
    replay = GraphOfLife.from_checkpoint(every_brain_b(state, state, state, cfg.message_amount,
                                                       np.random.RandomState(3)),
                                         dataclasses.replace(cfg, mutation_probability=0.0, extinction_threshold=0))
    replay.rng = np.random.RandomState(4)
    for _ in range(8):
        replay.step(record_decisions=False)
    assert any(replay.brains[u].brain_id < tour.LABEL_B for u in replay.G.nodes()), \
        "no brain was mixed at birth: the contest above tested nothing"


# ---------------------------------------------------------------------------
# Strains: which algorithm a run is
# ---------------------------------------------------------------------------

def test_every_setting_is_classified_as_one_of_the_three_kinds():
    """
    A new setting has to be declared a mechanic, a parameter or infrastructure.

    This is the guard that keeps the strain scheme honest. A mechanic left out
    of the table changes what a run does without changing its name, so two runs
    of different algorithms compare as the same one — and nothing anywhere else
    would notice.
    """
    import gol_config

    declared = (set(gol_config.MECHANICS)
                | set(gol_config.PARAMETERS)
                | set(gol_config.INFRASTRUCTURE))
    actual = {f.name for f in dataclasses.fields(SimConfig)}

    assert actual - declared == set(), (
        f"settings that are not classified: {sorted(actual - declared)}. Add "
        f"each to MECHANICS, PARAMETERS or INFRASTRUCTURE in gol_config.py — "
        f"see research/Research.md §5.1 for which is which")
    assert declared - actual == set(), (
        f"classified but not a setting: {sorted(declared - actual)}")

    overlap = set(gol_config.MECHANICS) & set(gol_config.PARAMETERS)
    assert not overlap, f"classified twice: {sorted(overlap)}"


def test_the_engines_world_refuses_the_pilots_rules():
    """
    Only the prototype's world plays SimConfig.proto. The engine's own, asked
    for one, refuses — a world run without the rule its run names would be
    another world under that world's name.
    """
    cfg = small(proto={"came_from": True})
    try:
        GraphOfLife(None, cfg, _empty=True)
    except ValueError as exc:
        assert "came_from" in str(exc)
    else:
        raise AssertionError("the engine's world ran a rule it does not play")


def test_the_pilots_rules_are_checked_and_named():
    """Only known rules, each at a value it may take, with what it needs; named one by one."""
    for bad, why in (({"came_from": False}, "default"), ({"mix": True}, "none of"),
                     ({"tag_rate": 2}, "probability"), ({"mate_pays": True}, "mix_at_birth"),
                     ({"pool": "family"}, "tag_rate"), ({"unit_token": True}, "grow"),
                     ({"link_token": True}, "valence"), ({"grow": True}, "one hidden layer")):
        try:
            small(proto=bad, valence=8).validate()
        except ValueError as exc:
            assert why in str(exc), (bad, str(exc))
        else:
            raise AssertionError(f"accepted {bad}")
    cfg = small(proto={"contest": "lottery", "came_from": True})
    assert cfg.strain_id().endswith("+proto.came_from+proto.contest=lottery")


def test_the_pilots_rules_add_their_rows_after_the_noise():
    """
    What a pilot's rule lets an agent see comes after the noise, in the
    prototype's order, so a pilot's brain reads its rows where the lab's does.
    """
    plain = small().input_layout()
    seeing = small(proto={"helped_by": True, "came_from": True, "kin_sense": True}).input_layout()
    assert list(seeing)[:len(plain)] == list(plain)
    assert list(seeing)[len(plain):] == ["same_side", "came_from", "helped_by"]
    assert small(proto={"helped_by": True}).n_inputs() == small().n_inputs() + 1


def test_a_default_world_is_the_baseline_strain():
    assert SimConfig().strain_id() == "gol-1"
    # Parameters are not part of the algorithm's name; otherwise every seed
    # would be its own strain and nothing could be grouped.
    varied = SimConfig(total_tokens=2500, n_nodes=50, seed=7,
                       hidden_layers=[12, 10], mutation_probability=0.1)
    assert varied.strain_id() == "gol-1"


def test_a_changed_mechanic_shows_up_in_the_name():
    assert SimConfig(brain_kind="binary").strain_id() == "gol-1+brain_kind=binary"
    assert SimConfig(exchange_messages=False).strain_id() == "gol-1+exchange_messages=false"
    assert SimConfig(tokens_created_per_phase=5).strain_id() == "gol-1+tokens_created_per_phase=5"

    # Alphabetical, so the same set of mechanics always spells the same strain
    # whatever order they were passed in.
    one = SimConfig(brain_kind="binary", allow_revolutions=False).strain_id()
    other = SimConfig(allow_revolutions=False, brain_kind="binary").strain_id()
    assert one == other == "gol-1+allow_revolutions=false+brain_kind=binary"


def test_the_frozen_defaults_are_what_a_bare_config_does():
    """
    The scheme only works if a mechanic's frozen default is its actual default.

    Otherwise `gol-1` would name a world nobody can build by asking for
    nothing, and every run would carry a strain listing mechanics it never
    changed.
    """
    import gol_config

    bare = SimConfig()
    for name, frozen in gol_config.MECHANICS.items():
        assert getattr(bare, name) == frozen, (
            f"{name} defaults to {getattr(bare, name)!r} but is frozen at "
            f"{frozen!r}. Changing a frozen default renames every existing "
            f"strain — bump SPEC instead")


def test_a_run_and_its_checkpoint_both_say_which_algorithm_they_are():
    cfg = small(brain_kind="binary")
    world = new_world(cfg)
    blob = world.to_checkpoint()

    assert "strain" in blob, "a checkpoint travels alone and must name its algorithm"
    assert str(blob["strain"]) == cfg.strain_id() == "gol-1+brain_kind=binary"

    # And it does not disturb restoring, which reads the keys it knows.
    restored = GraphOfLife.from_checkpoint(blob, cfg)
    assert set(restored.G.nodes()) == set(world.G.nodes())


# ---------------------------------------------------------------------------
# A flow: no cull, a source and a sink
# ---------------------------------------------------------------------------

def _books_add_up(world, where=""):
    assert world.tokens_held() == world.tokens_booked(), (
        f"{where}: the world holds {world.tokens_held()} tokens, its books say {world.tokens_booked()} "
        f"({world.tokens_start} + {world.tokens_in} in - {world.tokens_out} out)")


def _rebook(world):
    """After a test has set tokens by hand: the books begin again from what the world holds."""
    world.tokens_start = world.tokens_held() - world.tokens_in + world.tokens_out


def _one_phase_at_a_time(world, iterations, check):
    """Step a world as `step` does, calling `check(world, frame)` after every phase."""
    for _ in range(iterations):
        check(world, world.reproduction_phase(record_decisions=False))
        check(world, world.blotto_phase(record_decisions=False))
        world.iteration += 1


def _cut_off(world, piece):
    """Remove every link between `piece` and the rest of the world."""
    piece = set(piece)
    world._drop_edges([(u, v) for u in piece for v in list(world.G.neighbors(u)) if v not in piece])


def test_the_three_flow_settings_are_off_by_default_and_named_when_on():
    bare = SimConfig()
    assert (bare.cull, bare.source, bare.sink) == ("largest", "off", "off")
    assert bare.strain_id() == "gol-1"
    assert SimConfig(cull="off").strain_id() == "gol-1+cull=off"
    assert SimConfig(source="node").strain_id() == "gol-1+source=node"
    assert SimConfig(sink="agents").strain_id() == "gol-1+sink=agents"
    assert (SimConfig(sink="agents", source="node", cull="off", tokens_created_per_phase=9).strain_id()
            == "gol-1+cull=off+sink=agents+source=node+tokens_created_per_phase=9")
    for setting in ("cull", "source", "sink"):
        try:
            small(**{setting: "no-such-rule"}).validate()
        except ValueError as exc:
            assert setting in str(exc)
        else:
            raise AssertionError(f"accepted {setting} = no-such-rule")
    # A stored configuration from before these settings reads as the old rules.
    stored = small().to_dict()
    for setting in ("cull", "source", "sink"):
        stored.pop(setting)
    assert SimConfig.from_dict(stored).strain_id() == "gol-1"


def test_without_the_cull_every_piece_lives_on():
    import gol_series

    for mended in (False, True):
        world = new_world(small(cull="off", mend_on_death=mended))
        nodes = sorted(world.G.nodes())
        piece = nodes[:3]
        world._drop_edges([(u, v) for u in piece for v in piece if u < v])
        world._add_edge(piece[0], piece[1])
        world._add_edge(piece[1], piece[2])
        _cut_off(world, piece)
        alone = nodes[3]
        _cut_off(world, [alone])
        assert nx.number_connected_components(world.G) == 3
        before = sum(world.tokens.values())
        report = world._cleanup_and_redistribute()
        assert report["orphaned"] == 0 and report["starved"] == 0
        assert set(nodes) == set(world.G.nodes()), "a piece cut off was removed"
        assert nx.number_connected_components(world.G) == 3
        assert sum(world.tokens.values()) == before
        _books_add_up(world, "after the cleanup")

        # The world plays on in pieces: no phase crashes, no frame drops a piece,
        # and its statistics see every piece.
        for _ in range(4):
            for phase in (world.reproduction_phase, world.blotto_phase):
                frame = phase(record_decisions=True)
                assert frame["cleanup"]["orphaned"] == 0
                assert set(frame["ids"]) == set(world.G.nodes())
                row = gol_series.frame_stats(frame, heavy=True)
                assert row["nodes"] == world.G.number_of_nodes()
                assert row["components"] == nx.number_connected_components(world.G)
                assert row["tokens"] == world.cfg.total_tokens
                _books_add_up(world, "playing on in pieces")
            world.iteration += 1

        # The same cut under the cull removes the pieces.
        culled = new_world(small(mend_on_death=mended))
        _cut_off(culled, [alone])
        assert culled._cleanup_and_redistribute()["orphaned"] == 1 and alone not in culled.G


def test_the_source_feeds_its_node_at_the_start_of_every_phase_and_nowhere_else():
    cfg = small(source="node", tokens_created_per_phase=7, cull="off")
    world = new_world(cfg)
    assert world.source == min(world.G.nodes()) == 0, "the source starts on the first founder's node"
    looked = []
    plain_features = world._precompute_features

    def first_look():
        # The first thing every phase does after the source is fed: what the agents see.
        looked.append(dict(world.tokens))
        return plain_features()

    world._precompute_features = first_look
    for _ in range(6):
        for phase in (world.reproduction_phase, world.blotto_phase):
            held = dict(world.tokens)
            source = world.source
            came_in = world.tokens_in
            looked.clear()
            frame = phase(record_decisions=False)
            seen = looked[0]
            changed = {u: seen[u] - held.get(u, 0) for u in seen if seen[u] != held.get(u, 0)}
            # A source culled with a piece of the world, or with no neighbour to pass to, is lost.
            fed = 0 if source is None else 7
            assert changed == ({source: 7} if fed else {}), f"the tokens seen at the first look changed by {changed}"
            assert frame["cleanup"]["tokensIn"] == fed and world.tokens_in == came_in + fed
            assert frame["source"] == world.source
            assert "tokensOut" not in frame["cleanup"], "no sink, no payment"
            _books_add_up(world, f"phase {frame['phase']}")
        world.iteration += 1

    # Without a source the same tokens join the cleanup's pool instead, and the books count them too.
    pooled = new_world(small(tokens_created_per_phase=7))
    frame = pooled.reproduction_phase(record_decisions=False)
    assert "source" not in frame and "tokensIn" not in frame["cleanup"]
    assert frame["cleanup"]["redistributed"] >= 7 and pooled.tokens_in == 7
    _books_add_up(pooled, "tokens created into the pool")


def test_the_books_add_up_with_a_source_and_a_sink():
    for label, rules in {
        "a source and a sink": {},
        "mended, links holding tokens": dict(mend_on_death=True, birth_links=2, link_token=True),
        "no cull, a local estate": dict(cull="off", redistribution="local"),
    }.items():
        world = new_world(small(source="node", sink="agents", tokens_created_per_phase=30, seed=5, **rules))
        _books_add_up(world, f"{label}: at the start")
        came_in = paid_out = 0

        def check(world, frame):
            nonlocal came_in, paid_out
            came_in += frame["cleanup"]["tokensIn"]
            paid_out += frame["cleanup"].get("tokensOut", 0)
            assert ("tokensOut" in frame["cleanup"]) == (frame["phase"] == 2)
            assert min(frame["tokens"], default=1) >= 0
            _books_add_up(world, f"{label}: iteration {frame['iteration']}, phase {frame['phase']}")

        _one_phase_at_a_time(world, 50, check)
        assert paid_out > 0 and came_in > 0
        resurrections = world.tokens_in - came_in
        assert resurrections % world.cfg.total_tokens == 0, f"{label}: tokens came in from nowhere"


def test_the_source_passes_to_the_richest_neighbour_that_lives_on():
    for mended in (False, True):
        world = new_world(small(source="node", tokens_created_per_phase=5, max_age=50, mend_on_death=mended))
        source = world.source
        neighbours = sorted(world.G.neighbors(source))
        assert len(neighbours) >= 3, "the test needs a source node with three neighbours"
        world.iteration = 100
        for u in world.G.nodes():
            world.born_at[u] = 100
        rich, richer_but_dying = neighbours[1], neighbours[2]
        world.tokens[source] = 0                        # the source's node starves
        world.tokens[rich] = 900
        world.tokens[richer_but_dying] = 950
        world.born_at[richer_but_dying] = 0             # and this one dies of age in the same cleanup
        _rebook(world)
        report = world._cleanup_and_redistribute()
        assert source not in world.G and richer_but_dying not in world.G
        assert world.source == rich, f"mended={mended}: the source went to {world.source}, not {rich}"
        assert report["sourceMoved"] and not report["sourceLost"]
        frame = world.blotto_phase(record_decisions=False)
        assert frame["cleanup"]["tokensIn"] == 5
        _books_add_up(world, "after the source moved")

    # A tie is drawn among the tied, and only among them.
    seen = set()
    for seed in range(16):
        world = new_world(small(source="node", tokens_created_per_phase=5, seed=seed))
        source = world.source
        neighbours = sorted(world.G.neighbors(source))
        tied = neighbours[:2]
        world.tokens[source] = 0
        for v in neighbours:
            world.tokens[v] = 500 if v in tied else 1
        world._cleanup_and_redistribute()
        assert world.source in tied, f"the source went to {world.source}, not one of {tied}"
        seen.add(tied.index(world.source))
    assert seen == {0, 1}, "a tie should be drawn, not settled by the order of ids"


def test_a_source_with_no_neighbour_to_pass_to_is_lost_and_nothing_comes_in():
    world = new_world(small(source="node", tokens_created_per_phase=5))
    source = world.source
    _cut_off(world, [source])                           # alone, it is culled with every token it holds
    report = world._cleanup_and_redistribute()
    assert source not in world.G and report["orphaned"] == 1
    assert world.source is None and report["sourceLost"] and not report["sourceMoved"]
    came_in = world.tokens_in
    for _ in range(3):
        for frame in world.step(record_decisions=False):
            assert frame["source"] is None and frame["cleanup"]["tokensIn"] == 0
            assert not frame["cleanup"]["sourceLost"], "a source can be lost only once"
    assert world.tokens_in == came_in
    _books_add_up(world, "with the source lost")

    # An emptied world resurrected with one fresh agent has its source again, on that agent's node.
    for u in list(world.G.nodes()):
        world.tokens[u] = 0
    _rebook(world)
    report = world._cleanup_and_redistribute()
    assert report["resurrected"] and world.source == next(iter(world.G.nodes()))
    _books_add_up(world, "after a resurrection")


def test_the_sink_takes_one_token_from_every_agent_in_the_game_only():
    world = new_world(small(sink="agents", seed=9))
    calls = []
    plain_pay = world._pay_sink
    plain_cleanup = world._cleanup_and_redistribute

    def pay():
        held = dict(world.tokens)
        paid = plain_pay()
        calls.append((held, dict(world.tokens), paid))
        return paid

    def cleanup():
        # Nothing happens between the payment and the cleanup.
        if calls and calls[-1] is not None:
            assert dict(world.tokens) == calls[-1][1]
        return plain_cleanup()

    world._pay_sink, world._cleanup_and_redistribute = pay, cleanup
    for _ in range(8):
        calls.append(None)
        frame = world.reproduction_phase(record_decisions=False)
        assert calls[-1] is None and "tokensOut" not in frame["cleanup"], "reproduction has no payment"
        frame = world.blotto_phase(record_decisions=False)
        held, after, paid = calls[-1]
        for u in held:
            assert after[u] == held[u] - (1 if held[u] >= 1 else 0), f"agent {u} paid {held[u] - after[u]}"
        assert paid == sum(1 for u in held if held[u] >= 1) == frame["cleanup"]["tokensOut"]
        world.iteration += 1
        _books_add_up(world, "under the sink")

    # An agent the payment leaves with nothing starves in that cleanup.
    poor = sorted(world.G.nodes())[0]
    world.tokens[poor] = 1
    plain_pay()
    assert world.tokens[poor] == 0
    report = plain_cleanup()
    assert poor not in world.G and report["starved"] >= 1


def test_a_world_with_a_source_and_a_sink_resumes_to_the_same_run():
    import gol_run
    import gol_store

    cfg = small(source="node", sink="agents", tokens_created_per_phase=30, seed=62)
    world = new_world(small(source="node", sink="agents", tokens_created_per_phase=30, seed=62, cull="off"))
    _recorded(world, 5)
    blob = {k: v.copy() for k, v in world.to_checkpoint().items()}
    restored = GraphOfLife.from_checkpoint(blob, world.cfg)
    assert restored.source == world.source is not None
    assert ((restored.tokens_start, restored.tokens_in, restored.tokens_out)
            == (world.tokens_start, world.tokens_in, world.tokens_out))
    _books_add_up(restored, "restored")
    assert _recorded(restored, 5) == _recorded(world, 5)

    # A lost source stays lost.
    lost = new_world(cfg)
    _cut_off(lost, [lost.source])
    lost._cleanup_and_redistribute()
    assert lost.source is None and GraphOfLife.from_checkpoint(lost.to_checkpoint(), cfg).source is None

    # A checkpoint from before the books and the source loads as it did: its
    # books begin with what it holds, and the source starts on the lowest id.
    old = {k: v for k, v in blob.items() if k not in ("books", "source")}
    again = GraphOfLife.from_checkpoint(old, cfg)
    assert again.source == min(again.G.nodes())
    assert again.tokens_start == again.tokens_held() and again.tokens_in == again.tokens_out == 0
    plain = GraphOfLife.from_checkpoint(new_world(small()).to_checkpoint(), small())
    assert plain.source is None and "books" not in plain.to_checkpoint() and "source" not in plain.to_checkpoint()

    # Stopped at iteration 6 and taken up again from disk, it records what a run left alone records.
    cfg = small(source="node", sink="agents", tokens_created_per_phase=30, cull="off", seed=61, checkpoint_every=3)
    with scratch_runs():
        straight = gol_store.create_run("straight", cfg)["id"]
        assert gol_run.advance(straight, until=10) == "stopped"
        paused = gol_store.create_run("paused", cfg)["id"]
        gol_run.advance(paused, until=6)
        assert gol_store.load_meta(paused)["checkpoint_iteration"] == 6
        gol_run.advance(paused, until=10)
        assert _what_was_recorded(paused) == _what_was_recorded(straight)


# ---------------------------------------------------------------------------
# Agent islands
# ---------------------------------------------------------------------------

def _hand_world(graph, tokens, groups, **rules):
    """
    A world of islands drawn by hand: `graph` with ids 0, 1, 2 ..., what each
    node holds, and the groups of nodes that are its islands, each with one
    new brain. Returns the world and the islands' ids, in the order given.
    """
    settings = dict(islands=True, n_nodes=graph.number_of_nodes(), k_neighbors=2,
                    total_tokens=sum(tokens.values()), mutation_probability=0.0)
    settings.update(rules)
    world = GraphOfLife(graph, small(**settings))
    world.island_of.clear()
    names = []
    for group in groups:
        island, brain = world._new_island(), world._new_brain()
        names.append(island)
        for u in group:
            world.island_of[u] = island
            world.brains[u] = brain
    for u, held in tokens.items():
        world.tokens[u] = held
    _rebook(world)
    return world, names


def _stake_as(world, aims):
    """Make every node spread its tokens over the nodes `aims` names for it, in the proportions named."""
    heads = world.heads

    def observe(u, candidates, *features):
        Y = np.zeros((world.output_rows, len(candidates)))
        Y[heads["BLOTTO"], :] = [aims[u].get(v, 0) for v in candidates]
        Y[heads["BLOTTO_MODE"], :] = [[1.0], [0.0]]          # spread by score, not all on one
        return Y

    world._observe = observe


def _one_brain_an_island(world, where=""):
    """Every node is in an island, and the nodes of an island hold one brain between them."""
    assert set(world.island_of) == set(world.G.nodes()), f"{where}: the islands and the nodes differ"
    for island, nodes in world.islands().items():
        assert all(world.brains[u] is world.brains[nodes[0]] for u in nodes), (
            f"{where}: the nodes of island {island} hold different brains")


def _in_one_piece(world, nodes):
    return nx.is_connected(world.G.subgraph(nodes))


def test_islands_are_off_by_default_and_named_when_on():
    bare = SimConfig()
    assert bare.islands is False and bare.strain_id() == "gol-1"
    assert SimConfig(islands=True).strain_id() == "gol-1+islands"
    # A table names the switches that differ from what islands play unasked, and only those.
    table = SimConfig(islands={"stakes": "alone", "keeps": "tokens"})
    table.validate()
    assert table.strain_id() == "gol-1+islands+islands.keeps=tokens+islands.stakes=alone"
    assert (table.island("stakes"), table.island("births")) == ("alone", "joined")
    assert all(SimConfig(islands=True).island(name) == values[0] for name, values in ISLAND_SWITCHES.items())
    for wrong in ({}, {"stakes": "summed"}, {"stakes": "pooled"}, {"speed": "fast"}, "on", 1,
                  {"mutation": "births"}):               # with joined births that is mutation = split
        try:
            SimConfig(islands=wrong).validate()
        except ValueError as exc:
            assert "islands" in str(exc), str(exc)
        else:
            raise AssertionError(f"islands accepted as {wrong!r}")
    SimConfig(islands={"births": "mutant", "mutation": "births"}).validate()
    # A stored configuration from before the setting reads as the old rules.
    stored = small().to_dict()
    stored.pop("islands")
    assert SimConfig.from_dict(stored).islands is False
    # It needs the stakes placed all at once, no pools and no prototype.
    for rules in (dict(allocation="weakest_first"), dict(pool="genotype"), dict(proto={"came_from": True}),
                  dict(mutate_on_replication=True)):
        try:
            small(islands=True, **rules).validate()
        except ValueError as exc:
            assert "islands" in str(exc) or "proto" in str(exc), str(exc)
        else:
            raise AssertionError(f"islands accepted with {rules}")

    # A brain sees nine things more and decides nothing more.
    plain, seeing = small(), small(islands=True)
    assert seeing.n_inputs() == plain.n_inputs() + 9 and seeing.n_outputs() == plain.n_outputs()
    assert seeing.flag_inputs() == plain.flag_inputs() + 1
    lay = seeing.input_layout()
    assert lay["same_island"][2] == "flag"
    view = list(ISLAND_VIEW) + ["its_" + name for name in ISLAND_VIEW]
    assert [lay[name][2] for name in view] == ["magnitude"] * 8
    assert not set(lay) - set(plain.input_layout()) - {"same_island", *view}
    seeing.input_kinds()                                   # each kind is still one run of rows
    binary = small(islands=True, brain_kind="binary", hidden_layers=[24, 16])
    assert binary.binary_rows() == small(brain_kind="binary", hidden_layers=[24, 16]).binary_rows() + 1 + 8 * 16

    # Without islands a world has none: no island ids in its frames, a brain a node.
    world = new_world(plain)
    frames = world.step(record_decisions=True)
    assert not world.island_of and all("island_ids" not in f for f in frames)
    assert all("island" not in w for w in frames[1]["decisions"]["winners"])
    assert all(not {"islandSplits", "islandsBorn", "islandsLeft"} & set(f["cleanup"]) for f in frames)
    assert len({id(b) for b in world.brains.values()}) == world.G.number_of_nodes()
    assert "islands" not in world.to_checkpoint()


def test_a_world_of_islands_starts_as_nodes_with_what_is_left_of_their_neighbourhoods():
    world = new_world(small(islands=True))
    islands = world.islands()
    _one_brain_an_island(world, "at the start")
    assert sum(len(nodes) for nodes in islands.values()) == world.G.number_of_nodes() == 60
    assert sum(world.tokens.values()) == world.cfg.total_tokens
    assert max(len(nodes) for nodes in islands.values()) > 1, "every island started as one node"
    for island, nodes in islands.items():
        # A founder and neighbours of its own: one node is joined to all the others.
        assert any(all(world.G.has_edge(u, v) for v in nodes if v != u) for u in nodes), (
            f"island {island} did not start as a node and its neighbours: {nodes}")
        # No island larger than a node and all its neighbours can be.
        assert len(nodes) <= 1 + max(world.G.degree(u) for u in nodes)
    brains = {island: world.brains[nodes[0]] for island, nodes in islands.items()}
    assert len({b.brain_id for b in brains.values()}) == len(islands), "two islands started with one genotype"
    assert world.next_island_id == len(islands) and sorted(islands) == list(range(len(islands)))

    # The same seed groups the founders alike; another seed, otherwise.
    again = new_world(small(islands=True))
    assert again.island_of == world.island_of
    assert new_world(small(islands=True, seed=18)).island_of != world.island_of


def test_an_island_brain_sees_its_island_and_which_candidates_are_its_own():
    #   0 - 1 - 2 - 3 - 4 - 5, with 1 - 6:  the island {1, 2, 3} touches the islands {0}, {4, 5} and {6}.
    graph = nx.path_graph(6)
    graph.add_edge(1, 6)
    held = {0: 5, 1: 7, 2: 11, 3: 2, 4: 9, 5: 4, 6: 1}
    world, (left, mid, right, spur) = _hand_world(graph, held, [[0], [1, 2, 3], [4, 5], [6]])
    features = world._precompute_features()
    log_deg, neighs, q_tok, q_deg, log_tok, at_risk = features
    rows = {name: slice(a, b) for name, (a, b, _) in world.cfg.input_layout().items()}

    candidates = [1] + neighs[1]                                         # itself, then 0, 2 and 6
    assert candidates == [1, 0, 2, 6]
    X = world._inputs(1, candidates, log_deg, q_tok, q_deg, log_tok, at_risk)
    assert X.shape == (world.cfg.n_inputs(), 4)
    assert X[rows["self"]].tolist() == [[1, 0, 0, 0]]
    assert X[rows["same_island"]].tolist() == [[0, 0, 1, 0]], "only node 2 is another node of its island"
    for name, value in (("island_tokens", 7 + 11 + 2), ("island_nodes", 3),
                        ("island_foreign_islands", 3), ("island_foreign_nodes", 3)):
        assert np.allclose(X[rows[name]], np.log1p(value)), f"{name} is not log(1 + {value})"

    # Of each candidate's island it reads the same four: its own for itself and node 2, and the
    # islands of one node that hold 0 and 6, each touching one foreign island and one foreign node.
    for name, values in (("its_island_tokens", [20, 5, 20, 1]), ("its_island_nodes", [3, 1, 3, 1]),
                         ("its_island_foreign_islands", [3, 1, 3, 1]), ("its_island_foreign_nodes", [3, 1, 3, 1])):
        assert np.allclose(X[rows[name]], np.log1p(values)), f"{name} is not log(1 + {values})"

    # Every node of the island reads the same four numbers, wherever it is.
    far = world._inputs(3, [3] + neighs[3], log_deg, q_tok, q_deg, log_tok, at_risk)
    for name in ("island_tokens", "island_nodes", "island_foreign_islands", "island_foreign_nodes"):
        assert np.allclose(far[rows[name]], X[rows[name]][0, 0])
    assert far[rows["same_island"]].tolist() == [[0, 1, 0]]              # 3 looks at itself, 2 and 4

    # An island of one node, and one that touches two nodes of one island.
    alone = world._inputs(6, [6, 1], log_deg, q_tok, q_deg, log_tok, at_risk)
    assert np.allclose(alone[rows["island_nodes"]], np.log1p(1))
    assert np.allclose(alone[rows["island_foreign_islands"]], np.log1p(1))
    world._add_edge(6, 2)
    world._precompute_features()
    alone = world._inputs(6, [6, 1, 2], log_deg, q_tok, q_deg, log_tok, at_risk)
    assert np.allclose(alone[rows["island_foreign_islands"]], np.log1p(1))
    assert np.allclose(alone[rows["island_foreign_nodes"]], np.log1p(2))
    # A brain can be asked: the observation has the shape its first layer takes.
    assert world.brains[1].forward(X).shape == (world.cfg.n_outputs(), 4)


def test_the_stakes_of_an_island_count_as_one_offer_and_its_own_node_is_not_contested():
    #   0 - 1 - 2 - 3:  the island {0, 1} and the island {2, 3}; node 4 hangs on 1 and is alone.
    graph = nx.path_graph(4)
    graph.add_edge(1, 4)
    graph.add_edge(0, 4)
    world, (a, b, c) = _hand_world(graph, {u: 10 for u in range(5)}, [[0, 1], [2, 3], [4]],
                                   allow_revolutions=False)

    # Only its own island stakes on node 1: no contest, and no draw from the world's chance.
    before = world.rng.get_state()
    assert world._island_winner(1, {0: 9, 1: 2}, {}) == (1, 11, False, a)
    after = world.rng.get_state()
    assert (after[1] == before[1]).all() and after[2:] == before[2:], "a node no one contested drew on chance"

    # Two nodes of one island outweigh together what neither does alone, and the larger of the two is named.
    winner, most, by_revolt, island = world._island_winner(4, {4: 7, 0: 3, 1: 5}, {})
    assert (winner, most, by_revolt, island) == (1, 8, False, a)
    # One short, the owner keeps its node and is named itself.
    assert world._island_winner(4, {4: 9, 0: 3, 1: 5}, {})[::3] == (4, c)
    # A node its own island staked nothing on goes to whoever did.
    assert world._island_winner(2, {1: 1}, {})[::3] == (1, a)
    # Three islands on one node: the largest pooled offer.
    assert world._island_winner(1, {1: 4, 2: 5, 4: 3, 0: 2}, {})[3] == a       # 6 against 5 against 3

    # Under incumbency the offer of the node's own island counts that many times over.
    world.cfg.incumbency = 1.5
    assert world._island_winner(4, {4: 6, 0: 3, 1: 5}, {})[::3] == (4, c)       # 9 against 8
    assert world._island_winner(4, {4: 5, 0: 3, 1: 5}, {})[::3] == (1, a)       # 7.5 against 8
    world.cfg.incumbency = 1.0

    # The lottery draws among islands in proportion to their pooled offers.
    world.cfg.contest = "lottery"
    wins = Counter(world._island_winner(4, {4: 2, 0: 3, 1: 3}, {})[3] for _ in range(400))
    assert set(wins) == {a, c} and 250 < wins[a] < 350, wins
    world.cfg.contest = "largest"


def test_islands_form_coalitions_as_single_stakers_do():
    # Node 0 is its own island; 1, 2 and 3 stake on it, 2 and 3 of one island.
    graph = nx.complete_graph(4)
    world, (owner, big, pair) = _hand_world(graph, {u: 20 for u in range(4)}, [[0], [1], [2, 3]])
    # The pair's flagged tokens count together, 8, and with the owner's 3 they outweigh the largest
    # offer of 9. The node goes to the rung that tipped it, the pair, named by the lower of its two nodes.
    assert world._island_winner(0, {0: 3, 1: 9, 2: 4, 3: 4}, {0: 3, 2: 4, 3: 4}) == (2, 9, True, pair)
    # Without the owner's three the pair alone does not outweigh it.
    assert world._island_winner(0, {1: 9, 2: 4, 3: 4}, {2: 4, 3: 4}) == (1, 9, False, big)
    # Counted by heads, two islands that each flag a token take the node from any stake.
    world.cfg.wealth_guard = "heads"
    assert world._island_winner(0, {0: 1, 1: 15, 2: 1, 3: 1}, {0: 1, 2: 1, 3: 1}) == (2, 15, True, pair)
    # Two nodes of one island are one head, not two.
    assert world._island_winner(0, {1: 15, 2: 1, 3: 1}, {2: 1, 3: 1}) == (1, 15, False, big)


def test_a_node_that_is_won_joins_the_winners_island_and_tokens_inside_an_island_only_move():
    #   0 - 1 - 2 - 3 - 4:  the island {0, 1, 2} and the island {3, 4}.
    world, (left, right) = _hand_world(nx.path_graph(5), {0: 10, 1: 4, 2: 6, 3: 4, 4: 3},
                                       [[0, 1, 2], [3, 4]], allow_revolutions=False)
    brain_left, brain_right = world.brains[0], world.brains[4]
    _stake_as(world, {0: {0: 1, 1: 1},        # 5 stay, 5 move to its own island's node 1
                      1: {1: 1, 2: 1},        # 2 stay, 2 move on to node 2
                      2: {2: 1, 3: 2},        # 2 stay, 4 go on the foreign node 3
                      3: {3: 1, 4: 1},        # 2 defend, 2 move to its own island's node 4
                      4: {4: 1}})             # all 3 stay
    frame = world.blotto_phase(record_decisions=True)

    # Nothing died and nothing was shared out, so every node holds exactly what was staked on it.
    assert frame["ids"] == [0, 1, 2, 3, 4] and frame["cleanup"]["redistributed"] == 0
    assert frame["tokens"] == [5, 7, 4, 6, 5], frame["tokens"]
    assert sum(frame["tokens"]) == 27
    # Node 3 was staked on by both islands, 4 against 2: it joined the left island, with all 6 tokens.
    assert frame["island_ids"] == [left, left, left, left, right]
    assert world.brains[3] is brain_left and world.brains[4] is brain_right
    won = {w["node"]: w for w in frame["decisions"]["winners"]}
    assert (won[3]["winner"], won[3]["island"], won[3]["amount"]) == (2, left, 4)
    # Every other node was staked on by its own island alone: kept, whoever of the island staked most.
    for v, amount in ((0, 5), (1, 7), (2, 4), (4, 5)):
        assert (won[v]["winner"], won[v]["island"], won[v]["amount"]) == (v, world.island_of[v], amount), won[v]
    assert frame["cleanup"]["islandSplits"] == 0
    _one_brain_an_island(world, "after the game")
    _books_add_up(world, "after the game")
    # The statistics count a node its island kept as held, and the one that changed island as taken.
    row = gol_series.frame_stats(frame, heavy=False)
    assert row["heldHomeShare"] == 4 / 5 and row["islands"] == 2
    assert row["largestIslandShare"] == 4 / 5 and row["largestIslandTokenShare"] == 22 / 27


def test_a_node_is_contested_only_where_islands_meet():
    for label, rules in {"coalitions": {},
                         "largest stake, home advantage": dict(allow_revolutions=False, incumbency=1.5),
                         "lottery": dict(contest="lottery", allow_revolutions=False)}.items():
        world = new_world(small(islands=True, seed=9, **rules))
        moved = kept = 0
        for _ in range(10):
            world.reproduction_phase(record_decisions=False)
            before = dict(world.island_of)
            frame = world.blotto_phase(record_decisions=True)
            world.iteration += 1
            stakers = {}
            for a in frame["decisions"]["allocations"]:
                for v, amount in zip(a["targets"], a["alloc"]):
                    if amount > 0:
                        stakers.setdefault(v, set()).add(before[a["agent"]])
            assert frame["decisions"]["winners"], f"{label}: a game without a single node decided"
            for w in frame["decisions"]["winners"]:
                v, own = w["node"], before[w["node"]]
                assert w["island"] in stakers[v], f"{label}: node {v} went to an island that staked nothing on it"
                if stakers[v] == {own}:
                    assert w["island"] == own, f"{label}: node {v}, staked on by its own island alone, changed island"
                    kept += 1
                if w["island"] == own:
                    assert w["winner"] == v
                else:
                    assert before[w["winner"]] == w["island"] and w["winner"] != v
                    moved += 1
            assert sum(frame["tokens"]) == world.cfg.total_tokens
            _one_brain_an_island(world, label)
        assert moved and kept, f"{label}: {moved} nodes changed island and {kept} were not contested"


def test_an_island_that_falls_apart_splits_and_the_largest_part_keeps_the_brain():
    # One island on a path of five; the link 1 - 2 goes: {0, 1} and {2, 3, 4}.
    world, (whole,) = _hand_world(nx.path_graph(5), {u: 5 for u in range(5)}, [[0, 1, 2, 3, 4]],
                                  mutation_probability=1.0, cull="off")
    brain = world.brains[0]
    was = brain.brain_id
    world._drop_edges([(1, 2)])
    assert world._settle_islands() == 1
    assert [world.island_of[u] for u in (2, 3, 4)] == [whole] * 3, "the larger part lost its island"
    assert all(world.brains[u] is brain for u in (2, 3, 4)) and brain.brain_id == was, "the larger part's brain changed"
    fresh = world.island_of[0]
    assert fresh != whole and world.island_of[1] == fresh
    assert world.brains[0] is world.brains[1] and world.brains[0] is not brain
    assert world.brains[0].brain_id != was and world.brains[0].parent_brain_id == was, "the smaller part did not mutate"
    _one_brain_an_island(world, "after the split")

    # Nothing more to split: settling again changes nothing.
    assert world._settle_islands() == 0 and world.island_of[0] == fresh

    # Equal in nodes, the part that holds more tokens keeps the brain.
    # The part that leaves takes a copy that is changed for certain, whatever the chance of mutation;
    # under split = chance it is changed as a child's is, and where nothing mutates it is the same genotype.
    for split, changed in (("changed", True), ("chance", False)):
        world, (whole,) = _hand_world(nx.path_graph(4), {0: 3, 1: 3, 2: 4, 3: 3}, [[0, 1, 2, 3]], cull="off",
                                      islands=True if split == "changed" else {"split": split})
        brain = world.brains[0]
        world._drop_edges([(1, 2)])
        assert world._settle_islands() == 1
        assert world.island_of[2] == world.island_of[3] == whole and world.brains[3] is brain
        assert world.island_of[0] == world.island_of[1] != whole
        assert world.brains[0] is not brain, "the part that left holds the island's own brain"
        assert (world.brains[0].brain_id != brain.brain_id) == changed, f"split = {split}"

    # keeps = tokens: the part that holds most keeps the brain, however few its nodes.
    for keeps, stays in (("nodes", 3), ("tokens", 0)):
        world, (whole,) = _hand_world(nx.path_graph(4), {0: 9, 1: 2, 2: 2, 3: 2}, [[0, 1, 2, 3]], cull="off",
                                      islands=True if keeps == "nodes" else {"keeps": keeps})
        brain = world.brains[0]
        world._drop_edges([(0, 1)])
        assert world._settle_islands() == 1
        assert world.island_of[stays] == whole and world.brains[stays] is brain, f"keeps = {keeps}"
        assert world.island_of[3 - stays] != whole and world.brains[3 - stays] is not brain
    # Equal in tokens under keeps = tokens, the part with more nodes keeps it.
    world, (whole,) = _hand_world(nx.path_graph(3), {0: 4, 1: 2, 2: 2}, [[0, 1, 2]], cull="off",
                                  islands={"keeps": "tokens"})
    world._drop_edges([(0, 1)])
    world._settle_islands()
    assert world.island_of[1] == world.island_of[2] == whole != world.island_of[0]

    # More than two parts: only the largest keeps the brain, and each other part is an island of its own.
    star = nx.Graph([(0, 1), (0, 2), (0, 3), (3, 4), (2, 5), (5, 6), (6, 7)])
    world, (whole,) = _hand_world(star, {u: 2 for u in range(8)}, [list(range(8))],
                                  mutation_probability=1.0, cull="off")
    brain = world.brains[0]
    world._drop_edges([(0, 2), (0, 3)])                      # {0, 1}, {3, 4} and {2, 5, 6, 7}
    assert world._settle_islands() == 2
    assert {world.island_of[u] for u in (2, 5, 6, 7)} == {whole} and world.brains[7] is brain
    assert world.island_of[0] == world.island_of[1] and world.island_of[3] == world.island_of[4]
    assert len({whole, world.island_of[0], world.island_of[3]}) == 3
    assert world.brains[0] is not world.brains[3] and world.brains[0].brain_id != world.brains[3].brain_id
    _one_brain_an_island(world, "after a split in three")

    # Equal in nodes and in tokens, the part that keeps the brain is drawn: one of them, never both or neither.
    kept = set()
    for seed in range(12):
        world, (whole,) = _hand_world(nx.path_graph(4), {u: 3 for u in range(4)}, [[0, 1, 2, 3]],
                                      cull="off", seed=seed)
        world._drop_edges([(1, 2)])
        world._settle_islands()
        halves = (world.island_of[0], world.island_of[3])
        assert world.island_of[1] == halves[0] and world.island_of[2] == halves[1]
        assert sorted(h == whole for h in halves) == [False, True]
        kept.add(halves.index(whole))
    assert kept == {0, 1}, "a draw between equal parts always fell the same way"


def test_an_island_splits_when_a_foreign_node_is_all_that_joins_its_parts():
    #   0 - 1 - 2 - 3 - 4, all one island but node 2, which another island holds.
    world, (outer, inner) = _hand_world(nx.path_graph(5), {0: 4, 1: 4, 2: 4, 3: 4, 4: 5},
                                        [[0, 1, 3, 4], [2]], cull="off")
    assert world._settle_islands() == 1 and nx.is_connected(world.G)
    assert world.island_of[3] == world.island_of[4] == outer, "the part with more tokens lost the island"
    assert world.island_of[0] == world.island_of[1] not in (outer, inner)
    assert world.island_of[2] == inner

    # In play: an island that takes the middle node of another cuts it in two.
    world, (long, short) = _hand_world(nx.path_graph(6), {0: 4, 1: 3, 2: 2, 3: 3, 4: 4, 5: 9},
                                       [[0, 1, 2, 3, 4], [5]], allow_revolutions=False, cull="off")
    world._add_edge(5, 2)                                    # node 5 touches the middle of the long island
    world._add_edge(5, 4)
    _stake_as(world, {0: {0: 1, 1: 1}, 1: {1: 1, 0: 1, 2: 1}, 2: {2: 1, 3: 1}, 3: {3: 1, 2: 1, 4: 1},
                      4: {4: 1, 3: 1}, 5: {5: 1, 2: 7, 4: 1}})
    frame = world.blotto_phase(record_decisions=True)
    # On node 2: its own 1, 1 from node 1 and 1 from node 3 (the long island: 3) against 7 from node 5.
    assert frame["ids"] == list(range(6)) and frame["tokens"] == [3, 3, 10, 4, 4, 1], frame["tokens"]
    assert world.island_of[2] == short and world.brains[2] is world.brains[5]
    assert frame["cleanup"]["islandSplits"] == 1
    assert world.island_of[3] == world.island_of[4] == long, "the part with more tokens lost the island"
    assert world.island_of[0] == world.island_of[1] not in (long, short)
    _one_brain_an_island(world, "after a node was taken from the middle")


def test_a_part_of_the_last_island_that_is_cut_off_dies_with_the_cull_and_lives_as_an_island_without_it():
    # The known limit of the split rule: once one island holds the world, a part
    # cut off from it is cut off from the world, and the cull removes it.
    for cull, islands_after, nodes_after in (("largest", 1, 3), ("off", 2, 5)):
        world, (whole,) = _hand_world(nx.path_graph(5), {u: 5 for u in range(5)}, [[0, 1, 2, 3, 4]], cull=cull)
        world._drop_edges([(1, 2)])
        world._cleanup_and_redistribute()
        made = world._settle_islands()
        assert world.G.number_of_nodes() == nodes_after and len(world.islands()) == islands_after, (
            f"cull = {cull}: {world.G.number_of_nodes()} nodes in {len(world.islands())} islands")
        assert made == islands_after - 1
        assert sum(world.tokens.values()) == 25
        _one_brain_an_island(world, f"cull = {cull}")


def test_what_a_child_of_an_island_is_follows_the_births_the_run_names():
    def birth(chance, **switches):
        world = new_world(small(islands=switches or True, mutation_probability=chance, seed=6))
        parent = sorted(world.G.nodes())[0]
        candidates = [parent] + sorted(world.G.neighbors(parent))
        Y = world.rng.standard_normal((world.output_rows, len(candidates)))
        before = (world.island_of[parent], world.brains[parent], world.next_island_id, world.next_brain_id)
        child, links = world._spawn_child(parent, world.tokens[parent], 7, candidates, Y)
        assert world.tokens[child] == 7 and world.parent_of[child] == parent
        _one_brain_an_island(world, f"a birth at mutation chance {chance} under {switches}")
        return (world, child) + before

    # joined, which islands play unasked: a node of its parent's island with the island's brain,
    # whatever the chance of mutation, and no genotype is made. (A child that no link joins to the
    # island is split off at the cleanup, like any part of an island that is cut off.)
    for chance in (0.0, 1.0):
        world, child, home, brain, islands_before, brains_before = birth(chance)
        assert world.island_of[child] == home and world.brains[child] is brain
        assert (world._islands_born, world.next_island_id, world.next_brain_id) == (0, islands_before, brains_before)

    # mutant: unchanged it is a node of the island, changed it is a new island of one node.
    for chance, joins in ((0.0, True), (1.0, False)):
        world, child, home, brain, islands_before, _ = birth(chance, births="mutant")
        if joins:
            assert world.island_of[child] == home and world.brains[child] is brain
            assert world._islands_born == 0 and world.next_island_id == islands_before
        else:
            assert world.island_of[child] == islands_before != home, "a changed child did not found an island"
            assert world.brains[child] is not brain and world.brains[child].parent_brain_id == brain.brain_id
            assert world._islands_born == 1
    # ... and under mutation = split no copy changes at a birth, so every child joins.
    world, child, home, brain, _, brains_before = birth(1.0, births="mutant", mutation="split")
    assert world.island_of[child] == home and world.brains[child] is brain and world.next_brain_id == brains_before

    # always: a new island of one node, with a brain of its own even where it is the same genotype.
    for chance in (0.0, 1.0):
        world, child, home, brain, islands_before, _ = birth(chance, births="always")
        assert world.island_of[child] == islands_before != home and world._islands_born == 1
        assert world.brains[child] is not brain
        assert (world.brains[child].brain_id == brain.brain_id) == (chance == 0.0)

    # A whole reproduction phase says how many children became islands, and a game does not.
    world = new_world(small(islands={"births": "mutant"}, mutation_probability=1.0, seed=6))
    first, second = world.step(record_decisions=True)
    assert first["cleanup"]["islandsBorn"] == len(first["decisions"]["births"]) > 0
    assert "islandsBorn" not in second["cleanup"] and "islandSplits" in second["cleanup"]
    quiet = new_world(small(islands=True, mutation_probability=1.0, seed=6))
    first = quiet.step(record_decisions=True)[0]
    assert first["cleanup"]["islandsBorn"] == 0 and len(first["decisions"]["births"]) > 0


def test_after_a_game_every_island_mutates_once_and_its_nodes_still_share_one_brain():
    world = new_world(small(islands=True, mutation_probability=1.0, seed=12))
    for _ in range(6):
        world.reproduction_phase(record_decisions=False)
        made = world.next_brain_id
        frame = world.blotto_phase(record_decisions=False)
        world.iteration += 1
        _one_brain_an_island(world, "after a game")
        islands = world.islands()
        # One new genotype for every island that stands, and one more for each part that split off:
        # that part's copy changed when it left, and again with every brain after the game.
        assert world.next_brain_id - made == len(islands) + frame["cleanup"]["islandSplits"]
        ids = [world.brains[nodes[0]].brain_id for nodes in islands.values()]
        assert len(set(ids)) == len(ids), "two islands hold one genotype after every brain changed"
        assert len(set(frame["brain_ids"])) == len(set(frame["island_ids"]))

    # Under mutation = births or split no brain changes after a game, and a won node is no copy:
    # with no part splitting off, a game makes no genotype at all.
    for switches in ({"mutation": "split"}, {"mutation": "births", "births": "mutant"}):
        world, _ = _hand_world(nx.path_graph(5), {0: 10, 1: 4, 2: 6, 3: 4, 4: 3}, [[0, 1, 2], [3, 4]],
                               allow_revolutions=False, mutation_probability=1.0, islands=switches)
        _stake_as(world, {0: {0: 1, 1: 1}, 1: {1: 1, 2: 1}, 2: {2: 1, 3: 2}, 3: {3: 1, 4: 1}, 4: {4: 1}})
        made = world.next_brain_id
        frame = world.blotto_phase(record_decisions=False)
        assert frame["island_ids"][3] == frame["island_ids"][0] and world.next_brain_id == made, switches
        assert "islandsLeft" not in frame["cleanup"]

    # Under mutation = split a whole iteration makes a genotype for every part that split off, and no other.
    world = new_world(small(islands={"mutation": "split"}, mutation_probability=1.0, seed=12))
    for _ in range(6):
        made = world.next_brain_id
        frames = world.step(record_decisions=False)
        assert world.next_brain_id - made == sum(f["cleanup"]["islandSplits"] for f in frames)


def test_under_mutation_by_node_a_node_whose_copy_changed_leaves_its_island():
    # Every copy changes: every node of an island of five leaves, each with a genotype of its own.
    world, (whole,) = _hand_world(nx.path_graph(5), {u: 3 for u in range(5)}, [[0, 1, 2, 3, 4]],
                                  mutation_probability=1.0, islands={"mutation": "node"})
    was = world.brains[0].brain_id
    assert world._secede() == 5
    assert len(set(world.island_of.values())) == 5 and whole not in world.island_of.values()
    assert len({world.brains[u].brain_id for u in range(5)}) == 5
    assert all(world.brains[u].parent_brain_id == was for u in range(5))
    # An island of one node changes where it is; and where nothing mutates nobody leaves.
    islands = dict(world.island_of)
    assert world._secede() == 0 and world.island_of == islands
    assert all(world.brains[u].brain_id != was and world.brains[u].parent_brain_id != was for u in range(5))
    world, _ = _hand_world(nx.path_graph(5), {u: 3 for u in range(5)}, [[0, 1, 2, 3, 4]],
                           islands={"mutation": "node"})
    brain = world.brains[0]
    assert world._secede() == 0 and all(world.brains[u] is brain for u in range(5))

    # In play a game says how many left, and what a leaver cut in two is split as after the cleanup.
    world = new_world(small(islands={"mutation": "node"}, mutation_probability=0.3, seed=12))
    left = 0
    for _ in range(6):
        world.reproduction_phase(record_decisions=False)
        frame = world.blotto_phase(record_decisions=False)
        world.iteration += 1
        left += frame["cleanup"]["islandsLeft"]
        _one_brain_an_island(world, "after nodes left")
        assert all(_in_one_piece(world, nodes) for nodes in world.islands().values())
        assert gol_series.frame_stats(frame, heavy=False)["islandsLeft"] == frame["cleanup"]["islandsLeft"]
    assert left > 0, "six games at a chance of 0.3 and no node left its island"
    assert sum(world.tokens.values()) == world.cfg.total_tokens


def test_stakes_alone_decide_a_node_between_nodes_and_summed_between_islands():
    #   0 - 1, and both joined to 2: the island {0, 1} stakes 4 and 4 on node 2, which stakes 5 on itself.
    for stakes, taker in (("summed", "theirs"), ("alone", "its own")):
        world, (pair, single) = _hand_world(nx.complete_graph(3), {0: 5, 1: 5, 2: 5}, [[0, 1], [2]],
                                            allow_revolutions=False,
                                            islands=True if stakes == "summed" else {"stakes": stakes})
        _stake_as(world, {0: {0: 1, 2: 4}, 1: {1: 1, 2: 4}, 2: {2: 1}})
        frame = world.blotto_phase(record_decisions=True)
        assert frame["tokens"] == [1, 1, 13]
        won = {w["node"]: w for w in frame["decisions"]["winners"]}[2]
        if stakes == "summed":
            assert world.island_of[2] == pair and world.brains[2] is world.brains[0], "8 together did not beat 5"
            assert won["island"] == pair and won["amount"] == 8
        else:
            assert world.island_of[2] == single and world.brains[2] is not world.brains[0], "4 alone beat 5"
            assert won["island"] == single and won["winner"] == 2 and won["amount"] == 5
        _one_brain_an_island(world, f"stakes = {stakes}: node 2 is {taker}")

    # Alone, a node that another node of its own island outbids stays where it is: nothing was contested.
    world, (pair, single) = _hand_world(nx.complete_graph(3), {0: 9, 1: 2, 2: 5}, [[0, 1], [2]],
                                        allow_revolutions=False, islands={"stakes": "alone"})
    _stake_as(world, {0: {0: 1, 1: 8}, 1: {1: 1}, 2: {2: 4, 1: 1}})
    frame = world.blotto_phase(record_decisions=True)
    assert world.island_of[1] == pair and frame["tokens"] == [1, 11, 4]
    assert {w["node"]: w["winner"] for w in frame["decisions"]["winners"]}[1] == 1


def test_an_island_that_stakes_its_tokens_as_one_pile_moves_them_anywhere_it_reaches():
    #   0 - 1 - 2: the island {0, 1} holds 9 and 1, and only its poor node 1 touches node 2, which holds 5.
    aims = {0: {0: 1}, 1: {1: 1, 2: 8}, 2: {2: 1}}
    world, (pair, single) = _hand_world(nx.path_graph(3), {0: 9, 1: 1, 2: 5}, [[0, 1], [2]],
                                        allow_revolutions=False, cull="off")
    _stake_as(world, aims)
    frame = world.blotto_phase(record_decisions=True)
    assert world.island_of[2] == single, "a node staked more than it held"

    world, (pair, single) = _hand_world(nx.path_graph(3), {0: 9, 1: 1, 2: 5}, [[0, 1], [2]],
                                        allow_revolutions=False, islands={"tokens": "island"})
    _stake_as(world, aims)
    frame = world.blotto_phase(record_decisions=True)
    # The pile of 10 is shared by the scores of both nodes: 1 on node 0, 1 on node 1, 8 on node 2.
    placed = {a["agent"]: a for a in frame["decisions"]["allocations"]}
    assert placed[1]["tokens"] == 1 and placed[1]["alloc"] == [1, 0, 8] and placed[0]["alloc"] == [1, 0]
    assert frame["tokens"] == [1, 1, 13] and world.island_of[2] == pair
    assert sum(frame["tokens"]) == 15
    _one_brain_an_island(world, "after the pile was staked")

    # The sharing itself: a node's share is its scores above nothing among every node's; one that
    # goes all-in puts its share on its best choice; and with no score above nothing all is even.
    shares = _apportion_as_one([(np.array([1.0, 3.0]), True, 4), (np.array([2.0, -1.0, 2.0]), False, 6)])
    assert [share.tolist() for share in shares] == [[1, 4], [5, 0, 0]]
    shares = _apportion_as_one([(np.zeros(2), True, 3), (np.array([-1.0]), False, 1)])
    assert sum(int(share.sum()) for share in shares) == 4 and min(int(x) for share in shares for x in share) >= 1

    # In play a world of such islands keeps its tokens.
    world = new_world(small(islands={"tokens": "island"}, seed=9))
    for _ in range(8):
        world.step(record_decisions=False)
        assert sum(world.tokens.values()) == world.cfg.total_tokens
        _one_brain_an_island(world, "piles in play")


def test_a_world_of_islands_conserves_its_tokens_and_keeps_one_brain_an_island():
    for label, rules in {
        "islands": {},
        "replication only, mended, links holding tokens": dict(mutate_on_replication=True, mend_on_death=True,
                                                               birth_links=2, link_token=True),
        "a limit on a stake, home kept, gifts": dict(wealth_guard="limit", keep_home=0.2, allow_gifting=True),
        "no cull, a source and a sink": dict(cull="off", source="node", sink="agents", tokens_created_per_phase=30),
        "brains mixed at birth, strangers": dict(mix_at_birth=True, link_search="reach", hidden_layers=[16]),
        "binary brains, old age": dict(brain_kind="binary", hidden_layers=[24, 16], mutation_sparsity=0.02, max_age=6),
    }.items():
        cfg = small(islands=True, seed=23, **rules)
        world = new_world(cfg)
        closed = cfg.source == "off" and cfg.sink == "off"

        def check(world, frame):
            where = f"{label}: iteration {frame['iteration']}, phase {frame['phase']}"
            total = frame["summary"]["tokens"] + (frame["summary"]["edges"] if cfg.link_token else 0)
            assert total == cfg.total_tokens or not closed, f"{where}: {total} tokens"
            assert min(frame["tokens"], default=1) >= 0, f"{where}: a node in debt"
            _books_add_up(world, where)
            _one_brain_an_island(world, where)
            assert frame["island_ids"] == [world.island_of[u] for u in frame["ids"]]
            # After every phase each island is in one piece.
            for island, nodes in world.islands().items():
                assert _in_one_piece(world, nodes), f"{where}: island {island} is in several parts"
            assert max(world.island_of.values()) < world.next_island_id

        _one_phase_at_a_time(world, 12, check)


def test_a_world_of_islands_is_the_same_world_for_the_same_seed_and_from_a_checkpoint():
    def recorded(world, iterations):
        return [json.dumps(frame, sort_keys=True)
                for _ in range(iterations) for frame in world.step(record_decisions=True)]

    cfg = small(islands=True, seed=41)
    first, second = new_world(cfg), new_world(cfg)
    told = recorded(first, 8)
    assert told == recorded(second, 8), "two worlds of islands with one seed came apart"
    assert told != recorded(new_world(small(islands=True, seed=42)), 8)

    # A checkpoint keeps the islands, and the nodes of one hold one brain again when it is read.
    blob = {k: v.copy() for k, v in first.to_checkpoint().items()}
    assert blob["islands"].tolist() == [first.island_of[u] for u in sorted(first.G.nodes())]
    assert int(blob["next_island"][0]) == first.next_island_id
    restored = GraphOfLife.from_checkpoint(blob, cfg)
    assert restored.island_of == first.island_of and restored.next_island_id == first.next_island_id
    _one_brain_an_island(restored, "restored")
    assert len({id(b) for b in restored.brains.values()}) == len(restored.islands())
    assert recorded(restored, 6) == recorded(first, 6), "the resumed world of islands diverged"


def test_the_statistics_of_a_world_of_islands_count_its_islands():
    world = new_world(small(islands={"births": "mutant"}, seed=4))
    seen = Counter()

    def check(world, frame):
        row = gol_series.frame_stats(frame, heavy=False)
        sizes = Counter(frame["island_ids"])
        assert row["islands"] == len(sizes) == len(world.islands())
        assert row["largestIslandShare"] == max(sizes.values()) / len(frame["ids"])
        largest = [i for i, n in sizes.items() if n == max(sizes.values())]
        held = [sum(t for t, i in zip(frame["tokens"], frame["island_ids"]) if i == island) for island in largest]
        assert row["largestIslandTokenShare"] == max(held) / sum(frame["tokens"])
        assert row["islandSplits"] == frame["cleanup"]["islandSplits"]
        assert row["islandsBorn"] == frame["cleanup"].get("islandsBorn")
        assert (row["islandsBorn"] is None) == (frame["phase"] == 2) and row["islandsLeft"] is None
        seen["splits"] += row["islandSplits"]
        seen["born"] += row["islandsBorn"] or 0

    _one_phase_at_a_time(world, 5, check)
    assert seen["splits"] and seen["born"], f"five iterations without a split or a child island: {dict(seen)}"
    # A world whose agents are single nodes leaves all six empty.
    plain = new_world(small(seed=4))
    for frame in plain.step(record_decisions=True):
        row = gol_series.frame_stats(frame, heavy=False)
        assert [row[key] for key in ("islands", "largestIslandShare", "largestIslandTokenShare",
                                     "islandSplits", "islandsBorn", "islandsLeft")] == [None] * 6


def test_what_deals_a_brain_to_every_node_refuses_a_world_of_islands():
    """A contest and an assay deal brains node by node: refused where an island's nodes share one."""
    import gol_tournament

    cfg = small(islands=True)
    world = new_world(cfg)
    state = world.to_checkpoint()
    for name, play in (("a contest", lambda: gol_tournament.contest(cfg.to_dict(), state, state, state, 2, 1)),
                       ("an assay", lambda: gol_tournament.assay(cfg.to_dict(), state, 2, 1, "engine", 1, 1))):
        try:
            play()
        except ValueError as exc:
            assert "islands" in str(exc), f"{name}: {exc}"
        else:
            raise AssertionError(f"{name} was played in a world of islands")


def test_a_strategy_is_given_a_whole_island_at_a_time():
    """Under agent islands a patch grows to the islands it touches, and each island holds one copy."""
    import gol_strategies

    world = new_world(small(islands=True))
    turtle = gol_strategies.STRATEGY_IDS["turtle"]
    patch = gol_strategies.plant(world, "turtle", 0.1, 0)
    members = world.islands()
    touched = sorted({world.island_of[u] for u in patch})
    assert sorted(patch) == sorted(u for i in touched for u in members[i])
    for i in touched:
        assert len({id(world.brains[u]) for u in members[i]}) == 1
        assert world.brains[members[i][0]].brain_id == turtle
    world.step(record_decisions=False)
    gol_strategies.fill(world, "turtle")
    for i, nodes in world.islands().items():
        assert len({id(world.brains[u]) for u in nodes}) == 1 and world.brains[nodes[0]].brain_id == turtle


def test_a_rule_answers_every_decision_mixes_and_is_kept():
    """
    In a world with every optional head and messages too short for the
    signature, a rule leaves nothing to a coin: it gives nothing, hands no link
    over, searches for nobody, cuts nothing and pays to keep every link. A
    resident whose mate is a rule has its own brain for a child, and a world
    carrying a rule is checkpointed and rebuilt with the rule in place.
    """
    import numpy as np
    import gol_strategies
    from GraphOfLife import build_heads

    cfg = small(allow_handover=True, allow_gifting=True, link_search="jump", link_upkeep="paid_only",
                link_cut="either", allow_revolutions=True, mix_at_birth=True, seed=5)
    assert cfg.message_amount < gol_strategies.SIGN
    world = new_world(cfg)
    turtle = gol_strategies.STRATEGY_IDS["turtle"]
    resident = next(iter(world.brains.values()))
    rule = gol_strategies.brain_for(cfg, "turtle")
    assert resident.mixed_with(rule, world.rng).same_weights(resident)
    assert rule.mixed_with(resident, world.rng).brain_id == turtle

    Y = rule.forward(np.random.RandomState(3).normal(size=(cfg.n_inputs(), 4)))
    h = build_heads(cfg)
    for head in ("GIFT_FRACTION", "GIFT", "SEEK", "ACCEPT", "CUT", "HANDOVER"):
        assert (Y[h[head].start] < Y[h[head].start + 1]).all(), f"{head} is not a plain no"
    assert (Y[h["UPKEEP"].start] > Y[h["UPKEEP"].start + 1]).all()
    for mode in ("LINK_MODE", "GIFT_MODE", "HANDOVER_MODE"):
        assert (Y[h[mode].start] < Y[h[mode].start + 1]).all(), f"{mode} would draw"

    gol_strategies.plant(world, "turtle", 0.5, 0)
    for _ in range(3):
        rules = {u for u, b in world.brains.items() if b.brain_id == turtle}
        for frame in world.step(record_decisions=True):
            d = frame["decisions"]
            if frame["phase"] != 1:
                continue
            assert not [g for g in d["gifts"] if g[0] in rules]
            assert not [c for c in d["cut"] if c[0] in rules and c[1] in rules]   # a link, in id order
            assert not [q for q in d["proposals"] if q[0] in rules]
            assert not [b for b in d["births"] if b["agent"] in rules and b["handed_over"]]
    assert any(b.brain_id == turtle for b in world.brains.values())

    kept = GraphOfLife.from_checkpoint(world.to_checkpoint(), cfg)
    assert {u: b.brain_id for u, b in kept.brains.items()} == {u: b.brain_id for u, b in world.brains.items()}
    X = np.random.RandomState(4).normal(size=(cfg.n_inputs(), 3))
    for u, b in kept.brains.items():
        if b.brain_id == turtle:
            assert isinstance(b, gol_strategies.StrategyBrain)
            assert np.array_equal(b.forward(X), world.brains[u].forward(X))
    kept.step(record_decisions=False)


def test_the_grammar_of_rules_does_what_its_parts_say():
    """
    One look, an agent of 10 tokens among strangers of 3, 20, 6 and 9: each
    part of a grammar rule answers as its name says, thresholds read from the
    neighbours. Then a world whose agents are dealt all hundred rules plays,
    keeps its tokens and is kept and rebuilt.
    """
    import numpy as np
    import gol_strategies as S
    from GraphOfLife import build_heads

    cfg = small(allow_gifting=True, link_cut="either", allow_revolutions=True, message_amount=5, seed=9)
    lay, h = cfg.input_layout(), build_heads(cfg)
    X = np.zeros((cfg.n_inputs(), 5))
    X[lay["self"][0], 0] = 1
    X[lay["own_tokens"][0], :] = np.log1p(10)
    X[lay["its_tokens"][0], :] = np.log1p([10, 3, 20, 6, 9])

    def answer(**parts):
        choice = {"breed": "never", "links": "parent", "stake": "home", "gift": "none", "cut": "none",
                  "revolt": "never", **parts}
        return S.grammar_rule(choice)(cfg, X)

    def yes(Y, head):
        return list(np.flatnonzero(Y[h[head].start] > Y[h[head].start + 1]))

    def share(Y, head):
        return float(Y[h[head].start, 0])

    stakes = lambda **p: list(answer(**p)[h["BLOTTO"], :])          # noqa: E731
    assert stakes(stake="home") == [1, 0, 0, 0, 0]
    assert stakes(stake="weakest") == [0, 1, 0, 0, 0]
    assert stakes(stake="richest-takeable") == [0, 0, 0, 0, 1]
    assert stakes(stake="cautious") == [1, 0, 0, 0, 0]              # 20 is richer: it stays home
    assert np.allclose(stakes(stake="spread"), [10, 3, 20, 6, 9])
    assert share(answer(breed="half-above-median"), "REPRO_FRACTION") == 0.5     # 10 is above 7.5
    assert share(answer(breed="third-above-all"), "REPRO_FRACTION") == 0.0       # 20 is above 10
    assert yes(answer(links="poorer"), "LINK") == [1, 3, 4] and yes(answer(links="richer"), "LINK") == [2]
    assert yes(answer(links="kin"), "LINK") == []                   # no neighbour signs as a teammate
    Y = answer(gift="poorer", cut="richer", revolt="always")
    assert share(Y, "GIFT_FRACTION") == 0.5 and yes(Y, "GIFT") == [1, 3, 4]
    assert yes(Y, "CUT") == [2] and share(Y, "REV_FRACTION") == 1.0
    assert yes(answer(cut="strangers"), "CUT") == [1, 2, 3, 4]

    assert len(S.GRAMMAR) == S.GRAMMAR_SIZE and set(S.GRAMMAR) <= set(S.STRATEGY_IDS)
    for part, choices in S.PARTS.items():
        counts = [sum(c[part] == x for c in S.grammar_choices()) for x in choices]
        assert max(counts) - min(counts) <= 1, f"{part} is not used evenly"

    world = new_world(cfg)
    names = list(S.GRAMMAR)
    for k, u in enumerate(sorted(world.brains)):
        world.brains[u] = S.brain_for(cfg, names[k % len(names)])
    for _ in range(3):
        world.step(record_decisions=False)
        assert sum(world.tokens.values()) == cfg.total_tokens
    kept = GraphOfLife.from_checkpoint(world.to_checkpoint(), cfg)
    assert {u: b.brain_id for u, b in kept.brains.items()} == {u: b.brain_id for u, b in world.brains.items()}
    kept.step(record_decisions=False)


def test_the_rules_that_remember_stake_as_their_names_say():
    """
    One look, an agent of 10 tokens among strangers of 3, 20, 6 and 9, after
    a game in which the one of 20 staked 8 on its node and took it, the one of
    6 staked 2 and did not, and it kept 4 at home and staked 3 on the one of 3,
    holding 12 before. Each way of staking that remembers answers as its name
    says; none is dealt where the world does not remember; and a world of the
    hundred plays and is kept.
    """
    import numpy as np
    import gol_strategies as S
    from GraphOfLife import build_heads

    cfg = small(sense_last_game=True, seed=9)
    lay, h = cfg.input_layout(), build_heads(cfg)
    X = np.zeros((cfg.n_inputs(), 5))
    X[lay["self"][0], 0] = 1
    X[lay["own_tokens"][0], :] = np.log1p(10)
    X[lay["its_tokens"][0], :] = np.log1p([10, 3, 20, 6, 9])
    X[lay["its_stake_on_me"][0], :] = np.log1p([4, 0, 8, 2, 0])
    X[lay["my_stake_on_it"][0], :] = np.log1p([4, 3, 0, 0, 0])
    X[lay["it_took_me"][0], 2] = 1
    X[lay["own_tokens_before"][0], :] = np.log1p(12)

    def stakes(stake, x=X):
        choice = {"breed": "never", "links": "parent", "stake": stake, "gift": "none", "cut": "none",
                  "revolt": "never"}
        return list(S.grammar_rule(choice)(cfg, x)[h["BLOTTO"], :])

    assert np.allclose(stakes("echo"), [10, 0, 8, 2, 0])
    assert stakes("grudge") == [0, 0, 1, 0, 0]
    assert np.allclose(stakes("forgive"), [10, 0, 8, 0, 0])
    assert stakes("bully") == [0, 1, 0, 0, 0]                      # the one of 3 staked nothing on it
    assert stakes("stay-or-shift") == [0, 1, 0, 0, 0]              # fell from 12, kept 4 of 7 home: raids
    raided = X.copy()
    raided[lay["my_stake_on_it"][0], :] = np.log1p([2, 5, 0, 0, 0])
    assert stakes("stay-or-shift", raided) == [1, 0, 0, 0, 0]       # fell, and had staked most away: home
    won = X.copy()
    won[lay["own_tokens_before"][0], :] = np.log1p(9)
    assert np.allclose(stakes("stay-or-shift", won), [4, 3, 0, 0, 0])    # rose from 9: as before
    calm = X.copy()
    calm[lay["its_stake_on_me"][0], 1:] = 0
    assert stakes("echo", calm) == [1, 0, 0, 0, 0] and stakes("grudge", calm) == [1, 0, 0, 0, 0]

    assert len(S.MEMORY) == S.GRAMMAR_SIZE and not set(S.MEMORY) & set(S.GRAMMAR)
    assert S.strategies_of("both") == list(S.GRAMMAR) + list(S.MEMORY)
    try:
        S.brain_for(small(), list(S.MEMORY)[0])
        raise AssertionError("a rule that remembers was dealt where nothing is remembered")
    except ValueError as e:
        assert "sense_last_game" in str(e)

    world = new_world(cfg)
    names = list(S.MEMORY)
    for k, u in enumerate(sorted(world.brains)):
        world.brains[u] = S.brain_for(cfg, names[k % len(names)])
    for _ in range(3):
        world.step(record_decisions=False)
        assert sum(world.tokens.values()) == cfg.total_tokens
    kept = GraphOfLife.from_checkpoint(world.to_checkpoint(), cfg)
    assert {u: b.brain_id for u, b in kept.brains.items()} == {u: b.brain_id for u, b in world.brains.items()}
    kept.step(record_decisions=False)


# ---------------------------------------------------------------------------
# A world without the game, and links an agent cuts
# ---------------------------------------------------------------------------

def test_without_the_game_an_iteration_is_only_its_reproduction_phase():
    assert SimConfig().game is True and SimConfig().link_cut == "off"
    quiet = small(game=False, prune_after="never")
    quiet.validate()
    assert SimConfig(game=False, prune_after="never").strain_id() == "gol-1+game=false+prune_after=never"
    assert quiet.n_inputs() == small().n_inputs() and quiet.n_outputs() == small().n_outputs()
    # No token crosses a link in a game that is not played, and no rule of the game goes with none.
    for rules in (dict(), dict(prune_after="both"), dict(prune_after="never", islands=True),
                  dict(prune_after="never", pool="genotype"), dict(prune_after="never", wealth_guard="heads"),
                  dict(prune_after="never", allocation="weakest_first"), dict(prune_after="never", sink="agents")):
        try:
            small(game=False, **rules).validate()
        except ValueError as exc:
            assert "game" in str(exc), str(exc)
        else:
            raise AssertionError(f"game = false accepted with {rules}")

    # Every copy changes, so every birth makes a genotype and nothing else does.
    world = new_world(small(game=False, prune_after="never", mutation_probability=1.0, seed=3))
    total = sum(world.tokens.values())
    births = 0
    for _ in range(8):
        made = world.next_brain_id
        first, second = world.step(record_decisions=True)
        assert (first["phase"], second["phase"]) == (1, 2)
        # The second phase decides nothing and changes nothing: the same agents, tokens, links and brains.
        assert second["decisions"] == {"allocations": [], "winners": [], "pruned_edges": []}
        for key in ("ids", "tokens", "brain_ids", "edges"):
            assert second[key] == first[key], f"the unplayed game changed {key}"
        assert second["cleanup"]["starved"] == 0 and second["cleanup"]["orphaned"] == 0
        assert first["decisions"]["pruned_edges"] == [], "a link lapsed under prune_after = never"
        assert world.next_brain_id - made == len(first["decisions"]["births"]), "a brain changed without a birth"
        assert sum(world.tokens.values()) == total
        births += len(first["decisions"]["births"])
        # Where nobody was removed, nobody but a parent or a child holds another number of tokens.
        if first["cleanup"]["starved"] == 0 and first["cleanup"]["orphaned"] == 0:
            touched = {b["agent"] for b in first["decisions"]["births"]} | {b["child"] for b in first["decisions"]["births"]}
            assert all(d == 0 for u, d in zip(first["ids"], first["delta"]) if u not in touched), (
                "an agent that had no child won or lost tokens without a game")
    assert births > 0, "eight iterations without a birth"

    # The same world for the same seed, and from a checkpoint.
    import gol_run
    import gol_store

    cfg = small(game=False, prune_after="reproduction", allow_gifting=True, link_cut="either", seed=8,
                checkpoint_every=3)
    with scratch_runs():
        straight = gol_store.create_run("straight", cfg)["id"]
        gol_run.advance(straight, until=8)
        paused = gol_store.create_run("paused", cfg)["id"]
        gol_run.advance(paused, until=3)
        gol_run.advance(paused, until=8)
        assert _what_was_recorded(paused) == _what_was_recorded(straight)


def _cut_as(world, cuts):
    """Make every agent have no child and say it would cut exactly the links `cuts` names for it."""
    heads = world.heads

    def observe(u, candidates, *features):
        Y = np.zeros((world.output_rows, len(candidates)))
        Y[heads["REPRO_FRACTION"], :] = [[0.0], [1.0]]       # nothing of its tokens to a child
        Y[heads["CUT"], :] = [[1.0 if v in cuts.get(u, ()) else 0.0 for v in candidates],
                              [0.0 if v in cuts.get(u, ()) else 1.0 for v in candidates]]
        return Y                                              # every mode a tie: the larger of yes and no wins

    world._observe = observe


def _path_world(**rules):
    settings = dict(n_nodes=5, k_neighbors=2, total_tokens=25, game=False, prune_after="never",
                    allow_handover=False)
    settings.update(rules)
    world = GraphOfLife(nx.path_graph(5), small(**settings))
    for u in range(5):
        world.tokens[u] = 5
    _rebook(world)
    return world


def test_an_agent_cuts_a_link_by_its_own_choice():
    plain, cutting = small(), small(link_cut="either")
    assert cutting.strain_id() == "gol-1+link_cut=either"
    assert cutting.n_outputs() == plain.n_outputs() + 2 and "CUT" in cutting.head_layout()
    assert "CUT" not in plain.head_layout()
    try:
        small(link_cut="one").validate()
    except ValueError as exc:
        assert "link_cut" in str(exc)
    else:
        raise AssertionError("link_cut = one was accepted")

    # 0 - 1 - 2 - 3 - 4.  Agent 1 says cut the link to 2; agents 3 and 4 both say cut theirs.
    said = {1: {2}, 3: {4}, 4: {3}}
    for rule, gone in (("either", [[1, 2], [3, 4]]), ("both", [[3, 4]])):
        world = _path_world(link_cut=rule, cull="off")
        _cut_as(world, said)
        first = world.reproduction_phase(record_decisions=True)
        assert first["decisions"]["cut"] == gone, f"link_cut = {rule} cut {first['decisions']['cut']}"
        assert first["decisions"]["pruned_edges"] == [] and first["decisions"]["births"] == []
        assert sorted(map(sorted, first["edges"])) == [e for e in [[0, 1], [1, 2], [2, 3], [3, 4]] if e not in gone]
        assert first["tokens"] == [5] * 5, "cutting a link cost a token"
        assert gol_series.frame_stats(first, heavy=False)["linksCut"] == len(gone)

    # With the cull, whoever is cut off from the largest piece dies of it, and the others inherit.
    world = _path_world(link_cut="either")
    _cut_as(world, {1: {2}})
    first = world.reproduction_phase(record_decisions=True)
    assert first["ids"] == [2, 3, 4] and first["cleanup"]["orphaned"] == 2
    assert sum(first["tokens"]) == 25

    # Nobody can cut without the setting: a world of the old rules has no such record and no such number.
    world = new_world(small(seed=4))
    first = world.step(record_decisions=True)[0]
    assert "cut" not in first["decisions"] and gol_series.frame_stats(first, heavy=False)["linksCut"] is None

    # A link an agent keeps can still lapse unused, and a cut link is not counted among the lapsed.
    world = _path_world(link_cut="either", prune_after="reproduction", cull="off")
    world.phase_count += 4                                   # the links are old: none counts as new
    _cut_as(world, {1: {2}})
    first = world.reproduction_phase(record_decisions=True)
    assert first["decisions"]["cut"] == [[1, 2]]
    assert first["decisions"]["pruned_edges"] == [[0, 1], [2, 3], [3, 4]] and first["edges"] == []


def test_with_prune_after_never_no_link_dies_unused():
    for rule, lapses in (("blotto", True), ("never", False)):
        world = new_world(small(prune_after=rule, seed=4))
        pruned = 0
        for _ in range(4):
            pruned += sum(len(f["decisions"]["pruned_edges"]) for f in world.step(record_decisions=True))
        assert (pruned > 0) == lapses, f"prune_after = {rule}: {pruned} links lapsed"


def test_on_a_fixed_network_a_world_of_turtles_stands_still():
    """
    The page Can open-ended evolution happen here at all?, on a fixed network:
    where every agent stakes everything at home, nothing ever changes.
    """
    import gol_strategies as S
    cfg = small(network="fixed", prune_after="never", allow_revolutions=False, seed=12)
    world = new_world(cfg)
    for u in world.brains:
        world.brains[u] = S.brain_for(cfg, "turtle")
    start = (dict(world.tokens), {u: b.brain_id for u, b in world.brains.items()})
    for _ in range(30):
        world.step(record_decisions=False)
        assert (dict(world.tokens), {u: b.brain_id for u, b in world.brains.items()}) == start


def test_on_a_fixed_network_a_kingdom_that_stays_home_is_forever():
    """
    The same page: on a fixed network under the largest stake, without
    coalitions, an agent holding more than half of all tokens that stakes
    everything at home keeps its node, and its tokens never fall, whatever the
    others do (here, the hundred rules of the grammar).
    """
    import gol_strategies as S
    cfg = small(network="fixed", prune_after="never", allow_revolutions=False, seed=13)
    world = new_world(cfg)
    names = list(S.GRAMMAR)
    for k, u in enumerate(sorted(world.brains)):
        world.brains[u] = S.brain_for(cfg, names[k % len(names)])
    king = sorted(world.brains)[len(world.brains) // 2]
    world.brains[king] = S.brain_for(cfg, "turtle")
    others = [u for u in world.tokens if u != king]
    world.tokens = {u: 0 for u in world.tokens}
    world.tokens[king] = cfg.total_tokens // 2 + 1
    for k, u in enumerate(others):                     # the rest shared out as evenly as whole tokens allow
        world.tokens[u] = (cfg.total_tokens - world.tokens[king]) // len(others) \
            + (k < (cfg.total_tokens - world.tokens[king]) % len(others))
    assert sum(world.tokens.values()) == cfg.total_tokens
    held, moved = world.tokens[king], 0
    for _ in range(40):
        before = dict(world.tokens)
        world.step(record_decisions=False)
        assert world.brains[king].brain_id == S.STRATEGY_IDS["turtle"], "the kingdom's node was taken"
        assert world.tokens[king] >= held, "the kingdom's tokens fell"
        held = world.tokens[king]
        moved += sum(world.tokens[u] != before[u] for u in others)
    assert held > cfg.total_tokens // 2 + 1 and moved, "nothing was staked on it, so nothing was shown"


def test_where_tokens_pass_only_to_newborns_every_line_keeps_its_tokens():
    """
    The page Can open-ended evolution happen here at all?, the simplest worlds:
    without the game, gifts, links that cost and the cull of cut-off pieces, a
    token changes hands only at a birth, so every founder's line holds forever
    what its founder held (research/simple/frozen.py), whether brains are
    copied or mixed at birth. Gifts break it in their first phase.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research", "simple"))
    import frozen

    plain = dict(game=False, cull="off", allow_gifting=False, link_token=False, link_upkeep="off",
                 link_search="off", prune_after="reproduction")
    for extra in ({}, dict(mix_at_birth=True), dict(allow_handover=True, mend_on_death=True)):
        cfg = small(seed=29, **plain, **extra)
        assert frozen.broken_at(cfg.to_dict(), 15) is None, f"{extra}: a line's tokens changed"
    assert frozen.broken_at(small(seed=29, **{**plain, "allow_gifting": True}).to_dict(), 15) is not None


def test_lines_counted_as_the_world_plays_agree_with_the_frames():
    """
    record_lines: a run that keeps a world every third iteration, stopped and
    taken up again, holds in each kept world what every living line went
    through since the kept world before; read off the frames by Experiment
    48's reader (research/long/e48_line.py), the same counts come out, step
    for step (after the first, which that reader starts at the first frame);
    in a world that copies brains and in one that mixes them at birth.
    """
    for mixing in (False, True):
        _lines_agree(mixing)


def _lines_agree(mixing):
    import gol_run
    import gol_store
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research", "long"))
    import e48_line

    cfg = small(seed=67, checkpoint_every=2, archive_every=3, record_lines=True, mix_at_birth=mixing)
    with scratch_runs():
        run = gol_store.create_run("lines", cfg)["id"]
        gol_run.advance(run, until=7)
        gol_run.advance(run, until=12)
        frames = e48_line.line(run, every=3)
        by_frames = {era["at"]: era for era in frames["eras"]}
        whole_before = None
        for at in (3, 6, 9, 12):
            kept = gol_store.kept_world(run, at)
            lines = kept["lines"]
            own = (lines[:, :4] - lines[:, 4:]).mean(axis=0)
            whole = kept["line_whole"]
            if at > 3:
                read = by_frames[at]
                # The frames' reader keeps a mixed birth it cannot tell from a change apart ("either").
                assert np.allclose(own[:3], [read["own_births"], read["own_conquests"],
                                             read["own_changes"] + read["own_either"]]), (mixing, at)
                for k, key in enumerate(("copies", "copies_changed", "brain_games", "brain_games_changed",
                                         "agent_iterations", "birth_copies", "birth_copies_changed")):
                    assert whole[k] - whole_before[k] == read["whole"][key] - by_frames[at - 3]["whole"][key], key
            whole_before = whole
        # The line card reads the counts off the kept worlds alone, and gets what it gets off the frames.
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research",
                                        "atlas"))
        import linecard
        config = gol_store.load_meta(run)["config"]
        from_kept = linecard.summary(linecard.counted(run, config), 3, config)
        from_frames = linecard.summary(frames, 3, config)
        assert from_kept["steps"] == from_frames["steps"] == 2
        for key in ("copies", "births", "conquests", "changes", "changes_by_chance", "share_of_chance"):
            assert np.isclose(from_kept[key], from_frames[key], equal_nan=True), (key, from_kept, from_frames)


if __name__ == "__main__":
    sys.exit(runner.main(globals()))

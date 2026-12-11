"""
The rules of the author's walkthrough of 24 October 2026, held to what they say.

research/screen/walkthrough.md chose them for the screen's next round of
random worlds: hidden units that pass a change on (hidden_activation), links
that cost a token (link_token) or upkeep a brain chooses (link_upkeep,
upkeep_to), the lottery game (contest), a mate that pays (mate_pays) and an
estate that flows to the nearest of the living (redistribution = local).
And the original engine's game, its stakes placed a token at a time with the
board in view (allocation, gol_rounds.py), back at the author's request of 28
October 2026. Every one is off by default, and the old rules' own tests in
test_engine.py hold that a world without them is the world it always was.

    python3 tests/test_rules.py
"""

from __future__ import annotations

import json
import sys

import runner  # first: the repository on the path, and a runs folder of the tests' own

import networkx as nx
import numpy as np

from gol_config import SimConfig
from GraphOfLife import GraphOfLife, decision_keys, make_brain, new_world
from gol_rounds import Board, schedule, who_places
from worlds import small


def _recorded(world, iterations):
    """Every frame a world records over some iterations, as canonical JSON."""
    return [json.dumps(frame, sort_keys=True)
            for _ in range(iterations) for frame in world.step(record_decisions=True)]


def _refused(cfg_kwargs, why):
    try:
        small(**cfg_kwargs).validate()
    except ValueError as exc:
        assert why in str(exc), (cfg_kwargs, str(exc))
    else:
        raise AssertionError(f"accepted {cfg_kwargs}")


# A world of each new rule, small enough to run many times.
RULES = {
    "tanh": dict(hidden_activation="tanh", hidden_layers=[12, 10, 8]),
    "link_token": dict(link_token=True),
    "link_token, mended": dict(link_token=True, mend_on_death=True, birth_links=2),
    "link_token, handover, reach": dict(link_token=True, allow_handover=True, link_search="reach"),
    "lottery": dict(contest="lottery", allow_revolutions=False, incumbency=1.5),
    "mate_pays": dict(mix_at_birth=True, mate_pays=True, hidden_layers=[16]),
    "upkeep, paid only": dict(link_upkeep="paid_only"),
    "upkeep, paid or used, to the estate": dict(link_upkeep="paid_or_used", upkeep_to="estate"),
    "local estate": dict(redistribution="local"),
    "local estate, mended": dict(redistribution="local", mend_on_death=True, birth_links=2),
    "revolutionary tokens separate": dict(revolt_tokens="separate"),
    "a coalition counted by heads": dict(wealth_guard="heads"),
    "a limit on a stake": dict(wealth_guard="limit"),
    "tokens level across links": dict(wealth_guard="level"),
    "no cull": dict(cull="off"),
    "no cull, link_token, local estate": dict(cull="off", link_token=True, redistribution="local"),
    "a source and a sink": dict(source="node", sink="agents", tokens_created_per_phase=40),
    "a source and a sink, mended, no cull, link_token": dict(source="node", sink="agents", tokens_created_per_phase=40,
                                                             mend_on_death=True, birth_links=2, link_token=True,
                                                             cull="off"),
    "islands": dict(islands=True),
    "islands, coalitions by heads, home advantage": dict(islands=True, wealth_guard="heads", incumbency=1.5),
    "islands, lottery, tokens level": dict(islands=True, contest="lottery", allow_revolutions=False,
                                           wealth_guard="level"),
    "islands, changed at splits only, mended, link_token": dict(islands={"mutation": "split"},
                                                                mend_on_death=True, birth_links=2, link_token=True),
    "islands, stakes alone, one pile, tokens keep": dict(islands={"stakes": "alone", "tokens": "island",
                                                                  "keeps": "tokens"}),
    "islands, mutant births, nodes leave, split by chance": dict(islands={"births": "mutant", "mutation": "node",
                                                                          "split": "chance"}),
    "islands, every child an island, one pile, home kept": dict(islands={"births": "always", "tokens": "island",
                                                                         "mutation": "births"}, keep_home=0.2),
    "islands, no cull, local estate, strangers": dict(islands=True, cull="off", redistribution="local",
                                                      link_search="walk"),
    "no game, no link lapses": dict(game=False, prune_after="never"),
    "no game, gifts, unused links lapse, either end cuts": dict(game=False, prune_after="reproduction",
                                                               allow_gifting=True, link_cut="either"),
    "no game, both ends cut, local estate, no cull": dict(game=False, prune_after="never", link_cut="both",
                                                         redistribution="local", cull="off"),
    "the game, either end cuts, no link lapses": dict(link_cut="either", prune_after="never"),
    "senses": dict(sense_time=True, sense_last_game=True),
    "senses with gifts, binary brains": dict(sense_time=True, sense_last_game=True, sense_gifts=True,
                                             allow_gifting=True, brain_kind="binary"),
    "senses, islands": dict(sense_last_game=True, islands=True),
    "senses, weakest first, lottery": dict(sense_time=True, sense_last_game=True, allocation="weakest_first",
                                           contest="lottery", allow_revolutions=False),
    "a fixed network": dict(network="fixed", prune_after="never"),
    "locks": dict(locks=True),
    "locks, lottery, mixing at birth, mutation on replication": dict(
        locks=True, contest="lottery", allow_revolutions=False, mix_at_birth=True, mutate_on_replication=True),
    "locks, a fixed network, the last game": dict(locks=True, network="fixed", prune_after="never",
                                                  sense_last_game=True),
    "a fixed network, lottery, senses, mutation on replication": dict(
        network="fixed", prune_after="never", contest="lottery", allow_revolutions=False, sense_time=True,
        sense_last_game=True, mutate_on_replication=True),
    "genotype pools": dict(pool="genotype"),
    "family pools": dict(pool="family", tag_rate=0.2),
    "weakest first": dict(allocation="weakest_first"),
    "strongest first, home kept": dict(allocation="strongest_first", keep_home=0.2),
    "strongest first, lottery, gifts": dict(allocation="strongest_first", contest="lottery",
                                            allow_revolutions=False, allow_gifting=True),
    "everything": dict(hidden_activation="tanh", hidden_layers=[12, 10, 8], link_token=True,
                       link_upkeep="paid_or_used", upkeep_to="estate", contest="lottery",
                       allow_revolutions=False, mix_at_birth=True, mix_mates="parents",
                       mate_pays=True, redistribution="local", link_search="reach"),
}


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def test_every_new_rule_is_off_by_default_and_named_when_on():
    import gol_config
    assert SimConfig().strain_id() == "gol-1"
    for label, rule in RULES.items():
        cfg = small(**rule)
        cfg.validate()
        name = cfg.strain_id()
        for key, value in rule.items():
            if key not in gol_config.MECHANICS or value == gol_config.MECHANICS[key]:
                continue
            if isinstance(value, dict):                 # islands with switches: itself, then each switch
                parts = [key] + [f"{key}.{k}={v}" for k, v in value.items()]
            else:
                parts = [key if value is True else f"{key}={str(value).lower() if isinstance(value, bool) else value}"]
            for spelt in parts:
                assert f"+{spelt}" in name, f"{label}: {spelt} is missing from {name}"


def test_what_each_new_rule_needs():
    _refused(dict(contest="lottery"), "allow_revolutions")
    _refused(dict(mate_pays=True), "mix_at_birth")
    _refused(dict(hidden_activation="tanh", brain_kind="binary", hidden_layers=[24, 16]), "binary")
    _refused(dict(upkeep_to="estate"), "link_upkeep")
    _refused(dict(revolt_tokens="separate", allow_revolutions=False), "allow_revolutions")
    _refused(dict(wealth_guard="heads", allow_revolutions=False), "allow_revolutions")
    _refused(dict(wealth_guard="limit", allocation="weakest_first"), "allocation")
    _refused(dict(pool="family"), "tag_rate")
    _refused(dict(tag_rate=0.2), "pool")
    _refused(dict(pool="genotype", allocation="weakest_first"), "allocation")
    _refused(dict(allocation="weakest_first", proto={"came_from": True}), "proto")
    _refused(dict(islands=True, pool="genotype"), "islands")
    _refused(dict(islands=True, allocation="strongest_first"), "islands")
    _refused(dict(islands=True, proto={"came_from": True}), "islands")
    _refused(dict(source="node", proto={"came_from": True}), "proto")
    _refused(dict(sense_gifts=True), "allow_gifting")
    _refused(dict(network="fixed"), "prune_after")
    _refused(dict(network="fixed", prune_after="never", allow_gifting=True), "allow_gifting")
    _refused(dict(network="fixed", prune_after="never", game=False), "game")
    _refused(dict(sense_time=True, proto={"came_from": True}), "proto")
    _refused(dict(cull="off", proto={"came_from": True}), "proto")
    small(source="node").validate()                     # a source with no inflow is allowed
    for setting in ("hidden_activation", "contest", "link_upkeep", "upkeep_to", "allocation", "revolt_tokens", "pool",
                    "wealth_guard", "cull", "source", "sink"):
        _refused({setting: "no-such-rule"}, setting)


def test_upkeep_adds_one_decision_to_the_brain_and_nothing_else():
    plain, paying = small(), small(link_upkeep="paid_only")
    assert paying.n_outputs() == plain.n_outputs() + 2
    assert "UPKEEP" in paying.head_layout() and "UPKEEP" not in plain.head_layout()
    assert paying.n_inputs() == plain.n_inputs()


def test_a_step_allocation_adds_the_board_to_every_observation_and_no_head():
    import gol_config
    plain = small()
    assert "board" not in plain.input_layout()
    for mode in ("weakest_first", "strongest_first"):
        step = small(allocation=mode)
        start, stop, kind = step.input_layout()["board"]
        assert (stop - start, kind) == (len(gol_config.BOARD), "magnitude")
        assert step.n_inputs() == plain.n_inputs() + len(gol_config.BOARD)
        assert step.n_outputs() == plain.n_outputs()


# ---------------------------------------------------------------------------
# A token at a time
# ---------------------------------------------------------------------------

def test_the_rounds_go_as_the_author_described_them():
    """
    Strongest first: the richest places alone first, and every agent places a last token in the last
    round. Weakest first: everyone places in the first round, and the richest places its last alone.
    The rounds worked out at once are the rounds taken one at a time.
    """
    tokens = {1: 3, 2: 1, 3: 2, 4: 0}
    assert schedule(tokens, "strongest_first") == [[1], [1, 3], [1, 2, 3]]
    assert schedule(tokens, "weakest_first") == [[1, 2, 3], [1, 3], [1]]
    rng = np.random.RandomState(5)
    for _ in range(100):
        left = {int(u): int(rng.choice([0, 1, 2, 3, 7])) for u in rng.choice(50, 9, replace=False)}
        for mode in ("weakest_first", "strongest_first"):
            rounds, now = [], dict(left)
            while who_places(now, mode):
                rounds.append(who_places(now, mode))
                for u in rounds[-1]:
                    now[u] -= 1
            assert schedule(left, mode) == rounds, (left, mode)


def test_the_board_reads_the_game_as_it_stands():
    """
    Three agents in a line, 1 - 2 - 3, with 3, 1 and 2 tokens left; 1 has staked two on 2 and 3 one.
    Each reads what is on 2, who leads it and by how much, and what is still to come around it.
    """
    from types import SimpleNamespace
    from gol_config import BOARD
    neighs = {1: [2], 2: [1, 3], 3: [2]}
    world = SimpleNamespace(cfg=SimpleNamespace(contest="largest", revolt_tokens="both"), _mark_flow=lambda u, v: None)
    stakes = {v: {} for v in neighs}
    board = Board(world, neighs, stakes, {v: {} for v in neighs}, {v: 0 for v in neighs},
                  {(1, 2): 0, (2, 3): 0}, {1: 5, 2: 1, 3: 3})
    for u, v in ((1, 2), (1, 2), (3, 2)):
        board.place(u, v, revolutionary=False)
    board.new_round()

    def read(u, targets):
        return {name: dict(zip(targets, np.expm1(row).round(6))) for name, row in zip(BOARD, board.read(u, targets))}

    one, three = read(1, [1, 2]), read(3, [3, 2])
    assert one["staked"][2] == 3 and one["lead"][2] == 2 and one["mine"][2] == 2 and one["leading"][2] == 1
    assert one["would_win"][2] == 1 and one["gap"][2] == 1 and one["behind"][2] == 0
    assert three["mine"][2] == 1 and three["leading"][2] == 0 and three["behind"][2] == 2
    assert three["would_win"][2] == 0 and three["others_most"][2] == 2 and three["crossed"][2] == 1
    # Left: 1 has 3, 2 has 1, 3 has 2; around 2 (itself and both neighbours) 6, of which 3 is 1's.
    assert one["my_left"][2] == 3 and one["its_left"][2] == 1 and one["around_left"][2] == 6
    assert one["rivals_left"][2] == 3 and one["rival_most_left"][2] == 2 and three["rival_most_left"][2] == 3
    assert one["crossed"][1] == 1 and one["mine"][1] == 0


# ---------------------------------------------------------------------------
# The brain's curve
# ---------------------------------------------------------------------------

def test_tanh_hidden_units_are_tanh_and_pass_a_change_through_three_layers():
    rng = np.random.default_rng(3)
    gains = {}
    for curve in ("sigmoid", "tanh"):
        cfg = small(hidden_activation=curve, hidden_layers=[16, 16, 16])
        brain = make_brain(cfg, 1, np.random.RandomState(4))
        x = rng.normal(0, 1, (cfg.n_inputs(), 9))
        squash = np.tanh if curve == "tanh" else (lambda z: 1 / (1 + np.exp(-z)))
        a = x
        for i, (W, b) in enumerate(zip(brain.weights, brain.biases)):
            z = W.astype(float) @ a + b.astype(float)
            a = z if i == len(brain.weights) - 1 else squash(z)
        assert np.allclose(brain.forward(x), a), f"a {curve} brain is not the network it says"
        eps = rng.normal(0, 0.1, x.shape)
        d = brain.forward(x + eps) - brain.forward(x)
        gains[curve] = float(np.sqrt((d ** 2).mean()) / np.sqrt((eps ** 2).mean()))
    assert gains["sigmoid"] < 0.05 < 0.2 < gains["tanh"], gains


# ---------------------------------------------------------------------------
# Tokens are conserved under every new rule, and every frame keeps its contract
# ---------------------------------------------------------------------------

def test_every_new_rule_conserves_tokens_with_the_links_counted():
    # A world with a source or a sink is open: its tokens are not a fixed sum,
    # and its books must add up instead.
    for label, rule in RULES.items():
        cfg = small(seed=21, **rule)
        world = new_world(cfg)
        held_by_links = cfg.link_token
        closed = cfg.source == "off" and cfg.sink == "off"
        for _ in range(15):
            for frame in world.step(record_decisions=False):
                total = frame["summary"]["tokens"] + (frame["summary"]["edges"] if held_by_links else 0)
                assert total == cfg.total_tokens or not closed, (
                    f"{label}: {total} tokens at iteration {frame['iteration']}, phase {frame['phase']}")
                assert min(frame["tokens"], default=1) >= 0, f"{label}: an agent in debt"
            assert world.tokens_held() == world.tokens_booked(), (
                f"{label}: the world holds {world.tokens_held()} tokens, its books say {world.tokens_booked()}")


def test_every_new_rule_keeps_the_frame_contract():
    for label, rule in RULES.items():
        cfg = small(seed=8, **rule)
        expected = decision_keys(cfg)
        world = new_world(cfg)
        for _ in range(4):
            for frame in world.step(record_decisions=True):
                decisions = frame["decisions"]
                if frame["phase"] == 1:
                    records = [("reproduction", decisions)] + [("birth", b) for b in decisions["births"]]
                else:
                    records = [("game", decisions)]
                    records += [("allocation", a) for a in decisions["allocations"]]
                    records += [("winner", w) for w in decisions["winners"]]
                for kind, record in records:
                    assert set(record) == expected[kind], (
                        f"{label}: a {kind} record holds {sorted(record)}, not {sorted(expected[kind])}")


def test_every_new_rule_resumes_to_the_same_run():
    for label, rule in RULES.items():
        cfg = small(seed=31, **rule)
        world = new_world(cfg)
        _recorded(world, 3)
        blob = {k: v.copy() for k, v in world.to_checkpoint().items()}
        straight_on = _recorded(world, 3)
        restored = GraphOfLife.from_checkpoint(blob, cfg)
        assert _recorded(restored, 3) == straight_on, f"{label}: the resumed run diverged"


# ---------------------------------------------------------------------------
# Links that hold a token
# ---------------------------------------------------------------------------

def test_a_link_costs_its_maker_a_token_and_no_token_makes_no_link():
    world = new_world(small(link_token=True))
    a, b = sorted(world.G.nodes())[:2]
    if world.G.has_edge(a, b):
        world._drop_edges([(a, b)])
    world.tokens[a] = 1
    assert world._make_link(a, b) and world.G.has_edge(a, b) and world.tokens[a] == 0
    world._drop_edges([(a, b)])
    assert not world._make_link(a, b) and not world.G.has_edge(a, b), "a maker without a token made a link"


def test_a_lapsing_link_gives_its_token_to_one_of_its_ends():
    world = new_world(small(link_token=True))
    u, v = sorted(world._edge_key(*e) for e in world.G.edges())[0]
    before = world.tokens[u] + world.tokens[v]
    world._lapse([(u, v)])
    assert not world.G.has_edge(u, v)
    assert world.tokens[u] + world.tokens[v] == before + 1


def test_the_links_of_the_dead_go_to_the_agents_they_joined():
    world = new_world(small(link_token=True))
    u = sorted(world.G.nodes())[0]
    neighbours = sorted(world.G.neighbors(u))
    held = {v: world.tokens[v] for v in neighbours}
    world._release_links({u})
    for v in neighbours:
        assert world.tokens[v] == held[v] + 1, "a neighbour of the dead did not get its link's token"


def test_a_world_with_link_tokens_pays_for_its_seed_graph():
    cfg = small(link_token=True)
    world = new_world(cfg)
    assert sum(world.tokens.values()) + world.G.number_of_edges() == cfg.total_tokens


# ---------------------------------------------------------------------------
# The lottery
# ---------------------------------------------------------------------------

def test_a_separate_revolutionary_token_counts_for_the_coalition_alone():
    # Agent 1 stakes 10 and flags 6 of them; agent 2 stakes 8. Under both, 1's
    # claim is all of its 10 and it leads; under separate it claims only the 4
    # it did not flag, so 2 leads, and 1's 6 flagged tokens are too few to
    # outweigh 2's 8 as a coalition.
    from gol_rounds import would_take
    stakes, revolts = {1: 10, 2: 8, 3: 3}, {1: 6}
    both, separate = new_world(small()), new_world(small(revolt_tokens="separate"))
    assert both._claims(stakes, revolts) == stakes
    assert separate._claims(stakes, revolts) == {1: 4, 2: 8, 3: 3}
    rng = np.random.RandomState(0)
    assert GraphOfLife._resolve_winner(both._claims(stakes, revolts), revolts, rng)[0] == 1
    assert GraphOfLife._resolve_winner(separate._claims(stakes, revolts), revolts, rng)[0] == 2
    # The board the token-at-a-time game reads tells the same.
    assert would_take(stakes, revolts) == 1 and would_take(stakes, revolts, separate=True) == 2


def test_a_coalition_counted_by_heads_takes_a_node_from_any_stake():
    # Agent 1 stakes 100; agents 2 and 3 stake and flag one token each. By tokens their 2 do not
    # outweigh 100; by heads they are two against one.
    stakes, revolts = {1: 100, 2: 1, 3: 1}, {2: 1, 3: 1}
    rng = np.random.RandomState(0)
    assert GraphOfLife._resolve_winner(stakes, revolts, rng) == (1, 100, False)
    for _ in range(20):
        winner, largest, by_coalition = GraphOfLife._resolve_winner(stakes, revolts, rng, heads=True)
        assert winner in (2, 3) and largest == 100 and by_coalition
    # One head is not more than one: a single agent against the largest staker takes nothing.
    assert GraphOfLife._resolve_winner({1: 100, 2: 1}, {2: 1}, rng, heads=True)[0] == 1
    # The weakest still rise first: 2 and 3, a token each, outnumber 4 and the largest staker
    # only once 4 has joined them, and the winner is drawn from the rung that tips it.
    for _ in range(20):
        assert GraphOfLife._resolve_winner({1: 100, 2: 1, 3: 1, 4: 5}, {2: 1, 3: 1, 4: 5}, rng, heads=True)[0] == 4


def test_a_limited_stake_is_at_most_what_the_nodes_agent_holds():
    # One agent holds nearly everything among neighbours with two tokens each. Whatever its brain
    # says, at most two of its tokens reach each neighbour's node and the rest stays at home.
    world = new_world(small(wealth_guard="limit"))
    rich = max(world.G.nodes(), key=world.G.degree)
    pool, others = sum(world.tokens.values()), world.G.number_of_nodes() - 1
    world.tokens = {u: 2 for u in world.G.nodes()}
    world.tokens[rich] = pool - 2 * others
    held = dict(world.tokens)
    records = world.blotto_phase(record_decisions=True)["decisions"]["allocations"]
    assert len(records) == others + 1
    for record in records:
        assert sum(record["alloc"]) == held[record["agent"]]
        assert all(amount <= held[target] for target, amount in zip(record["targets"][1:], record["alloc"][1:]))
    mine = next(r for r in records if r["agent"] == rich)
    assert mine["alloc"][0] >= held[rich] - 2 * world.G.degree(rich) > 0
    # An agent with no link has no stake to limit, and keeps its tokens at home.
    alone = new_world(small(wealth_guard="limit"))
    lonely = min(alone.G.nodes(), key=alone.G.degree)
    alone.G.remove_edges_from(list(alone.G.edges(lonely)))
    had = alone.tokens[lonely]
    mine = next(r for r in alone.blotto_phase(record_decisions=True)["decisions"]["allocations"] if r["agent"] == lonely)
    assert mine["alloc"] == [had]
    # Without the rule the same agent in the same world stakes more than two on a neighbour's node.
    free = new_world(small())
    free.tokens = dict(held)
    mine = next(r for r in free.blotto_phase(record_decisions=True)["decisions"]["allocations"] if r["agent"] == rich)
    assert max(mine["alloc"][1:]) > 2


def test_levelling_passes_one_token_down_every_link_and_keeps_every_token():
    world = new_world(small(wealth_guard="level"))
    hub = max(world.G.nodes(), key=world.G.degree)
    near = sorted(world.G.neighbors(hub))
    pool = sum(world.tokens.values())
    for u in world.G.nodes():
        world.tokens[u] = 3
    world.tokens[hub] = pool - 3 * (world.G.number_of_nodes() - 1)
    assert world.tokens[hub] > 3 + 2 * len(near)
    world._level()
    assert sum(world.tokens.values()) == pool
    assert world.tokens[hub] == pool - 3 * (world.G.number_of_nodes() - 1) - len(near)
    # A neighbour got the hub's token, and may then have passed one on or got one more.
    assert all(world.tokens[u] >= 3 for u in near) and min(world.tokens.values()) >= 3
    # A gap of one moves nothing.
    for u in world.G.nodes():
        world.tokens[u] = 3
    world.tokens[hub] = 4
    world._level()
    assert world.tokens[hub] == 4 and set(world.tokens.values()) == {3, 4}
    # And a world plays under it with every token kept.
    world = new_world(small(wealth_guard="level"))
    total = sum(world.tokens.values())
    for _ in range(20):
        world.step(record_decisions=False)
    assert sum(world.tokens.values()) == total


def test_pooled_stakes_count_as_one_sides_and_the_owner_keeps_its_own_sides_win():
    # Agents 1 and 2 share a genotype and stake 3 each on the node of agent 3,
    # which stakes 5 on itself: pooled they are one side of 6, and the larger
    # staker of that side, the first of the tie, makes its offer. If 3 shares
    # their genotype, its own side wins and it keeps its node.
    world = new_world(small(pool="genotype"))
    a, b, owner = sorted(world.brains)[:3]
    world.brains[b].brain_id = world.brains[a].brain_id
    offers = {a: 3, b: 3, owner: 5}
    assert world._pooled(owner, offers) == {a: 6, owner: 5}
    world.brains[owner].brain_id = world.brains[a].brain_id
    assert world._pooled(owner, offers) == {owner: 11}
    plain = new_world(small())
    assert plain._weighed(owner, offers) == offers, "pools changed a world without them"


def test_a_family_outlives_its_genotypes_and_starts_anew_at_its_rate():
    # A copy keeps its genotype and so its family; a mutated brain starts a
    # family of its own with chance tag_rate. At a rate near nought every brain
    # stays in a founder's family; at one, every brain is a family of its own.
    keep = new_world(small(pool="family", tag_rate=1e-12, mutation_probability=0.5))
    founders = {brain.brain_id for brain in keep.brains.values()}
    for _ in range(4):
        keep.step()
    assert any(brain.brain_id not in founders for brain in keep.brains.values()), "nothing mutated"
    assert all(keep.family(brain.brain_id) in founders for brain in keep.brains.values())
    fresh = new_world(small(pool="family", tag_rate=1.0, mutation_probability=0.5))
    for _ in range(4):
        fresh.step()
    assert all(fresh.family(brain.brain_id) == brain.brain_id for brain in fresh.brains.values())
    # Tags are let go at each cleanup; the game's mutations come after its
    # cleanup, so at most the genotypes they replaced wait for the next one.
    assert len(fresh.tag_of) <= 2 * len(fresh.brains), "the tags of dead genotypes were kept"


def test_the_lottery_draws_the_taker_in_proportion_to_its_stake():
    world = new_world(small(contest="lottery", allow_revolutions=False))
    wins = sum(world._lottery({7: 3.0, 9: 1.0})[0] == 7 for _ in range(4000))
    assert 0.72 < wins / 4000 < 0.78, wins / 4000
    assert world._lottery({5: 2.0})[0] == 5


# ---------------------------------------------------------------------------
# A mate that pays
# ---------------------------------------------------------------------------

def test_a_mate_pays_its_child_and_never_its_last_token():
    cfg = small(mix_at_birth=True, mate_pays=True, hidden_layers=[16], seed=12)
    world = new_world(cfg)
    paid_any = False
    for _ in range(6):
        births = {}
        frame = world.reproduction_phase(record_decisions=True)
        for b in frame["decisions"]["births"]:
            births[b["child"]] = b["invested"]
        for mate, child, amount in frame["decisions"]["mate_paid"]:
            paid_any = True
            assert 1 <= amount <= births[child], "a mate paid more than the parent gave"
        world.blotto_phase(record_decisions=False)
        world.iteration += 1
    assert paid_any, "no mate ever paid"
    world._dues_of_mates = [(m, c, 5) for m, c in [(sorted(world.G.nodes())[0], sorted(world.G.nodes())[1])]]
    m = world._dues_of_mates[0][0]
    world.tokens[m] = 1
    assert world._pay_mates() == [] and world.tokens[m] == 1, "a mate gave its last token"


# ---------------------------------------------------------------------------
# Upkeep
# ---------------------------------------------------------------------------

def test_under_paid_only_every_link_left_was_paid_for_or_is_new():
    cfg = small(link_upkeep="paid_only", seed=14)
    world = new_world(cfg)
    for _ in range(3):
        world.step(record_decisions=False)
    for _ in range(4):
        frame = world.reproduction_phase(record_decisions=True)
        for payer, other in frame["decisions"]["upkeep"]:
            assert world.edge_paid_at.get(world._edge_key(payer, other)) == world.iteration
        world.blotto_phase(record_decisions=False)
        for u, v in world.G.edges():
            assert world.edge_paid_at.get(world._edge_key(u, v)) == world.iteration, (
                "a link nobody paid for outlived the game")
        world.iteration += 1


def test_upkeep_never_takes_an_agents_last_token():
    world = new_world(small(link_upkeep="paid_or_used"))
    u = sorted(world.G.nodes())[0]
    others = sorted(world.G.neighbors(u))
    world.tokens[u] = 2
    paid = world._pay_upkeep([(u, v, 1.0) for v in others])
    assert len(paid) == 1 and world.tokens[u] == 1, "upkeep took more than the agent could spare"


def test_upkeep_to_the_estate_joins_the_pool_of_the_dead():
    world = new_world(small(link_upkeep="paid_only", upkeep_to="estate"))
    u = sorted(world.G.nodes())[0]
    v = sorted(world.G.neighbors(u))[0]
    held_v = world.tokens[v]
    world._pay_upkeep([(u, v, 1.0)])
    assert world._upkeep_pool == 1 and world.tokens[v] == held_v
    world._cleanup_and_redistribute()
    assert world._upkeep_pool == 0


# ---------------------------------------------------------------------------
# The local estate
# ---------------------------------------------------------------------------

def _chain_world(redistribution="local"):
    """A line of five agents, 0 - 1 - 2 - 3 - 4, built by hand."""
    cfg = small(redistribution=redistribution, n_nodes=5, k_neighbors=2, total_tokens=50)
    world = GraphOfLife(None, cfg, _empty=True)
    for u in range(5):
        world.G.add_node(u)
        world._register_agent(u, 10, make_brain(cfg, u + 1, np.random.RandomState(u)), -1)
    for u in range(4):
        world._add_edge(u, u + 1)
    world.next_agent_id, world.next_brain_id = 5, 6
    return world


def test_a_local_estate_flows_step_by_step_to_the_nearest_living():
    world = _chain_world()
    # Agents 3 and 4 die; 3 is next to the living agent 2, and 4 two steps from it.
    given, rest = world._flow_estates({3: 10, 4: 10}, {3, 4})
    assert (given, rest) == (20, 0)
    assert world.tokens[2] == 30 and world.tokens[1] == 10, "the estates did not reach the nearest living agent"


def test_a_piece_cut_off_whole_flows_out_across_the_link_it_lost():
    world = _chain_world()
    # The link 2 - 3 lapses, cutting off 3 and 4; their estates still reach 2.
    world._lapsed = []
    world._lapse([(2, 3)])
    report = world._cleanup_and_redistribute()
    assert report["orphaned"] == 2
    assert sorted(world.G.nodes()) == [0, 1, 2]
    assert world.tokens[2] == 30 and world.tokens[0] == world.tokens[1] == 10


def test_an_estate_with_no_way_to_the_living_goes_to_the_parent():
    world = _chain_world()
    world.G.add_node(9)
    world._register_agent(9, 7, make_brain(world.cfg, 99, np.random.RandomState(9)), 0)
    given, rest = world._flow_estates({9: 7}, {9})
    assert (given, rest) == (7, 0) and world.tokens[0] == 17


def test_a_local_estate_splits_evenly_among_the_nearest():
    world = _chain_world()
    # Agent 2 dies between 1 and 3: each gets half.
    given, rest = world._flow_estates({2: 10}, {2})
    assert given == 10 and world.tokens[1] == world.tokens[3] == 15


def test_a_mutation_of_so_many_numbers_changes_no_more_than_that():
    """
    Under mutation_numbers a mutation changes exactly so many of a brain's
    numbers (fewer if one is drawn twice) and redraws nothing, where the
    engine's own changes a share of all of them at once. At 0 a world plays
    as it always did. Not for binary brains, and not a negative count.
    """
    import dataclasses
    cfg = small(seed=81, mutation_probability=1.0, mutate_on_replication=True)
    for k in (1, 5, 40):
        brain = make_brain(dataclasses.replace(cfg, mutation_numbers=k), 1, np.random.RandomState(k))
        before = [x.copy() for x in brain.weights + brain.biases]
        assert brain.mutate(2, np.random.RandomState(k + 1)) and brain.brain_id == 2 and brain.parent_brain_id == 1
        changed = sum(int((a != b).sum()) for a, b in zip(brain.weights + brain.biases, before))
        assert 1 <= changed <= k, (k, changed)
    whole = make_brain(cfg, 1, np.random.RandomState(1))
    before = [x.copy() for x in whole.weights + whole.biases]
    whole.mutate(2, np.random.RandomState(2))
    total = sum(x.size for x in before)
    assert sum(int((a != b).sum()) for a, b in zip(whole.weights + whole.biases, before)) > total * cfg.mutation_sparsity / 2
    # A world of small mutations lives and its brains do change.
    world = new_world(dataclasses.replace(cfg, mutation_numbers=3))
    start = {b.brain_id for b in world.brains.values()}
    for _ in range(5):
        world.step(record_decisions=False)
    assert world.G.number_of_nodes() > 0 and {b.brain_id for b in world.brains.values()} - start
    _refused(dict(mutation_numbers=-1), "mutation_numbers")
    _refused(dict(mutation_numbers=3, brain_kind="binary"), "binary")


def test_a_brain_inherits_its_step_and_a_mutation_doubles_or_halves_it():
    """
    Under inherited_step every brain carries how many of its numbers a
    mutation changes. Founders start at the share mutation_sparsity names; a
    copy keeps its parent's; a mutation first doubles or halves the step,
    never below one number nor above all of them, and then changes that many.
    The steps are kept with a world and come back with it; a world kept
    without them starts every brain at a founder's. Without the rule no brain
    has a step and nothing is kept. Not for binary brains, nor with
    mutation_numbers.
    """
    import dataclasses
    from GraphOfLife import Brain
    cfg = small(seed=82, inherited_step=True, mutation_probability=1.0, mutate_on_replication=True)
    numbers, first = Brain.numbers(cfg), Brain.first_step(cfg)
    brain = make_brain(cfg, 1, np.random.RandomState(1))
    assert numbers == sum(x.size for x in brain.weights + brain.biases)
    assert brain.step == first == max(1, round(numbers * cfg.mutation_sparsity)) and brain.copy().step == first
    seen, rng = set(), np.random.RandomState(2)
    for _ in range(60):
        before, was = [x.copy() for x in brain.weights + brain.biases], brain.step
        assert brain.mutate(2, rng)
        assert brain.step in (min(numbers, was * 2), max(1, was // 2)), (was, brain.step)
        changed = sum(int((a != b).sum()) for a, b in zip(brain.weights + brain.biases, before))
        assert changed <= brain.step, (changed, brain.step)
        seen.add(brain.step)
    assert 1 <= min(seen) and max(seen) <= numbers and len(seen) > 3, seen
    world = new_world(cfg)
    for _ in range(5):
        world.step(record_decisions=False)
    steps = {u: b.step for u, b in world.brains.items()}
    assert len(set(steps.values())) > 1, "no step ever changed"
    kept = world.to_checkpoint()
    back = GraphOfLife.from_checkpoint(kept, cfg)
    assert {u: b.step for u, b in back.brains.items()} == steps
    plain = dataclasses.replace(cfg, inherited_step=False)
    old = new_world(plain)
    assert all(b.step == 0 for b in old.brains.values()) and "brain_steps" not in old.to_checkpoint()
    on = GraphOfLife.from_checkpoint(old.to_checkpoint(), cfg)
    assert all(b.step == first for b in on.brains.values())
    _refused(dict(inherited_step=True, brain_kind="binary"), "binary")
    _refused(dict(inherited_step=True, mutation_numbers=3), "mutation_numbers")


# ---------------------------------------------------------------------------
# Senses
# ---------------------------------------------------------------------------

def test_the_senses_show_the_last_game_and_gifts_as_they_were():
    cfg = small(seed=41, sense_time=True, sense_last_game=True, sense_gifts=True, allow_gifting=True)
    world = new_world(cfg)
    rows = {name: slice(a, b) for name, (a, b, _) in cfg.input_layout().items()}
    for _ in range(3):
        frames = world.step(record_decisions=True)
    game = frames[-1]["decisions"]
    staked = {}
    for entry in game["allocations"]:
        for v, amount in zip(entry["targets"], entry["alloc"]):
            staked[(entry["agent"], v)] = staked.get((entry["agent"], v), 0) + amount
    assert world.last_stakes == {k: v for k, v in staked.items() if v > 0}, "the stakes remembered are not the stakes"
    won = {w["node"]: w["winner"] for w in game["winners"]}
    assert all(world.last_won[v] == w for v, w in won.items())
    gifts = {}
    for g, t, a in frames[0]["decisions"]["gifts"]:
        gifts[(g, t)] = gifts.get((g, t), 0) + a
    assert world.last_gifts == gifts

    features = world._precompute_features()
    log_deg, neighs, q_tok, q_deg, log_tok, at_risk = features
    u = next(u for u in world.G.nodes() if world.G.degree[u] > 0)
    cands = [u] + sorted(world.G.neighbors(u))
    X = world._inputs(u, cands, log_deg, q_tok, q_deg, log_tok, at_risk)
    assert np.isclose(X[rows["own_age"]][0, 0], np.log1p(world._age_of(u)))
    for j, v in enumerate(cands):
        assert np.isclose(X[rows["its_stake_on_me"]][0, j], np.log1p(world.last_stakes.get((v, u), 0)))
        assert np.isclose(X[rows["my_stake_on_it"]][0, j], np.log1p(world.last_stakes.get((u, v), 0)))
        assert X[rows["it_took_me"]][0, j] == (v != u and world.last_won.get(u) == v)
        assert X[rows["i_took_it"]][0, j] == (v != u and world.last_won.get(v) == u)
        assert np.isclose(X[rows["its_gift_to_me"]][0, j], np.log1p(world.last_gifts.get((v, u), 0)))

    # The phase flag, as each phase's looks see it.
    seen = []
    inputs = world._inputs

    def looking(*args):
        X = inputs(*args)
        seen.append((world._in_game, set(X[rows["in_game"]].ravel().tolist())))
        return X
    world._inputs = looking
    world.step(record_decisions=False)
    assert {False, True} == {phase for phase, _ in seen}
    assert all(flags == {float(phase)} for phase, flags in seen)
    assert seen[0][0] is False, "an iteration begins with reproduction"


def test_the_senses_add_rows_only_when_on():
    plain = small()
    for sense in ("sense_time", "sense_last_game"):
        on = small(**{sense: True})
        assert on.n_inputs() > plain.n_inputs(), sense
        assert set(plain.input_layout()) < set(on.input_layout()), sense
    assert small(sense_gifts=True, allow_gifting=True).n_inputs() == small(allow_gifting=True).n_inputs() + 2


# ---------------------------------------------------------------------------
# A fixed network
# ---------------------------------------------------------------------------

def test_a_fixed_network_never_changes_and_an_empty_node_waits_to_be_taken():
    cfg = small(seed=43, network="fixed", prune_after="never")
    world = new_world(cfg)
    nodes, edges = set(world.G.nodes()), {world._edge_key(*e) for e in world.G.edges()}
    # Empty one node, its tokens given to a neighbour, so that the world's total stays.
    v = min(nodes)
    u = min(world.G.neighbors(v))
    world.tokens[u] += world.tokens[v]
    world.tokens[v] = 0
    taken = False
    for _ in range(12):
        for frame in world.step(record_decisions=True):
            assert set(world.G.nodes()) == nodes, "a node was born or removed"
            assert {world._edge_key(*e) for e in world.G.edges()} == edges, "a link was made or lost"
            assert frame["summary"]["tokens"] == cfg.total_tokens
            if frame["phase"] == 1:
                assert not frame["decisions"]["births"] and not frame["decisions"]["gifts"]
            else:
                taken = taken or any(w["node"] == v for w in frame["decisions"]["winners"])
    assert taken, "the empty node was never taken"


# ---------------------------------------------------------------------------
# Locks and keys
# ---------------------------------------------------------------------------

def test_every_key_opens_exactly_half_of_the_locks_of_any_length():
    from itertools import product
    from GraphOfLife import opens
    strings = [""] + ["".join(p) for n in range(1, 6) for p in product("01", repeat=n)]
    for key in strings:
        assert opens(key, key), f"{key!r} does not open its own lock"
        for n in range(1, 7):
            locks = ["".join(p) for p in product("01", repeat=n)]
            if len(key) <= n:
                assert sum(opens(key, lock) for lock in locks) == 2 ** (n - 1), (key, n)
    # A string padded with zeros is the same point on the circle.
    assert all(opens(k, "10") == opens(k, "1000") for k in strings)
    # 0 against 0 opens; a half against 0 is the opposite point either way; a quarter ahead opens.
    assert opens("", "") and not opens("", "1") and not opens("1", "") and opens("01", "") and not opens("", "01")


def test_a_stake_whose_key_does_not_open_the_lock_stays_at_home():
    world = new_world(small(seed=53, locks=True))
    # Every agent's lock the point a half, every key the point 0: no key opens another's lock.
    for u in world.G.nodes():
        world.lock_of[world.brains[u].brain_id] = "1"
    before = dict(world.tokens)
    game = world.blotto_phase(record_decisions=True)["decisions"]
    assert game["allocations"], "nobody staked"
    for record in game["allocations"]:
        assert all(a == 0 for a in record["alloc"][1:]), f"{record['agent']} staked on another's node"
        assert record["alloc"][0] == before[record["agent"]]
    assert all(w["winner"] == w["node"] for w in game["winners"]), "a node changed hands"


def test_the_brain_sees_which_keys_open_which_locks():
    world = new_world(small(seed=59, locks=True))
    u = min(world.G.nodes())
    v, w = sorted(world.G.neighbors(u))[:2]
    for node, lock, key in ((u, "1", "0"), (v, "0", "11"), (w, "01", "0")):
        world.lock_of[world.brains[node].brain_id] = lock
        world.key_of[world.brains[node].brain_id] = key
    # u's key 0 opens v's lock 0, not w's 01 (a quarter ahead of it); v's key 11 (three
    # quarters) opens u's lock 1 (a half), w's key 0 is opposite it and does not.
    assert [world._opens(u, x) for x in (u, v, w)] == [True, True, False]
    assert [world._opens(x, u) for x in (v, w)] == [True, False]
    rows = world.cfg.input_layout()
    assert "key_opens_it" in rows and "its_key_opens_me" in rows
    assert "key_opens_it" not in small(seed=59).input_layout()
    # What the brain is shown is what decides the stake.
    seen = []
    real = world._inputs
    def spy(observer, candidates, *rest):
        X = real(observer, candidates, *rest)
        if observer == u:
            r = {name: start for name, (start, _, _) in rows.items()}
            seen.append((X[r["key_opens_it"]].tolist(), [float(world._opens(u, x)) for x in candidates],
                         X[r["its_key_opens_me"]].tolist(), [float(world._opens(x, u)) for x in candidates]))
        return X
    world._inputs = spy
    world.blotto_phase(record_decisions=False)
    assert seen, "u was never asked"
    for shown_mine, mine, shown_theirs, theirs in seen:
        assert shown_mine == mine and shown_theirs == theirs


def test_a_new_genotype_changes_its_lock_or_its_key_by_one_edit():
    world = new_world(small(seed=61, locks=True))
    world.lock_of[1], world.key_of[1] = "0110", "1"
    seen = set()
    for new in range(1000, 1600):
        world._retag(1, new, edit=True)
        lock, key = world.lock_of.get(new, ""), world.key_of.get(new, "")
        assert (lock == "0110") != (key == "1"), "both or neither changed"
        old, now = ("0110", lock) if lock != "0110" else ("1", key)
        if len(now) == len(old):
            assert sum(a != b for a, b in zip(old, now)) == 1, (old, now)
            seen.add("flip")
        else:
            assert now == old[:-1] or now[:-1] == old, (old, now)
            seen.add("drop" if len(now) < len(old) else "add")
    assert seen == {"flip", "add", "drop"}
    world._retag(1, 2000, edit=False)
    assert (world.lock_of[2000], world.key_of[2000]) == ("0110", "1")


# ---------------------------------------------------------------------------
# Lines of descent, counted as the world plays (record_lines)
# ---------------------------------------------------------------------------

def _lines_world(**rule):
    return new_world(small(seed=47, record_lines=True, **rule))


def test_counting_lines_changes_nothing_in_the_world():
    for rule in ({}, dict(mix_at_birth=True), dict(islands=True), dict(network="fixed", prune_after="never")):
        plain, counted = new_world(small(seed=47, **rule)), _lines_world(**rule)
        assert _recorded(plain, 4) == _recorded(counted, 4), f"{rule}: counting the lines changed the world"
        assert counted.lines and not plain.lines


def test_every_copy_is_counted_and_rules_never_change():
    import gol_strategies as S
    world = _lines_world()
    names = list(S.GRAMMAR)
    for k, u in enumerate(sorted(world.brains)):
        world.brains[u] = S.brain_for(world.cfg, names[k % len(names)])
    copies = 0
    for _ in range(6):
        for frame in world.step(record_decisions=True):
            d = frame["decisions"]
            alive = set(frame["ids"])                    # a copy counts if it lives through its phase
            copies += sum(b["child"] in alive for b in d.get("births", [])) + sum(
                w["winner"] != w["node"] and w["node"] in alive for w in d.get("winners", []))
    births, conquests, changes, mixes = (sum(c[k] for c in world.lines.values()) for k in range(4))
    assert changes == 0 and mixes == 0, "a rule written by hand never changes"
    whole = dict(zip(("copies", "copies_changed", "brain_games", "brain_games_changed", "agent_iterations"),
                     world.line_whole))
    assert whole["copies"] == copies and whole["copies_changed"] == 0 and whole["brain_games_changed"] == 0
    assert births + conquests > 0


def test_where_every_copy_changes_a_line_changes_at_every_copy():
    world = _lines_world(mutate_on_replication=True, mutation_probability=1.0)
    for _ in range(6):
        world.step(record_decisions=False)
    for u, c in world.lines.items():
        births, conquests, changes = c[0], c[1], c[2]
        assert changes == births + conquests, f"agent {u}: {c}"
    copies, changed = world.line_whole[0], world.line_whole[1]
    assert copies and changed == copies


def test_lines_are_kept_and_marked():
    world = _lines_world()
    _recorded(world, 3)
    world.mark_lines()
    assert all(c[:4] == c[4:] for c in world.lines.values())
    _recorded(world, 2)
    blob = {k: v.copy() for k, v in world.to_checkpoint().items()}
    restored = GraphOfLife.from_checkpoint(blob, world.cfg)
    assert restored.lines == world.lines and restored.line_whole == world.line_whole
    _recorded(world, 2), _recorded(restored, 2)
    assert restored.lines == world.lines and restored.line_whole == world.line_whole


if __name__ == "__main__":
    sys.exit(runner.main(globals()))

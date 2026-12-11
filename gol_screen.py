#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The screen of random worlds: every world's settings drawn at random (the
author's plan of 2026-10-22).

A screen is a plan of its own kind (gol_plan.py expands it): rounds of worlds,
each world's settings drawn here, every one played by the lab like any other
run and judged for health afterwards (research/screen/judge.py). Values that
make every world unhealthy are forced off in the next round's plan.

How a setting is drawn:

  switch    on in half the worlds (the rules' on/off switches, and the choices
            between two options)
  third     on in one world of three
  choice    each of its options equally often
  number    its default in three worlds of four, otherwise one of a few levels
  zero      0 in one world of ten, otherwise one of a few levels (the size of
            a message and the number of noise inputs)
  fixed     always its second value, where it applies (B1's value, first, is
            what it keeps where it does not)
  rare      its second value in one world of ten
  level     one of its levels, never its first value, where it applies (the
            first is what it keeps where it does not)

A setting may need more than one thing of the others (a list of needs), or one
of several values of another (a tuple). The switches of a world of islands are
drawn as settings of their own, `islands.births` and so on, and come back as
the table `islands` (true where none differs from its first value).

A setting that can matter only beside another is drawn only there and keeps its
default elsewhere: buying life only with old age, the mate's kind only with
mixing, a search's steering and consent only with a search, messages before the
game and the pooled self-message only with messages; in the second sampler also
coalitions only in the largest-stake game, a paying mate only with mixing, and
where upkeep goes only with upkeep. Two draws never make the same world under
two names.

The first sampler drew round 1 and round 2 (Experiments 38 and 39). The second
draws what the author chose on 24 October 2026, setting by setting
(research/screen/walkthrough.md): brains of three to five tanh layers, the new
costs of links, the lottery, the local estate, and no old age, home advantage
or share kept at home.

Every value is drawn from a hash of the sampler's version, the round's seed, the
world and the setting, not from one random stream: adding worlds to a round, or
drawing a refused combination again, changes no other world. A draw the engine
refuses is drawn again with the next attempt number. The settings come back as
what differs from B1, whose rules are every mechanic's default, as plain Python
values of B1's own types.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from gol_config import SimConfig

#: What a screen plan may say. `skip` names worlds of the draw that are never played (each other world
#: keeps its number, seed and name); `fixed` gives settings every world of the screen takes beside its draw.
#: `tokens` is a number, or {"from": a, "to": b}: each world then draws its own, in whole thousands.
#: `in_turn` plays the worlds in the order of the draw, as many at once as `workers` says, so that the
#: worlds finished at any time are the first of the draw: an open round, read whenever it is read.
#: `settle` ({"after": n, "audit": k}) lets a world end itself from iteration n on, once it has settled
#: (gol_settle.py), except every k-th world, which plays to the end to check the rule.
SCREEN_PLAN = ("sampler", "seed", "worlds", "tokens", "iterations", "forced", "budget_hours", "record",
               "references", "workers", "skip", "fixed", "readout", "in_turn", "settle")
#: A world's own size, when a screen draws it, is a whole number of these.
TOKEN_STEP = 1000
#: Each round's worlds have seeds 1000·seed + i; its reference worlds 1000·seed + 900 + j.
SEED_STRIDE = 1000
REFERENCE_OFFSET = 900
MAX_WORLDS = REFERENCE_OFFSET - 1
ATTEMPTS = 64

# A setting is (name, kind, values, needs): for a switch, (off, on); for a choice, its options;
# for a number, (default, *levels); for a zero, its levels besides 0. `needs` names what must hold
# of the world's other settings for it to be drawn at all.
Setting = Tuple[str, str, Tuple[Any, ...], Optional[Tuple[str, Any]]]

SPACES: Dict[int, List[Setting]] = {
    1: [
        # What a brain hears and is, first: messages decide whether two settings below apply.
        ("message_amount", "zero", (4, 8, 16, 30), None),
        ("random_input_amount", "zero", (2, 5, 10), None),
        ("message_prepass", "switch", (False, True), ("messages", True)),
        ("self_message", "switch", ("own", "largest"), ("messages", True)),
        ("hidden_layers", "number", ([16], [8], [32], [16, 16]), None),
        ("mutation_probability", "number", (0.2, 0.1, 0.4, 0.8), None),
        ("mutation_noise_std", "number", (0.2, 0.1, 0.4), None),
        ("mutation_sparsity", "number", (0.1, 0.05, 0.3), None),
        # The rules' switches.
        ("allow_revolutions", "switch", (False, True), None),
        ("allow_handover", "switch", (False, True), None),
        ("allow_gifting", "switch", (False, True), None),
        ("mutate_on_replication", "switch", (False, True), None),
        ("mend_on_death", "switch", (False, True), None),
        ("mix_at_birth", "switch", (False, True), None),
        ("mix_mates", "switch", ("any", "parents"), ("mix_at_birth", True)),
        ("child_floor", "switch", ("fixed", "neighbours"), None),
        ("inactive_window", "switch", ("phase", "iteration"), None),
        # The rules' choices.
        ("redistribution", "choice", ("uniform", "by_tokens", "poorest", "newborns", "parents", "children"), None),
        ("prune_after", "choice", ("blotto", "reproduction", "both"), None),
        ("link_search", "choice", ("off", "jump", "walk", "reach"), None),
        ("link_steering", "switch", ("random", "looking"), ("link_search", True)),
        ("link_consent", "switch", ("mutual", "forced"), ("link_search", True)),
        # The rules' numbers.
        ("incumbency", "number", (1.0, 1.25, 1.5, 2.0), None),
        ("keep_home", "number", (0.0, 0.1, 0.3, 0.5), None),
        ("max_age", "number", (0, 50, 100, 200), None),
        ("buy_life", "switch", (False, True), ("max_age", True)),
        ("min_child", "number", (1, 5, 10, 20), None),
        ("valence", "number", (0, 4, 8, 16), None),
        ("birth_links", "number", (0, 1, 2, 4), None),
        ("prune_needs", "number", (0, 1, 2, 3), None),
    ],
    # The author's walkthrough of 2026-10-24, setting by setting. What it leaves
    # out keeps B1's value: no old age, no home advantage, nothing kept at home,
    # a child of one token or more and no neighbours' floor, no links given at
    # birth, every unused link lapsing after the game, judged on that game.
    2: [
        ("message_amount", "zero", (4, 8, 16, 30), None),
        ("random_input_amount", "zero", (2, 5, 10), None),
        ("message_prepass", "switch", (False, True), ("messages", True)),
        ("self_message", "switch", ("own", "largest"), ("messages", True)),
        # Three to five hidden layers of one width, on a curve that passes a change on.
        ("hidden_activation", "fixed", ("sigmoid", "tanh"), None),
        ("hidden_layers", "choice", tuple([width] * depth for depth in (3, 4, 5)
                                          for width in (16, 32, 50)), None),
        ("mutation_probability", "number", (0.2, 0.1, 0.4, 0.8), None),
        ("mutation_noise_std", "number", (0.2, 0.1, 0.4), None),
        ("mutation_sparsity", "number", (0.1, 0.05, 0.3), None),
        # One founder per 100 tokens (B1's 0), or per 200, or per 50, at 30,000 tokens.
        ("n_nodes", "choice", (0, 150, 600), None),
        ("contest", "switch", ("largest", "lottery"), None),
        ("allow_revolutions", "switch", (False, True), ("contest", "largest")),
        ("allow_handover", "switch", (False, True), None),
        ("allow_gifting", "switch", (False, True), None),
        ("mutate_on_replication", "switch", (False, True), None),
        ("mend_on_death", "switch", (False, True), None),
        ("mix_at_birth", "third", (False, True), None),
        ("mix_mates", "fixed", ("any", "parents"), ("mix_at_birth", True)),
        ("mate_pays", "switch", (False, True), ("mix_at_birth", True)),
        ("redistribution", "choice", ("uniform", "poorest", "newborns", "parents", "children", "local"), None),
        ("link_search", "choice", ("off", "jump", "walk", "reach"), None),
        ("link_steering", "switch", ("random", "looking"), ("link_search", True)),
        ("link_consent", "switch", ("mutual", "forced"), ("link_search", True)),
        ("valence", "number", (0, 2, 4, 8, 16), None),
        ("link_token", "switch", (False, True), None),
        ("link_upkeep", "choice", ("off", "paid_or_used", "paid_only"), None),
        ("upkeep_to", "switch", ("end", "estate"), ("link_upkeep", True)),
    ],
}
# The fourth sampler (the plan of 10 December 2026, Track E) draws every setting the engine has, but
# those the author's walkthrough of 24 October 2026 left at B1's value (old age, home advantage, the share
# kept at home, the child's least share and the neighbours' floor, links given at birth and the links a prune
# needs, when a link is judged), a control (random decisions), the pilots' prototype (its rules are settings
# now), and the open economy (Experiment 82: every open world became dust, and how many tokens come in is a
# number no rule gives). It keeps round 3's rules: a link kept by payment holds a token, and an unused link
# lapses after the game; without the game after the reproduction, and on a fixed network never. Settings
# added after round 4 was drawn (locks, 12 December 2026) are not drawn either: drawing them would change
# the round's worlds still to come.
SPACE_4: List[Setting] = [
    # The kind of world first: much below applies only where there is a game, or a network that changes.
    ("n_nodes", "choice", (0, 50, 200), None),
    ("game", "rare", (True, False), None),
    ("network", "rare", ("free", "fixed"), ("game", True)),
    ("islands", "rare", (False, True), [("game", True), ("network", "free")]),
    *((f"islands.{switch}", "choice", options, ("islands", True))
      for switch, options in __import__("gol_config").ISLAND_SWITCHES.items()),
    # What a brain is and hears.
    ("brain_kind", "choice", ("float16", "float", "binary"), None),
    ("hidden_activation", "fixed", ("sigmoid", "tanh"), ("brain_kind", ("float16", "float"))),
    ("hidden_layers", "choice", tuple([width] * depth for depth in (1, 3, 5) for width in (4, 16, 50)), None),
    ("message_amount", "zero", (4, 8, 16, 30), None),
    ("random_input_amount", "zero", (2, 5, 10), None),
    ("message_prepass", "switch", (False, True), ("messages", True)),
    ("self_message", "switch", ("own", "largest"), ("messages", True)),
    ("sense_time", "switch", (False, True), None),
    ("sense_last_game", "switch", (False, True), ("game", True)),
    # How a brain changes.
    ("mutation_probability", "number", (0.2, 0.1, 0.4, 0.8), None),
    ("mutation_noise_std", "number", (0.2, 0.1, 0.4), None),
    ("mutation_sparsity", "number", (0.1, 0.05, 0.3), None),
    ("mutation_numbers", "number", (0, 1, 4, 16), None),
    ("inherited_step", "switch", (False, True), [("mutation_numbers", 0), ("brain_kind", ("float16", "float"))]),
    ("mutate_on_replication", "switch", (False, True), ("islands", False)),
    # The game.
    ("contest", "switch", ("largest", "lottery"), ("game", True)),
    ("allow_revolutions", "switch", (False, True), [("game", True), ("contest", "largest")]),
    ("revolt_tokens", "switch", ("both", "separate"), ("allow_revolutions", True)),
    ("allocation", "choice", ("full", "weakest_first", "strongest_first"), [("game", True), ("islands", False)]),
    ("wealth_guard", "choice", ("off", "heads", "limit", "level"), [("game", True), ("allocation", "full")]),
    ("pool", "choice", ("off", "genotype", "family"), [("game", True), ("allocation", "full"), ("islands", False)]),
    ("tag_rate", "level", (0.0, 0.01, 0.05, 0.2), ("pool", "family")),
    # Births, deaths and gifts.
    ("allow_handover", "switch", (False, True), None),
    ("allow_gifting", "switch", (False, True), ("network", "free")),
    ("sense_gifts", "switch", (False, True), ("allow_gifting", True)),
    ("mend_on_death", "switch", (False, True), None),
    ("mix_at_birth", "third", (False, True), ("network", "free")),
    ("mix_mates", "fixed", ("any", "parents"), ("mix_at_birth", True)),
    ("mate_pays", "switch", (False, True), ("mix_at_birth", True)),
    ("redistribution", "choice", ("uniform", "poorest", "newborns", "parents", "children", "local"), None),
    ("cull", "switch", ("largest", "off"), ("network", "free")),
    # Links.
    ("link_search", "choice", ("off", "jump", "walk", "reach"), ("network", "free")),
    ("link_steering", "switch", ("random", "looking"), ("link_search", True)),
    ("link_consent", "switch", ("mutual", "forced"), ("link_search", True)),
    ("valence", "number", (0, 2, 4, 8, 16), None),
    ("link_token", "switch", (False, True), ("network", "free")),
    ("link_upkeep", "choice", ("off", "paid_or_used", "paid_only"), ("network", "free")),
    ("upkeep_to", "switch", ("end", "estate"), ("link_upkeep", True)),
    ("link_cut", "choice", ("off", "either", "both"), ("network", "free")),
]

# The third sampler draws what the second does (the author, 2026-11-09: "draw the rules, but one of the
# rules that makes a limit for edges must be enabled"), with RULES below.
SPACES[3] = list(SPACES[2])

#: What a sampler makes true of every world once it is drawn, as (setting, value, needs). The author,
#: 2026-11-09, after two worlds of round 3 grew 10 and 28 links an agent: some rule must keep a world's links
#: in check. A link lives if tokens cross it, unless it may be kept by paying for it instead; then it holds a
#: token as well (link_token), so a world never holds more links than tokens. Payment alone was no check:
#: a new link counts as paid for its first iteration, and a world whose agents are nearly all newborns kept
#: every newborn's links that way.
RULES: Dict[int, List[Tuple[str, Any, Tuple[str, Any]]]] = {
    3: [("link_token", True, ("link_upkeep", True))],
    4: [("link_token", True, ("link_upkeep", True)),
        ("prune_after", "reproduction", ("game", False)),
        ("prune_after", "never", ("network", "fixed"))],
}
SPACES[4] = SPACE_4


#: How each sampler draws, in words, for the notebook's box of a round's worlds: what a draw
#: does, and which settings are drawn only beside another.
WORDS: Dict[int, Tuple[str, str]] = {
    1: ("an on/off switch is on in half the worlds, and a choice among several options takes each "
        "equally often; a number keeps its default in three worlds of four, and otherwise takes one of a "
        "few levels; the size of a message and the number of noise inputs are 0 in one world of ten",
        "buying life only with old age, the mate's kind only with mixing, a search's steering and consent "
        "only with a search, messages before the game and the pooled self-message only with messages"),
    2: ("an on/off switch is on in half the worlds, and a choice among several options takes each "
        "equally often, but mixing at birth is on in one world of three; a number keeps its default in "
        "three worlds of four, and otherwise takes one of a few levels; the size of a message and the "
        "number of noise inputs are 0 in one world of ten; every brain's hidden units are tanh, in three "
        "to five layers of 16, 32 or 50 units; a world has one founder per 50, 100 or 200 tokens",
        "a search's steering and consent only with a search, messages before the game and the pooled "
        "self-message only with messages, coalitions only in the largest-stake game, the mate a parent "
        "and paying only with mixing, and where upkeep goes only with upkeep"),
}
WORDS[3] = (WORDS[2][0], WORDS[2][1] + "; and a link kept by payment always holds a token, so that no world "
                                        "holds more links than tokens")
WORDS[4] = ("an on/off switch is on in half the worlds, and a choice among several options takes each "
            "equally often, but mixing at birth is on in one world of three, and a world without the game, "
            "on a fixed network or of islands is one world of ten each; a number keeps its default in three "
            "worlds of four, and otherwise takes one of a few levels; the size of a message and the number of "
            "noise inputs are 0 in one world of ten; a brain is of 16-bit or 32-bit numbers or of bits, of "
            "one, three or five hidden layers of 4, 16 or 50 units, tanh where it has numbers; a world has one "
            "founder per 50, 100 or 200 tokens at 10,000 tokens",
            "every rule of the game only with the game; links made, cut or paid for, gifts, mixing and the "
            "cull only on a network that changes; islands only with the game on such a network, and their "
            "switches only with islands; a search's steering and consent only with a search, messages before "
            "the game and the pooled self-message only with messages, coalitions only in the largest-stake "
            "game and what their tokens count for only with coalitions, a guard and pools only with stakes "
            "placed all at once, the rate of new families only with family pools, the sense of gifts only "
            "with gifts, the step a brain inherits only where a mutation is not a count of numbers and the "
            "brain is of numbers, the mate a parent and paying only with mixing, and where upkeep goes only "
            "with upkeep; a link kept by payment always holds a token, an unused link lapses after the game, "
            "after the reproduction where there is none, and never on a fixed network")


def space(version: int) -> List[Setting]:
    if version not in SPACES:
        raise ValueError(f"no sampler {version!r}: there are {', '.join(map(str, SPACES))}")
    return SPACES[version]


def values_of(setting: Setting) -> Tuple[Any, ...]:
    """Every value a setting can take, its default first."""
    name, kind, values, _ = setting
    return (0,) + tuple(values) if kind == "zero" else tuple(values)


def default_of(setting: Setting) -> Any:
    return values_of(setting)[0]


def _uniform(version: int, seed: int, world: int, attempt: int, key: str) -> float:
    digest = hashlib.sha256(f"{version}/{seed}/{world}/{attempt}/{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def _pick(setting: Setting, u: float, barred: Sequence[Any]) -> Any:
    """The value a uniform draw u gives a setting, among the values not barred."""
    name, kind, values, _ = setting
    every = values_of(setting)
    allowed = [v for v in every if v not in barred]
    if not allowed:
        raise ValueError(f"every value of {name} is forced off: a setting keeps at least one")
    if kind == "fixed":
        return allowed[-1]
    if kind == "rare" and len(allowed) == 2:
        return allowed[1] if u >= 0.9 else allowed[0]
    if kind == "level":
        rest = [v for v in allowed if v != every[0]] or allowed
        return rest[min(int(u * len(rest)), len(rest) - 1)]
    if kind == "third" and len(allowed) == 2:
        return allowed[1] if u >= 2 / 3 else allowed[0]
    if kind in ("switch", "choice", "third", "rare") or allowed[0] != every[0]:
        # Options, and a number whose default is forced off, are drawn evenly from what is left.
        return allowed[min(int(u * len(allowed)), len(allowed) - 1)]
    first = 0.75 if kind == "number" else 0.1          # the default's share: 3 in 4, or 0 in 1 of 10
    if u < first or len(allowed) == 1:
        return allowed[0]
    rest = allowed[1:]
    return rest[min(int((u - first) / (1 - first) * len(rest)), len(rest) - 1)]


def _applies(needs: Any, drawn: Dict[str, Any]) -> bool:
    if needs is None:
        return True
    if isinstance(needs, list):
        return all(_applies(one, drawn) for one in needs)
    other, value = needs
    if isinstance(value, tuple):
        return drawn[other] in value
    if other == "messages":
        return drawn["message_amount"] > 0
    if other == "max_age":
        return drawn["max_age"] > 0
    if other == "link_search":
        return drawn["link_search"] != "off"
    if other == "link_upkeep":
        return drawn["link_upkeep"] != "off"
    return bool(drawn[other]) if value is True else drawn[other] == value


def draw(version: int, seed: int, world: int, forced: Optional[Dict[str, Sequence[Any]]] = None,
         base: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], int]:
    """
    One world's settings: what differs from `base` (B1's settings), and the attempt that gave them.
    `forced` names, for a setting, the values no longer drawn.
    """
    import gol_plan
    base = gol_plan.baseline("B1") if base is None else base
    forced = forced or {}
    names = {s[0] for s in space(version)}
    unknown = sorted(set(forced) - names)
    if unknown:
        raise ValueError(f"forced names {', '.join(unknown)}, which the sampler does not draw")
    for attempt in range(ATTEMPTS):
        drawn: Dict[str, Any] = {}
        for setting in space(version):
            name, kind, values, needs = setting
            if _applies(needs, drawn):
                drawn[name] = _pick(setting, _uniform(version, seed, world, attempt, name), forced.get(name, ()))
            else:
                drawn[name] = default_of(setting)
        if drawn["message_amount"] == 0:
            # No messages: nothing to say before the game, and a talk-only look would cost for nothing.
            drawn["message_prepass"] = False
        for name, value, needs in RULES.get(version, []):
            if _applies(needs, drawn):
                drawn[name] = value
        _table_of_islands(drawn)
        changed = {k: (list(v) if isinstance(v, list) else v) for k, v in drawn.items() if base.get(k) != v}
        try:
            SimConfig.from_dict({**base, **changed, "seed": 1}, stored=False)
        except ValueError:
            continue
        return changed, attempt
    raise ValueError(f"no world {world} of sampler {version}, seed {seed}, after {ATTEMPTS} attempts")


def _table_of_islands(drawn: Dict[str, Any]) -> None:
    """The switches of islands drawn one by one (`islands.births`, ...) become the table `islands`."""
    from gol_config import ISLAND_SWITCHES
    switches = {name.split(".", 1)[1]: drawn.pop(name) for name in list(drawn) if name.startswith("islands.")}
    if drawn.get("islands") is True:
        table = {k: v for k, v in switches.items() if v != ISLAND_SWITCHES[k][0]}
        drawn["islands"] = table or True


def value_in(config: Dict[str, Any], name: str) -> Any:
    """A drawn setting's value in a world's settings, a switch of islands (`islands.births`) included."""
    if name.startswith("islands."):
        from gol_config import ISLAND_SWITCHES
        switch, table = name.split(".", 1)[1], config.get("islands")
        return table.get(switch, ISLAND_SWITCHES[switch][0]) if isinstance(table, dict) \
            else ISLAND_SWITCHES[switch][0]
    return config[name]


def check(screen: Dict[str, Any]) -> None:
    """Refuse a screen plan that says too little, or what no screen reads."""
    unknown = sorted(set(screen) - set(SCREEN_PLAN))
    missing = [k for k in ("sampler", "seed", "worlds", "tokens", "iterations") if k not in screen]
    if unknown or missing:
        raise ValueError("a screen says " + ", ".join(SCREEN_PLAN)
                         + (f"; {', '.join(missing)} missing" if missing else "")
                         + (f"; {', '.join(unknown)} is not something it reads" if unknown else ""))
    if not 1 <= int(screen["worlds"]) <= MAX_WORLDS:
        raise ValueError(f"a screen plays 1 to {MAX_WORLDS} worlds, not {screen['worlds']}")
    drawn = {setting[0] for setting in space(int(screen["sampler"]))}
    skip = screen.get("skip") or []
    if not all(isinstance(i, int) and not isinstance(i, bool) and 1 <= i <= int(screen["worlds"]) for i in skip) \
            or len(set(skip)) != len(skip):
        raise ValueError(f"skip names worlds of the draw, each once, from 1 to {screen['worlds']}, not {skip!r}")
    fixed = screen.get("fixed") or {}
    if not isinstance(fixed, dict) or set(fixed) & drawn:
        raise ValueError("fixed gives settings the draw does not, and the draw draws "
                         + ", ".join(sorted(set(fixed) & drawn)) if isinstance(fixed, dict)
                         else f"fixed is a set of settings, not {fixed!r}")
    for name, refs in (screen.get("references") or {}).items():
        if not 0 <= int(refs) <= SEED_STRIDE - REFERENCE_OFFSET - 1:
            raise ValueError(f"a screen plays 0 to {SEED_STRIDE - REFERENCE_OFFSET - 1} worlds of {name}")
    tokens = screen["tokens"]
    if isinstance(tokens, dict):
        low, high = tokens.get("from"), tokens.get("to")
        if set(tokens) != {"from", "to"} or not all(isinstance(t, int) and not isinstance(t, bool)
                                                     for t in (low, high)) \
                or not TOKEN_STEP <= low <= high or low % TOKEN_STEP or high % TOKEN_STEP:
            raise ValueError(f"tokens is a number, or from and to, whole thousands, the first no more than the "
                             f"second; not {tokens!r}")
        if screen.get("references"):
            raise ValueError("a screen whose worlds draw their size plays no reference worlds: "
                             "they would need a size of their own")
    if screen.get("in_turn") not in (None, True, False):
        raise ValueError(f"in_turn is true or false, not {screen['in_turn']!r}")
    if screen.get("in_turn") and not screen.get("workers"):
        raise ValueError("a screen played in turn says how many of its worlds play at once (workers)")
    settle = screen.get("settle")
    if settle is not None:
        record = screen.get("record") or {}
        every = int(record.get("archive_every", 0))
        if not isinstance(settle, dict) or set(settle) - {"after", "audit"} or "after" not in settle \
                or not isinstance(settle["after"], int) or not isinstance(settle.get("audit", 0), int) \
                or settle.get("audit", 0) < 0:
            raise ValueError(f"settle says after (an iteration) and, if it likes, audit (every how many "
                             f"worlds plays to the end); not {settle!r}")
        if not record.get("lines") or not every or settle["after"] % every or settle["after"] < 2 * every:
            raise ValueError("a world settles by its counted lines between kept worlds: settle needs "
                             "record.lines, and settle.after a multiple of record.archive_every, at least two")


def draws(screen: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every world of a screen: its number, seed, settings (what differs from B1) and attempt."""
    check(screen)
    version, seed = int(screen["sampler"]), int(screen["seed"])
    skip, fixed = set(screen.get("skip") or []), dict(screen.get("fixed") or {})
    out = []
    for i in range(1, int(screen["worlds"]) + 1):
        if i in skip:
            continue
        changed, attempt = draw(version, seed, i, screen.get("forced"))
        out.append({"world": i, "seed": SEED_STRIDE * seed + i, "set": {**changed, **fixed}, "attempt": attempt,
                    "tokens": tokens_of(screen, i)})
    return out


def tokens_of(screen: Dict[str, Any], world: int) -> int:
    """
    A world's tokens: the screen's, or, where it gives a range, the world's own, in whole thousands from
    the first to the last, each as likely, from a hash of its own (the settings' draw is not touched).
    """
    tokens = screen["tokens"]
    if not isinstance(tokens, dict):
        return int(tokens)
    low, high = tokens["from"], tokens["to"]
    steps = (high - low) // TOKEN_STEP + 1
    u = _uniform(int(screen["sampler"]), int(screen["seed"]), world, 0, "total_tokens")
    return low + min(int(u * steps), steps - 1) * TOKEN_STEP


def settles(screen: Dict[str, Any], world: int) -> Optional[Dict[str, int]]:
    """When a world of the screen may end itself once settled ({"after", "every"}), or None: never, or
    a world of the audit, which plays to the end to check the rule."""
    settle = screen.get("settle")
    if not settle:
        return None
    audit = int(settle.get("audit", 0))
    if audit and world % audit == 0:
        return None
    return {"after": int(settle["after"]), "every": int(screen["record"]["archive_every"])}


def references(screen: Dict[str, Any]) -> List[Tuple[str, int]]:
    """The reference worlds a round plays beside its draws: (baseline, seed)."""
    seed = int(screen["seed"])
    return [(name, SEED_STRIDE * seed + REFERENCE_OFFSET + j)
            for name, n in sorted((screen.get("references") or {}).items()) for j in range(1, int(n) + 1)]


def full(changed: Dict[str, Any], version: int = 1, base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A world's value of every drawn setting, B1's where the draw left it out."""
    import gol_plan
    base = gol_plan.baseline("B1") if base is None else base
    world = {**base, **changed}
    return {name: value_in(world, name) for name, *_ in space(version)}

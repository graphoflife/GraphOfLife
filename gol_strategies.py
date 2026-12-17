#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Strategies written by hand, as brains a world can carry (Chapters 51 and 94).

A strategy reads exactly what a brain reads — the input rows, one column per
candidate, the agent's own first — and writes exactly what a brain writes: the
output rows the engine turns into a child, its links, the stakes and the
messages. So it plugs into a world where a brain does, spreads as a brain does,
into a child and into a node its owner takes, and can do nothing an evolved
brain could not.

There are three kinds:

  rules     a policy in Python: `turtle`, `raider`, `lone`, `factory`, what
            Chapter 51 planted; `crew`, the raider of a crowd (Chapter 102);
            and `breeding-turtle` and `breeding-raider`, which have a child as
            the world's own agents can (Chapter 103). A raid reads the world's
            home share and holder's bonus (keep_home, incumbency), so a rule
            plays each world by its own rules (Chapter 104)
  weights   a brain of the world's own shape whose weights were set by hand:
            `raider-weights`, Chapter 94's raider, 12 of B2's 16 units

  masks     one evolved brain, frozen, with one of its decisions written over
            by hand: `home-hoarder` stakes everything on its own node and
            `moving-hoarder` everything on its poorest neighbour's node;
            `home-spreader` and `moving-spreader` do the same until they hold
            more than all their neighbours together, and then stake on every
            neighbour's node at once. The child, the links, the coalition's
            share and the messages stay
            the brain's own. So a mask plays as the resident it was made from
            would after the one change, and its neighbours hear what they heard

and `resident`, a frozen copy of one evolved brain, the control.

Teammates know each other by what they write: the first four numbers of every
message a strategy sends are a fixed signature, and the fifth carries a number
it wants its teammates to know. Where messages are shorter than the signature,
teammates are told by the world's own sense of a side (`same_side`, under
pooled stakes), or not at all. Every copy of a strategy carries the
strategy's own brain id (STRATEGY_IDS), so a patch can be counted wherever its
copies go. None of them ever mutates, and a strategy breeds true: a child of
one is the same strategy, whatever its mate. A resident's child by a mate
that is a strategy mixes with it unit by unit, as with any mate; a rule has no
units, so a resident's child by a rule is its parent's brain again. A world
carrying a rule is checkpointed with zeros for the rule's weights, and the
rule is rebuilt from its brain id (`from_kept`). Under agent islands a
strategy is given a whole island at a time, as an island's nodes share one
brain.

Every rule answers every decision the world asks for (`Writer`): what it does
not say it does not do.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Callable, Dict, List, Optional

import numpy as np

#: Brain ids at or above this belong to a strategy; each strategy has its own.
STRATEGY_BASE = 1_900_000_000
SIGNATURE = np.array([0.9, -0.9, 0.9, -0.9])
SIGN = 4                            # message numbers taken by the signature
CAP = 19                            # distances are sent as d / 20, d at most this
EPS = 0.02                          # how near the signature a teammate's message must be


def atanh(v):
    return np.arctanh(np.clip(v, -0.999, 0.999))


class View:
    """What one look shows a strategy, read off the input rows."""

    def __init__(self, cfg, X):
        lay = cfg.input_layout()
        row = lambda name: X[lay[name][0]:lay[name][1], :]
        self.n = X.shape[1]
        self.me_tokens = float(np.expm1(row("own_tokens")[0, 0]))
        self.tokens = np.expm1(row("its_tokens")[0, :])
        self.is_self = row("self")[0, :] > 0.5
        heard = row("message_from_it")            # what each candidate wrote to me
        # Teammates are told by the signature where messages are long enough to carry it, else by the
        # world's own sense of a side (`same_side`, under pooled stakes), else not at all.
        if heard.shape[0] >= SIGN:
            self.mate = np.all(np.abs(heard[:SIGN, :] - SIGNATURE[:, None]) < EPS, axis=0) & ~self.is_self
        elif "same_side" in lay:
            self.mate = (row("same_side")[0, :] > 0.5) & ~self.is_self
        else:
            self.mate = np.zeros(self.n, bool)
        self.word = np.round(heard[SIGN, :] * 20) if heard.shape[0] > SIGN else np.zeros(self.n)
        self.enemy = ~self.mate & ~self.is_self
        # The last game, where the world remembers it (sense_last_game): what each candidate staked on my
        # node and I on its (my own column: what I kept at home), whether it took my node or I its, and
        # what I held before that game.
        self.remembers = "its_stake_on_me" in lay
        if self.remembers:
            self.hit_me = np.expm1(row("its_stake_on_me")[0, :])
            self.hit_it = np.expm1(row("my_stake_on_it")[0, :])
            self.took_me = row("it_took_me")[0, :] > 0.5
            self.i_took = row("i_took_it")[0, :] > 0.5
            self.before = float(np.expm1(row("own_tokens_before")[0, 0]))


class Writer:
    """
    Builds the output rows from plain decisions. Every head the world has is
    answered, so nothing a rule leaves unsaid falls to a coin: no child, no
    links, no revolt, nothing handed over or given, no search, no stranger
    accepted, every link kept where links cost upkeep, none cut. A rule then
    says what it does differently.
    """

    def __init__(self, cfg, n):
        from GraphOfLife import build_heads
        self.h = build_heads(cfg)
        self.cfg = cfg
        self.Y = np.zeros((cfg.n_outputs(), n))
        self.child(0.0)
        self.no_links()
        self.revolt(0.0)
        self.hand_over([])
        self.give(0.0, [])
        self.seek(0.0)
        self.accept(False)
        self.keep_links()
        self.cut([])
        self.say(0)

    def _share(self, head: str, share: float) -> None:
        if head in self.h:
            r = self.h[head]
            self.Y[r.start, :], self.Y[r.start + 1, :] = share, 1.0 - share

    def _yes_at(self, head: str, cols, mode: Optional[str] = None) -> None:
        """Yes for these columns and no for the rest, decided rather than drawn."""
        if head not in self.h:
            return
        r = self.h[head]
        self.Y[r.start, :], self.Y[r.start + 1, :] = 0.0, 1.0
        self.Y[r.start, cols], self.Y[r.start + 1, cols] = 1.0, 0.0
        if mode is not None:
            m = self.h[mode]
            self.Y[m.start, :], self.Y[m.start + 1, :] = 0.0, 1.0
    def child(self, share: float) -> None:
        """Give this share of my tokens to a child (0: none)."""
        s = self.h["REPRO_FRACTION"]
        self.Y[s.start, :], self.Y[s.start + 1, :] = share, 1.0 - share

    def no_links(self) -> None:
        L, M = self.h["LINK"], self.h["LINK_MODE"]
        self.Y[L.start, :], self.Y[L.start + 1, :] = 0.0, 1.0
        self.Y[M.start, :], self.Y[M.start + 1, :] = 0.0, 1.0     # decide, do not draw

    def link(self, cols) -> None:
        """Join a newborn to these candidates."""
        L = self.h["LINK"]
        self.Y[L.start, cols], self.Y[L.start + 1, cols] = 1.0, 0.0

    def stake(self, amounts) -> None:
        """Spread the staked tokens in proportion to `amounts` (all zero: everything at home)."""
        a = np.maximum(0.0, np.asarray(amounts, dtype=float))
        if a.sum() <= 0:
            a = np.zeros(len(a))
            a[0] = 1.0
        self.Y[self.h["BLOTTO"], :] = a
        m = self.h["BLOTTO_MODE"]
        self.Y[m.start, :], self.Y[m.start + 1, :] = 1.0, 0.0        # spread, as given

    def revolt(self, share: float) -> None:
        self._share("REV_FRACTION", share)

    def hand_over(self, cols) -> None:
        """Hand the links to these candidates to my newborn (allow_handover)."""
        self._yes_at("HANDOVER", cols, "HANDOVER_MODE")

    def give(self, share: float, cols) -> None:
        """Give this share of what reproduction left me, evenly, to these candidates (allow_gifting)."""
        self._share("GIFT_FRACTION", share)
        self._yes_at("GIFT", cols, "GIFT_MODE")

    def seek(self, share: float) -> None:
        """Spend this share of what reproduction left me searching for strangers (link_search)."""
        self._share("SEEK", share)

    def accept(self, yes: bool) -> None:
        """Say yes, or no, to a link with any stranger (link_search); decided, as LINK_MODE is."""
        self._yes_at("ACCEPT", slice(None) if yes else [])

    def keep_links(self, cols=slice(None)) -> None:
        """Pay to keep the links to these candidates, by default all (link_upkeep)."""
        self._yes_at("UPKEEP", cols)

    def cut(self, cols) -> None:
        """Cut the links to these candidates (link_cut)."""
        self._yes_at("CUT", cols)

    def say(self, word: float) -> None:
        """The signature and a word, as far as the world's messages hold them; nothing where they cannot."""
        start = self.h["MESSAGE_START"]
        m = self.cfg.message_amount
        vec = np.zeros(m)
        if m >= SIGN:
            vec[:SIGN] = SIGNATURE
        if m > SIGN:
            vec[SIGN] = min(word, CAP) / 20.0
        self.Y[start:start + m, :] = atanh(vec)[:, None]


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

def turtle(cfg, X):
    """Everything at home; a child of a third when rich; the child joined to its parent alone."""
    v, w = View(cfg, X), Writer(cfg, X.shape[1])
    w.stake(np.eye(v.n)[0])
    if v.me_tokens >= 30:
        w.child(1 / 3)
    return w.Y


def _takes(cfg, mine: float, theirs: float) -> bool:
    """
    Whether all an agent may stake outweighs everything a neighbour holds, as the
    world's own rules weigh them: what keep_home leaves free to stake against the
    neighbour's stake at home counted `incumbency` times (in B2, 70% against one and a
    half times; in B1, everything against once).
    """
    return (1.0 - cfg.keep_home) * mine > cfg.incumbency * theirs


def _raid(cfg, v: View, w: Writer) -> None:
    """All on the weakest stranger next door if that can take it, else everything at home."""
    target = None
    if v.enemy.any():
        j = int(np.argmin(np.where(v.enemy, v.tokens, np.inf)))
        if _takes(cfg, v.me_tokens, v.tokens[j]):
            target = j
    w.stake(np.eye(v.n)[target if target is not None else 0])


def _breed(cfg, v: View, w: Writer) -> bool:
    """A child of the least the world allows (min_child) whenever the agent holds more; True if it asks."""
    least, held = max(1, int(cfg.min_child)), int(round(v.me_tokens))
    if held <= least:
        return False
    w.child((least + 0.5) / held)                  # the engine floors it to exactly `least`
    return True


def raider(cfg, X):
    """All on the weakest stranger next door if that can take it, else everything at home."""
    v, w = View(cfg, X), Writer(cfg, X.shape[1])
    _raid(cfg, v, w)
    if v.me_tokens >= 30:
        w.child(1 / 3)
        w.link(np.flatnonzero(v.mate | v.is_self))
    return w.Y


def lone(cfg, X):
    """The raider without a team: no password, every neighbour a stranger, children joined to nobody chosen."""
    v, w = View(cfg, X), Writer(cfg, X.shape[1])
    w.Y[w.h["MESSAGE_START"]:w.h["MESSAGE_START"] + cfg.message_amount, :] = 0.0
    others = ~v.is_self
    target = None
    if others.any():
        j = int(np.argmin(np.where(others, v.tokens, np.inf)))
        if _takes(cfg, v.me_tokens, v.tokens[j]):
            target = j
    w.stake(np.eye(v.n)[target if target is not None else 0])
    if v.me_tokens >= 30:
        w.child(1 / 3)
    return w.Y


def factory(cfg, X):
    """
    A team with a pipeline. Every member knows how far it is from the team's
    frontier — 0 if a stranger is next door, else one more than the nearest
    teammate says — and writes it to its teammates. The interior pumps its
    tokens downhill, towards the frontier; the frontier spends everything it can
    stake on the weakest stranger next door when that can take it, and otherwise
    holds. The interior breeds when rich, and joins its children to teammates.
    """
    v, w = View(cfg, X), Writer(cfg, X.shape[1])
    frontier = bool(v.enemy.any())
    if frontier:
        d = 0
    else:
        heard = v.word[v.mate]
        d = int(min(CAP, (heard.min() if heard.size else CAP - 1) + 1))
    w.say(d)
    amounts = np.zeros(v.n)
    if frontier:
        j = int(np.argmin(np.where(v.enemy, v.tokens, np.inf)))
        if _takes(cfg, v.me_tokens, v.tokens[j]):
            amounts[j] = 1.0
    elif v.mate.any():
        nearest = np.where(v.mate, v.word, np.inf)
        amounts[int(np.argmin(nearest))] = 1.0
    w.stake(amounts)
    if not frontier and v.me_tokens >= 30:
        w.child(1 / 3)
        w.link(np.flatnonzero(v.mate | v.is_self))
    return w.Y


def crew(cfg, X):
    """
    The raider of a crowd. A node goes to the largest single stake unless a mob of
    revolutionaries outweighs it (How a coalition takes a node), so stakes from
    several agents add up only as revolution tokens. The crew stakes all it can on
    the weakest stranger next door that is no richer than itself, every token of it
    a revolution token: raiders that border the same stranger, each seeing it as
    the weakest, become one mob without a word passing. Otherwise everything at
    home; children and their links as the raider's.
    """
    v, w = View(cfg, X), Writer(cfg, X.shape[1])
    target = None
    if v.enemy.any():
        j = int(np.argmin(np.where(v.enemy, v.tokens, np.inf)))
        if v.tokens[j] <= v.me_tokens:
            target = j
    w.stake(np.eye(v.n)[target if target is not None else 0])
    w.revolt(1.0)
    if v.me_tokens >= 30:
        w.child(1 / 3)
        w.link(np.flatnonzero(v.mate | v.is_self))
    return w.Y


def breeding_turtle(cfg, X):
    """
    The turtle, breeding as the world's own agents can (Chapter 103): everything at home,
    and a child of the least the world allows whenever it holds more. The rules above
    wait for 30 tokens before a child, which almost no agent of a late world holds
    (Chapter 102).
    """
    v, w = View(cfg, X), Writer(cfg, X.shape[1])
    w.stake(np.eye(v.n)[0])
    _breed(cfg, v, w)
    return w.Y


def breeding_raider(cfg, X):
    """The raider, breeding as the world's own agents can (Chapter 103); its children joined as the raider's."""
    v, w = View(cfg, X), Writer(cfg, X.shape[1])
    _raid(cfg, v, w)
    if _breed(cfg, v, w):
        w.link(np.flatnonzero(v.mate | v.is_self))
    return w.Y


RULES: Dict[str, Callable] = {"turtle": turtle, "raider": raider, "lone": lone, "factory": factory, "crew": crew,
                              "breeding-turtle": breeding_turtle, "breeding-raider": breeding_raider}


# ---------------------------------------------------------------------------
# A grammar of rules (the plan of 10 December 2026, Track B 2)
# ---------------------------------------------------------------------------

#: A rule of the grammar is one choice from each part. Every threshold is read from what the agent sees, its
#: own tokens against its neighbours', so a rule fits a world of any size; "strangers" are the neighbours that
#: are not teammates (every neighbour, where the world gives no way to tell a teammate).
PARTS: Dict[str, tuple] = {
    # never; a child of the least the world allows whenever it holds more; a child of half when it holds more
    # than its neighbours' median; a child of a third when it holds more than every neighbour
    "breed": ("never", "least", "half-above-median", "third-above-all"),
    # whom a newborn is joined to besides its parent: nobody else, teammates, the richer or poorer, everyone
    "links": ("parent", "kin", "richer", "poorer", "all"),
    # everything at home; on the weakest stranger it can take; on the richest stranger it can take; spread in
    # proportion to what each holds, its own node by its own tokens; at home while a stranger is richer than
    # itself, else on the weakest stranger it can take
    "stake": ("home", "weakest", "richest-takeable", "spread", "cautious"),
    # half of what reproduction left, shared among teammates or among the poorer; or nothing
    "gift": ("none", "kin", "poorer"),
    # the links to strangers, or to the richer, cut; or none
    "cut": ("none", "strangers", "richer"),
    # every staked token a revolution token, or none
    "revolt": ("never", "always"),
}
GRAMMAR_SIZE = 100
GRAMMAR_SEED = 1210

#: The ways of staking that remember the last game (Track B 4). Each needs a world with sense_last_game.
#: echo: on each stranger what it staked on my node, my own tokens at home (tit for tat, in proportion);
#: grudge: everything on the stranger that staked most on my node, else at home;
#: forgive: echo, but only on a stranger that took my node, a stake that failed forgiven;
#: stay-or-shift: where my tokens did not fall since the last game, stake as I staked then; where they fell,
#: shift: if I kept most at home, on the weakest stranger I can take, else all at home (win-stay, lose-shift);
#: bully: on the weakest stranger I can take that did not stake on my node, else at home.
MEMORY_STAKES = ("echo", "grudge", "forgive", "stay-or-shift", "bully")
MEMORY_PARTS: Dict[str, tuple] = {**PARTS, "stake": MEMORY_STAKES}
MEMORY_SEED = 1211


def grammar_name(choice: Dict[str, str]) -> str:
    return "g:" + "/".join(choice[part] for part in PARTS)


def grammar_rule(choice: Dict[str, str]) -> Callable:
    """The policy of one rule of the grammar."""
    def rule(cfg, X):
        v, w = View(cfg, X), Writer(cfg, X.shape[1])
        others = ~v.is_self
        mine = v.me_tokens
        theirs = v.tokens[others]
        richer, poorer = others & (v.tokens > mine), others & (v.tokens < mine)

        breed = choice["breed"]
        if breed == "least":
            _breed(cfg, v, w)
        elif breed == "half-above-median" and theirs.size and mine > np.median(theirs):
            w.child(0.5)
        elif breed == "third-above-all" and (not theirs.size or mine > theirs.max()):
            w.child(1 / 3)
        w.link(np.flatnonzero({"parent": np.zeros(v.n, bool), "kin": v.mate, "richer": richer,
                               "poorer": poorer, "all": others}[choice["links"]]))

        stake, amounts = choice["stake"], np.eye(v.n)[0]
        takeable = v.enemy & ((1.0 - cfg.keep_home) * mine > cfg.incumbency * v.tokens)     # _takes, at once
        if stake in MEMORY_STAKES:
            amounts = _remembered(stake, v, mine, takeable)
        elif stake == "spread":
            amounts = np.where(v.is_self, mine, v.tokens)
        elif takeable.any() and (stake in ("weakest", "richest-takeable")
                                 or (stake == "cautious" and not (v.enemy & richer).any())):
            pick = np.argmax if stake == "richest-takeable" else np.argmin
            amounts = np.eye(v.n)[int(pick(np.where(takeable, v.tokens, -np.inf if pick is np.argmax else np.inf)))]
        w.stake(amounts)
        if choice["revolt"] == "always":
            w.revolt(1.0)

        if choice["gift"] != "none":
            to = v.mate if choice["gift"] == "kin" else poorer
            if to.any():
                w.give(0.5, np.flatnonzero(to))
        if choice["cut"] != "none":
            w.cut(np.flatnonzero(v.enemy if choice["cut"] == "strangers" else richer))
        return w.Y
    return rule


def _remembered(stake: str, v: View, mine: float, takeable: np.ndarray) -> np.ndarray:
    """What a way of staking that remembers the last game stakes on each candidate (in proportion)."""
    home = v.is_self.astype(float)
    weakest = lambda among: np.eye(v.n)[int(np.argmin(np.where(among, v.tokens, np.inf)))]
    if stake in ("echo", "forgive"):
        hit = v.enemy & (v.hit_me > 0) & (v.took_me if stake == "forgive" else True)
        return np.where(v.is_self, mine, np.where(hit, v.hit_me, 0.0)) if hit.any() else home
    if stake == "grudge":
        hit = v.enemy & (v.hit_me > 0)
        return np.eye(v.n)[int(np.argmax(np.where(hit, v.hit_me, -np.inf)))] if hit.any() else home
    if stake == "stay-or-shift":
        if mine >= v.before:
            return v.hit_it if v.hit_it.sum() > 0 else home
        kept = float(v.hit_it[v.is_self].sum())
        return weakest(takeable) if kept * 2 >= v.hit_it.sum() and takeable.any() else home
    passive = takeable & (v.hit_me <= 0)                                      # bully
    return weakest(passive) if passive.any() else home


def grammar_choices(size: int = GRAMMAR_SIZE, seed: int = GRAMMAR_SEED,
                    parts: Dict[str, tuple] = PARTS) -> List[Dict[str, str]]:
    """
    `size` rules of the grammar, every choice of every part used as evenly as `size` allows: each part's
    choices repeated in turn and shuffled, the shuffles drawn again until no two rules are the same.
    """
    while True:
        rng = np.random.RandomState(seed)
        columns = {part: rng.permutation(np.tile(np.array(choices), -(-size // len(choices)))[:size])
                   for part, choices in parts.items()}
        picks = [{part: str(columns[part][i]) for part in parts} for i in range(size)]
        if len({grammar_name(c) for c in picks}) == size:
            return picks
        seed += 1


GRAMMAR: Dict[str, Callable] = {grammar_name(c): grammar_rule(c) for c in grammar_choices()}
#: A hundred rules whose way of staking remembers the last game, drawn as the grammar's were.
MEMORY: Dict[str, Callable] = {grammar_name(c): grammar_rule(c)
                               for c in grammar_choices(seed=MEMORY_SEED, parts=MEMORY_PARTS)}
RULES.update(GRAMMAR)
RULES.update(MEMORY)


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------

#: The raider's score weights: takeable, weak, password, self (see `raider_weights`).
A, D, P, Q = 40.0, 1.0, 10.0, 5.0
WALL = 10000.0                  # steepness of the password walls: 200 steps inside the band, and no
                                # remainder outside it that could tip a choice between equal targets
SHUT = 30000.0                  # what the self row takes off every password wall
TAKE = 6000.0                   # steepness of the takeable unit: 3 against 1 lies 0.003 past the margin
STEEP = 1500.0                  # steepness of the rich unit: 29 and 30 tokens lie 0.033 apart in log1p
MARGIN = 0.69                   # "can be taken": ln(1 + own) - ln(1 + its) beyond this


def raider_weights(cfg, margin: float = MARGIN):
    """
    The raider as a brain of the world's shape, one hidden layer of at least 12 units
    (Chapter 94). Unit 0 is the self row; 1-8 the password, two walls per number, which
    the self row shuts, since what an agent heard from itself is a phase old and a node
    just won or an agent just born has not spoken yet; 9 whether the candidate can be
    taken, a line just below ln 2 in log1p space, where the rule's own line is straight in
    tokens; 10 how weak the candidate is; 11 whether the agent has 30 tokens or more.

    The stake score, all-in on the highest, keeps three orders: a stranger that can be
    taken above home even when its messages match three of the password's four numbers
    (A - 3P > Q + D), home above a stranger that cannot be taken (Q > D), home above any
    teammate (Q + 4P > A + D). The child's share is the float16 just above a third, since
    the one below would give a parent of 30 tokens a child of 9, below B2's minimum.
    """
    from GraphOfLife import BRAIN_KINDS, build_heads
    if len(cfg.hidden_layers) != 1 or cfg.hidden_layers[0] < 12:
        raise ValueError("the raider's weights need one hidden layer of at least 12 units")
    if cfg.message_amount < SIGN:
        raise ValueError(f"the raider's password needs messages of at least {SIGN} numbers")
    lay = cfg.input_layout()
    heads = build_heads(cfg)
    brain = BRAIN_KINDS[cfg.brain_kind](cfg, STRATEGY_IDS["raider-weights"])
    n_in, n_hid, n_out = cfg.n_inputs(), cfg.hidden_layers[0], cfg.n_outputs()
    W1, b1 = np.zeros((n_hid, n_in)), np.zeros((n_hid, 1))
    W2, b2 = np.zeros((n_out, n_hid)), np.zeros((n_out, 1))

    self_row, own, its = lay["self"][0], lay["own_tokens"][0], lay["its_tokens"][0]
    heard = lay["message_from_it"][0]
    W1[0, self_row], b1[0] = 40.0, -20.0
    for i, s in enumerate(SIGNATURE):
        lo, hi = 1 + 2 * i, 2 + 2 * i
        W1[lo, heard + i], b1[lo] = WALL, -WALL * (s - EPS)
        W1[hi, heard + i], b1[hi] = WALL, -WALL * (s + EPS)
        W1[lo, self_row] = W1[hi, self_row] = -SHUT
    W1[9, own], W1[9, its], b1[9] = TAKE, -TAKE, -TAKE * margin
    W1[10, its], b1[10] = -1.0, 3.0
    W1[11, own], b1[11] = STEEP, -STEEP * 0.5 * (np.log1p(29) + np.log1p(30))

    blotto = heads["BLOTTO"]
    W2[blotto, 9], W2[blotto, 10], W2[blotto, 0] = A, D, Q
    for i in range(SIGN):
        W2[blotto, 1 + 2 * i], W2[blotto, 2 + 2 * i] = -P, P
    b2[heads["BLOTTO_MODE"].start + 1] = 1.0            # all-in on the best
    rf = heads["REPRO_FRACTION"]
    third = float(np.float16(1 / 3) + np.float16(2 ** -12))
    W2[rf.start, 11], W2[rf.start + 1, 11], b2[rf.start + 1] = third, -third, 1.0
    link, lmode = heads["LINK"], heads["LINK_MODE"]
    W2[link.start, 0] = 1.0
    for i in range(SIGN):
        W2[link.start, 1 + 2 * i], W2[link.start, 2 + 2 * i] = 0.25, -0.25
    b2[link.start + 1] = 0.5
    b2[lmode.start + 1] = 1.0                           # decide, do not draw
    if "REV_FRACTION" in heads:
        b2[heads["REV_FRACTION"].start + 1] = 1.0
    start = heads["MESSAGE_START"]
    b2[start:start + SIGN, 0] = atanh(SIGNATURE)

    brain.weights = [W1.astype(brain.dtype), W2.astype(brain.dtype)]
    brain.biases = [b1.astype(brain.dtype), b2.astype(brain.dtype)]
    for w in brain.weights + brain.biases:
        if not np.all(np.isfinite(w)):
            raise ValueError("a weight the brain's number format cannot hold")
    return brain


WEIGHTS: Dict[str, Callable] = {"raider-weights": raider_weights}


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------

def _stake(cfg, Y, amounts):
    """The brain's answer `Y` with its stakes written over: the tokens spread in proportion to `amounts`."""
    from GraphOfLife import build_heads
    heads = build_heads(cfg)
    Y[heads["BLOTTO"], :] = amounts
    mode = heads["BLOTTO_MODE"]
    Y[mode.start, :], Y[mode.start + 1, :] = 1.0, 0.0                # spread, as given
    return Y


def _seen(cfg, X):
    """What the agent holds, what each candidate holds, and which candidates are neighbours."""
    lay = cfg.input_layout()
    row = lambda name: X[lay[name][0], :]
    return float(np.expm1(row("own_tokens")[0])), np.expm1(row("its_tokens")), row("self") <= 0.5


def home_hoarder(cfg, X, Y):
    """Everything staked on the agent's own node."""
    return _stake(cfg, Y, np.eye(X.shape[1])[0])


def moving_hoarder(cfg, X, Y):
    """Everything staked on the node of the poorest neighbour; at home when there is none."""
    _, theirs, near = _seen(cfg, X)
    return _stake(cfg, Y, np.eye(X.shape[1])[int(np.argmin(np.where(near, theirs, np.inf))) if near.any() else 0])


def _spreader(hoard: Callable) -> Callable:
    """
    `hoard` until the agent holds more than all its neighbours together; then every token
    on the neighbours' nodes, in proportion to what each holds, so that its stake on each
    is at least what that neighbour holds. A copy that takes a node hoards again.
    """
    def mask(cfg, X, Y):
        mine, theirs, near = _seen(cfg, X)
        if near.any() and mine > theirs[near].sum():
            return _stake(cfg, Y, np.where(near, theirs, 0.0))
        return hoard(cfg, X, Y)
    return mask


MASKS: Dict[str, Callable] = {"home-hoarder": home_hoarder, "moving-hoarder": moving_hoarder,
                              "home-spreader": _spreader(home_hoarder), "moving-spreader": _spreader(moving_hoarder)}

#: Every strategy's own brain id; `resident` is the control, a frozen evolved brain. The order only
#: ever grows at its end, so a strategy keeps its id whatever is added after it.
STRATEGY_ORDER = ["resident", "turtle", "raider", "lone", "factory", "raider-weights", "crew", "breeding-turtle",
                  "breeding-raider", "home-hoarder", "moving-hoarder", "home-spreader", "moving-spreader"]
STRATEGY_ORDER += list(GRAMMAR)                       # the grammar's rules, in the order they were drawn
STRATEGY_ORDER += list(MEMORY)                        # then the rules that remember, likewise
assert set(STRATEGY_ORDER) == {"resident", *RULES, *WEIGHTS, *MASKS}, "a strategy without an id"
STRATEGY_IDS: Dict[str, int] = {name: STRATEGY_BASE + k for k, name in enumerate(STRATEGY_ORDER)}


def is_strategy(brain_id: int) -> bool:
    return brain_id >= STRATEGY_BASE


# ---------------------------------------------------------------------------
# A strategy as a brain
# ---------------------------------------------------------------------------

class StrategyBrain:
    """
    A brain that is a strategy: a rule (`policy`), a frozen brain (`frozen`), or a mask, which
    is both: the frozen brain answers and the policy writes over part of the answer. It never
    mutates and breeds true.
    """

    __slots__ = ("cfg", "brain_id", "parent_brain_id", "policy", "frozen", "weights", "biases")

    def __init__(self, cfg, brain_id: int, policy: Optional[Callable] = None, frozen: Any = None):
        self.cfg, self.brain_id, self.parent_brain_id = cfg, brain_id, -1
        self.policy, self.frozen = policy, frozen
        self.weights = frozen.weights if frozen is not None else []
        self.biases = frozen.biases if frozen is not None else []

    def forward(self, x):
        if self.frozen is None:
            return self.policy(self.cfg, np.asarray(x, float))
        answer = self.frozen.forward(x)
        return answer if self.policy is None else self.policy(self.cfg, np.asarray(x, float), answer)

    def copy(self) -> "StrategyBrain":
        b = StrategyBrain(self.cfg, self.brain_id, self.policy, self.frozen)
        b.parent_brain_id = self.parent_brain_id
        return b

    def mixed_with(self, other, rng) -> "StrategyBrain":
        return self.copy()

    def same_weights(self, other) -> bool:
        return isinstance(other, StrategyBrain) and other.brain_id == self.brain_id

    def mutate(self, brain_id, rng, certain: bool = False) -> bool:
        """A strategy never changes, even where a change is asked for (a split island's copy)."""
        return False


def brain_for(cfg, strategy: str, resident: Any = None) -> StrategyBrain:
    """A brain playing `strategy`; for `resident` and for a mask, made of a frozen copy of the brain given."""
    sid = STRATEGY_IDS[strategy]
    if strategy == "resident" or strategy in MASKS:
        return StrategyBrain(cfg, sid, policy=MASKS.get(strategy), frozen=resident.copy())
    if strategy in MEMORY and not cfg.sense_last_game:
        raise ValueError(f"{strategy} stakes by the last game: it needs a world with sense_last_game")
    if strategy in RULES:
        return StrategyBrain(cfg, sid, policy=RULES[strategy])
    return StrategyBrain(cfg, sid, frozen=WEIGHTS[strategy](cfg))


def patch_of(world, size: float, rng: np.random.RandomState) -> List[int]:
    """
    The agents nearest a random agent, step by step: `size` agents, or a share of the
    world when `size` is below 1.
    """
    nodes = sorted(world.G.nodes())
    want = int(size) if size >= 1 else max(1, int(round(size * len(nodes))))
    start = nodes[rng.randint(len(nodes))]
    seen, order, queue = {start}, [], deque([start])
    while queue and len(order) < want:
        u = queue.popleft()
        order.append(u)
        for x in sorted(world.G[u]):
            if x not in seen:
                seen.add(x)
                queue.append(x)
    return order


def _give(world, nodes: List[int], brain: StrategyBrain) -> List[int]:
    """
    The strategy given to these nodes, a copy each; under agent islands to every node of each island they
    touch, one copy an island, since an island's nodes share one brain. Returns the nodes given it.
    """
    if not world.cfg.islands:
        for u in nodes:
            world.brains[u] = brain.copy()
        return list(nodes)
    members = world.islands()
    given: List[int] = []
    for island in sorted({world.island_of[u] for u in nodes}):
        copy = brain.copy()
        for u in members[island]:
            world.brains[u] = copy
            given.append(u)
    return given


def from_kept(cfg, kept) -> StrategyBrain:
    """A strategy as a checkpoint kept it (a brain with the strategy's id and the weights kept), rebuilt."""
    name = STRATEGY_ORDER[kept.brain_id - STRATEGY_BASE]
    brain = (StrategyBrain(cfg, kept.brain_id, policy=MASKS.get(name), frozen=kept)
             if name == "resident" or name in MASKS else brain_for(cfg, name))
    brain.parent_brain_id = kept.parent_brain_id
    return brain


def plant(world, strategy: str, size: float, place: int) -> List[int]:
    """
    Give a patch of `world` the strategy, as Chapter 51 did: on seed `place`, an agent
    at random and its nearest neighbours. The control, `resident`, gives the patch
    frozen copies of one patch member's brain, drawn at random, and a mask is made of
    that same brain; the draw is made for every strategy, so a strategy and its control
    land on the same patch, and a mask differs from its control by its one decision.
    """
    rng = np.random.RandomState(1000 + place)
    patch = patch_of(world, size, rng)
    resident = world.brains[patch[rng.randint(len(patch))]]
    brain = brain_for(world.cfg, strategy, resident)
    return _give(world, patch, brain)


def fill(world, strategy: str) -> None:
    """Every agent of `world` given the strategy."""
    brain = brain_for(world.cfg, strategy, next(iter(world.brains.values())))
    _give(world, list(world.brains), brain)


# ---------------------------------------------------------------------------
# What a trial says (gol_trial.py runs them; gol_plan reads them from a plan)
# ---------------------------------------------------------------------------

#: What each kind of trial must say, and may.
TRIAL_NEEDS = {"contest": ("run", "T", "home", "a", "b", "seed"),
               "invasion": ("run", "T", "era", "strategy", "size", "place"),
               "ecology": ("run", "T", "era", "strategies", "seed"),
               "assay": ("run", "T", "era", "seed", "operator", "mutants", "controls"),
               "sequel": ("run", "T", "era", "seed")}
TRIAL_MAY = {"contest": ("plant", "a_run", "b_run"),
             "invasion": ("background", "settle", "rules", "play_on", "evolve", "read_every", "situations"),
             "ecology": ("rules", "play_on"),
             "assay": ("world_seed", "swap"), "sequel": ("rules", "line")}
#: What a trial's `rules` may change besides the world's mechanics: how often its brains change
#: (Experiment 90 plays a world where none does). The other parameters are the size of the world and
#: the shape of its brains and messages, which the kept world it plays from was made with.
TRIAL_PARAMETERS = ("mutation_probability",)


def strategies_of(spec: Any) -> List[str]:
    """
    The strategies an ecology deals: "grammar", the grammar's rules; "memory", the rules that remember;
    "both", the two hundred; or a list of names. Each must stand on its own, so not the resident or a mask,
    which are made of a brain the world already holds.
    """
    names = {"grammar": list(GRAMMAR), "memory": list(MEMORY),
             "both": list(GRAMMAR) + list(MEMORY)}.get(spec, spec) if isinstance(spec, str) else spec
    if not isinstance(names, list) or len(names) < 2 or len(set(names)) != len(names):
        raise ValueError(f"an ecology deals \"grammar\", \"memory\", \"both\" or a list of two strategies or more, each once, "
                         f"not {spec!r}")
    wrong = [n for n in names if n not in RULES and n not in WEIGHTS]
    if wrong:
        raise ValueError(f"an ecology deals rules and brains with weights of their own, not {wrong[0]!r}")
    return names


def blank_brains(blob: Dict[str, Any], cfg) -> Dict[str, Any]:
    """
    A kept world's arrays with every brain's weights set to zeros of the shape `cfg` describes, for a world
    whose every brain is about to be dealt a strategy: its own brains are not played, so rules that change
    what a brain sees (a sense switched on) may load it. Nothing else of the world changes.
    """
    from GraphOfLife import BRAIN_KINDS, make_brain
    shape = make_brain(cfg, 0)
    sizes = list(zip(shape.layer_sizes()[:-1], shape.layer_sizes()[1:]))
    n = len(blob["ids"])
    out = {k: v for k, v in blob.items() if not (k[:1] in "Wb" and k[1:].isdigit()) and k != "brain_steps"}
    out["n_layers"] = np.array([len(sizes)], dtype=np.int64)
    for layer, (fan_in, fan_out) in enumerate(sizes):
        out[f"W{layer}"] = np.zeros((n, fan_out, fan_in), shape.dtype)
        out[f"b{layer}"] = np.zeros((n, fan_out, 1), shape.dtype)
    out.update(BRAIN_KINDS[cfg.brain_kind].checkpoint_extras(cfg))
    return out


def deal(world, names: List[str], seed: int) -> None:
    """
    Every agent of `world` given one of the strategies, in equal numbers (one more for some where they do
    not divide), shuffled by `seed`; under agent islands every island, a copy an island.
    """
    units = (list(world.islands().values()) if world.cfg.islands
             else [[u] for u in sorted(world.brains)])
    order = np.random.RandomState(seed).permutation(len(units))
    brains = {name: brain_for(world.cfg, name) for name in names}
    for k, i in enumerate(order):
        copy = brains[names[k % len(names)]].copy()
        for u in units[int(i)]:
            world.brains[u] = copy


def _register() -> None:
    """Let the engine rebuild a strategy from a kept world, with the same base for strategy ids."""
    import GraphOfLife
    assert GraphOfLife.STRATEGY_BASE == STRATEGY_BASE, "the engine and gol_strategies disagree on strategy ids"
    GraphOfLife.KEPT_STRATEGY = from_kept


_register()


def check_trial(trial: Dict[str, Any]) -> None:
    """Refuse a trial that says too little, or what no trial reads, or names no strategy there is."""
    kind = trial.get("kind")
    if kind not in TRIAL_NEEDS:
        raise ValueError(f"a trial is one of {', '.join(TRIAL_NEEDS)}, not {kind!r}")
    missing = [k for k in TRIAL_NEEDS[kind] if k not in trial]
    unknown = sorted(set(trial) - {"kind", *TRIAL_NEEDS[kind], *TRIAL_MAY[kind]})
    if missing or unknown:
        raise ValueError(f"a {kind} says {', '.join(TRIAL_NEEDS[kind])}"
                         + (f"; {', '.join(missing)} missing" if missing else "")
                         + (f"; {', '.join(unknown)} is not something it reads" if unknown else ""))
    for name in ("strategy", "background"):
        if trial.get(name) is not None and trial[name] not in STRATEGY_IDS:
            raise ValueError(f"no strategy called {trial[name]!r}: there are {', '.join(STRATEGY_IDS)}")
    if kind == "ecology":
        strategies_of(trial["strategies"])
    if trial.get("evolve") is not None:
        if not isinstance(trial["evolve"], bool):
            raise ValueError(f"an invasion evolves or not (true or false), not {trial['evolve']!r}")
        if trial["evolve"] and trial["strategy"] not in WEIGHTS and trial["strategy"] != "resident":
            raise ValueError(f"only a brain can evolve: {trial['strategy']!r} is a rule, not weights "
                             f"(the brains: resident, {', '.join(WEIGHTS)})")
    for name in ("read_every", "situations"):
        if name in trial and not (isinstance(trial[name], int) and not isinstance(trial[name], bool)
                                  and trial[name] >= 1):
            raise ValueError(f"an evolving invasion's {name} is a whole number from 1, not {trial[name]!r}")
    from gol_config import MECHANICS
    rules = trial.get("rules", {})
    if not isinstance(rules, dict) or set(rules) - set(MECHANICS) - set(TRIAL_PARAMETERS):
        raise ValueError(f"a trial's rules are settings of the world it plays in, changed for the trial (its "
                         f"mechanics, or {', '.join(TRIAL_PARAMETERS)}), not {rules!r}")
    chance = rules.get("mutation_probability", 0.0)
    if isinstance(chance, bool) or not isinstance(chance, (int, float)) or not 0.0 <= chance <= 1.0:
        raise ValueError(f"a trial's mutation_probability is a chance from 0 to 1, not {chance!r}")
    line = trial.get("line", [0])
    if not isinstance(line, list) or not line or not all(isinstance(b, int) and not isinstance(b, bool) for b in line):
        raise ValueError(f"a sequel's line is the brains of a line, a list of their numbers, not {line!r}")
    if kind == "contest" and trial["home"] not in (trial["a"], trial["b"]) \
            and not (trial.get("a_run") or trial.get("b_run")):
        raise ValueError(f"a contest is played on one of its two eras' worlds, not on {trial['home']}")
    if kind == "assay":
        op = trial["operator"]
        if not (op == "engine" or (isinstance(op, int) and not isinstance(op, bool) and op >= 1)):
            raise ValueError(f"an assay's operator is \"engine\" or how many numbers to change, not {op!r}")
        for name in ("mutants", "controls"):
            if not (isinstance(trial[name], int) and not isinstance(trial[name], bool) and trial[name] >= 0):
                raise ValueError(f"an assay's {name} are a whole number of agents, not {trial[name]!r}")
        if trial["mutants"] + trial["controls"] < 1:
            raise ValueError("an assay marks at least one agent")
    if kind == "contest" and trial.get("plant", "coin") not in ("coin", "patch"):
        raise ValueError(f"a contest deals its brains by coin or by patch, not {trial['plant']!r}")


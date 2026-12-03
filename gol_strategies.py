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
it wants its teammates to know. Every copy of a strategy carries the
strategy's own brain id (STRATEGY_IDS), so a patch can be counted wherever its
copies go. None of them ever mutates, and a strategy breeds true: a child of
one is the same strategy, whatever its mate. A resident's child by a mate
that is a strategy mixes with it unit by unit, as with any mate, which only a
strategy with weights can be; so only those are planted in worlds whose
brains are mixed at birth. A world carrying a rule cannot be checkpointed:
a rule has no weights to keep.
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
        self.mate = np.all(np.abs(heard[:SIGN, :] - SIGNATURE[:, None]) < EPS, axis=0) & ~self.is_self
        self.word = np.round(heard[SIGN, :] * 20) if heard.shape[0] > SIGN else np.zeros(self.n)
        self.enemy = ~self.mate & ~self.is_self


class Writer:
    """Builds the output rows from plain decisions."""

    def __init__(self, cfg, n):
        from GraphOfLife import build_heads
        self.h = build_heads(cfg)
        self.cfg = cfg
        self.Y = np.zeros((cfg.n_outputs(), n))
        self.child(0.0)
        self.no_links()
        self.revolt(0.0)
        self.say(0)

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
        if "REV_FRACTION" in self.h:
            r = self.h["REV_FRACTION"]
            self.Y[r.start, :], self.Y[r.start + 1, :] = share, 1.0 - share

    def say(self, word: float) -> None:
        start = self.h["MESSAGE_START"]
        m = self.cfg.message_amount
        vec = np.zeros(m)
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

    def mutate(self, brain_id, rng) -> bool:
        return False


def brain_for(cfg, strategy: str, resident: Any = None) -> StrategyBrain:
    """A brain playing `strategy`; for `resident` and for a mask, made of a frozen copy of the brain given."""
    sid = STRATEGY_IDS[strategy]
    if strategy == "resident" or strategy in MASKS:
        return StrategyBrain(cfg, sid, policy=MASKS.get(strategy), frozen=resident.copy())
    if strategy in RULES:
        if cfg.message_amount < SIGN:
            raise ValueError(f"{strategy} signs its messages with {SIGN} numbers, and this world's "
                             f"messages hold {cfg.message_amount}")
        if cfg.mix_at_birth:
            raise ValueError(f"{strategy} is a rule, which has no weights to mix with a mate's: "
                             f"in a world whose brains are mixed at birth only a strategy with "
                             f"weights can be planted")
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


def _one_brain_a_node(world) -> None:
    """A strategy is given to nodes one at a time: refused where the nodes of an island share a brain."""
    if world.cfg.islands:
        raise ValueError("a strategy is planted node by node: not in a world of agent islands, "
                         "whose nodes share their island's brain")


def plant(world, strategy: str, size: float, place: int) -> List[int]:
    """
    Give a patch of `world` the strategy, as Chapter 51 did: on seed `place`, an agent
    at random and its nearest neighbours. The control, `resident`, gives the patch
    frozen copies of one patch member's brain, drawn at random, and a mask is made of
    that same brain; the draw is made for every strategy, so a strategy and its control
    land on the same patch, and a mask differs from its control by its one decision.
    """
    _one_brain_a_node(world)
    rng = np.random.RandomState(1000 + place)
    patch = patch_of(world, size, rng)
    resident = world.brains[patch[rng.randint(len(patch))]]
    brain = brain_for(world.cfg, strategy, resident)
    for u in patch:
        world.brains[u] = brain.copy()
    return patch


def fill(world, strategy: str) -> None:
    """Every agent of `world` given the strategy."""
    _one_brain_a_node(world)
    brain = brain_for(world.cfg, strategy, next(iter(world.brains.values())))
    for u in list(world.brains):
        world.brains[u] = brain.copy()


# ---------------------------------------------------------------------------
# What a trial says (gol_trial.py runs them; gol_plan reads them from a plan)
# ---------------------------------------------------------------------------

#: What each kind of trial must say, and may.
TRIAL_NEEDS = {"contest": ("run", "T", "home", "a", "b", "seed"),
               "invasion": ("run", "T", "era", "strategy", "size", "place"),
               "assay": ("run", "T", "era", "seed", "operator", "mutants", "controls"),
               "sequel": ("run", "T", "era", "seed")}
TRIAL_MAY = {"contest": ("plant", "a_run", "b_run"), "invasion": ("background", "settle", "rules", "play_on"),
             "assay": ("world_seed", "swap"), "sequel": ("rules", "line")}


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
    from gol_config import MECHANICS
    rules = trial.get("rules", {})
    if not isinstance(rules, dict) or set(rules) - set(MECHANICS):
        raise ValueError(f"a trial's rules are settings of the world it plays in, changed for the trial, not {rules!r}")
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


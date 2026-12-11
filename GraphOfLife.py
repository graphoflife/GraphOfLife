#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GraphOfLife (Simplified) — Open-Ended Evolution on a Mutable Graph
==============================================================================

WHAT THIS IS
------------
A population of agents lives on the nodes of an undirected graph. Every agent
owns two things:

  * a pool of TOKENS  — simultaneously its wealth, its life, and its voting
                        power. Tokens are globally conserved.
  * a BRAIN           — a small feed-forward network that is never trained by
                        gradients. It evolves only by copy + mutation.

Nothing is optimized toward a goal. Whatever survives, survives.

This module is the engine. It holds no file paths and no UI: it advances a
world and hands back a frame describing what happened. Persistence lives in
gol_store.py, the HTTP API in gol_server.py, and the visualization in web/.


HOW ONE STEP WORKS
------------------
Each call to `step(t)` runs two phases in order and returns one frame each.

PHASE 1 — REPRODUCTION
  1. Precompute the sensory manifold: log-scaled tokens and degrees for every
     node, plus six-quantile summaries of each neighborhood.
  2. Every agent `u` with at least one token observes its candidate set
     `[u] + neighbors(u)` — one input column per candidate — and runs a single
     forward pass over all columns at once.
  3. The REPRO_FRACTION head decides what fraction of `u`'s tokens to endow a
     child with. Below one whole token, no child is born.
  4. If a child is born it is a mutated copy of the parent's brain — under
     `mix_at_birth`, of the parent's brain mixed unit by unit with a random
     neighbour's — and the parent pays for it out of its own tokens.
     Reproduction is literally splitting your own life force.
  5. The LINK head decides, per candidate, whether the newborn is wired to that
     candidate. LINK_MODE lets the agent choose whether LINK is read as a
     probability or as a hard argmax.
  6. Apply the new edges, drop self-loops, then run cleanup (below).
     Under `link_search`, agents may first search beyond their neighbours —
     in one jump, paying a token a step, with a scout that goes a step
     further each iteration, or in a reach as long as such a jump but free — and
     propose a link to the stranger they reach, which `link_consent` says who
     must accept. Under `link_upkeep` each agent also says which of its links
     it pays a token to keep this iteration, and under `mate_pays` the mate
     of each mixed birth pays the child as much as the parent gave.

  Phase 1 does NOT move or create any other edges. No walker, no edge
  shifting, no reconnection.

PHASE 2 — BLOTTO (competition)
  1. A message pass: every agent broadcasts its MESSAGE head to itself and its
     neighbors, so phase-2 decisions see fresh signals.
  2. Every agent allocates ALL of its tokens in one shot across
     `[self] + neighbors`, using the BLOTTO score head. BLOTTO_MODE lets the
     agent choose between spreading proportionally to the scores or going
     all-in on its single best target. Integer conservation is preserved by
     largest-remainder apportionment.
  3. For each target, the REV_FRACTION head decides what portion of the tokens
     sent there are flagged as REVOLUTION tokens.
  4. Winner of each node `v` is resolved as follows:
       - The HEGEMON is the largest single allocator to `v`.
       - The MOB is every revolutionary at `v` except the hegemon, sorted
         weakest-first.
       - Walk up the mob accumulating a "lower class" sum. At each rung ask:
             lower_class > (remaining upper class + hegemon) ?
         The first rung where that tips, the revolution wins and the winner is
         drawn from the group that tipped it.
       - If it never tips, the hegemon keeps the node.
     So a coalition of small allocators can unseat the richest one. Under
     `contest = lottery` the node goes instead to a staker drawn with a chance
     in proportion to its stake.
  5. ALLOCATE_AND_CONQUER: the winner's brain is copied into `v`. `v`'s new
     token count is everything that was allocated to it. This is the selection
     mechanism — phase 1 spreads genes, phase 2 decides which genes win.
  6. Every brain in the world then mutates.
  7. Edges that carried zero tokens this phase are pruned, then cleanup.

CLEANUP (after both phases)
  1. Nodes at zero tokens starve and are removed.
  2. Only the largest connected component survives; splinter groups are culled.
     Under `cull = off` every piece lives on.
  3. All tokens from the dead are pooled and shared out over the survivors —
     uniformly at random by default; `redistribution` names the other rules
     (by holdings, to the poorest, to this iteration's newborns or to their
     parents, to the dead agent's own children, or flowing through the network
     to the nearest of the living) — keeping the global count conserved.
     Under `link_token` every link holds one token besides: its maker pays for
     it, and it comes back when the link goes.
  4. If the world empties completely, a single fresh agent is resurrected
     holding every token.

A FLOW (off by default)
  Under `source = node` the tokens_created_per_phase tokens of each phase come
  in on one node, the source, at the start of the phase, and pass to the
  richest living neighbour when that node dies. Under `sink = agents` every
  agent with a token pays one out of the world after each game. The world then
  keeps books: what it holds is what it began with, plus what came in, less
  what went out.

AGENT ISLANDS (off by default)
  Under `islands` an agent is not one node but an island: a set of nodes
  joined to one another that share one brain. The brain is still asked once
  for every node, and sees besides whether a candidate is its own island's
  node, what its whole island holds and touches, and the same of the island
  of each candidate. A node staked on by its own island alone is not
  contested, and its tokens only move. A node that another island wins joins
  that island. After every cleanup an island that is no longer in one piece
  splits: one part keeps the brain and each other part becomes an island with
  a copy. The run chooses the rest by switches (gol_config.ISLAND_SWITCHES):
  what a child is, whether an island's stakes on a node are summed, whether an
  island stakes all its tokens as one pile, which part keeps the brain, how a
  part's copy is changed, and when brains change.


AGENT-CONTROLLED RANDOMNESS
---------------------------
There is no global "be probabilistic" switch. Each discrete decision is paired
with a MODE head, and the agent decides for itself whether that decision is
read as a probability or as a hard maximum. The choice is part of the genome
and therefore evolves.


LINEAGE
-------
Two independent ancestries are tracked, and they are not the same thing:

  * NODE lineage   — `parent_of[child] = parent`, who spawned whom in phase 1.
  * BRAIN lineage  — `brain_id` / `parent_brain_id`, which survives conquest.
                     When an agent conquers a node, the node keeps its own id
                     but receives the conqueror's genome.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from gol_config import ISLAND_VIEW, SimConfig
from gol_rounds import stake_in_rounds

# Node ids use -1 to mean "no parent" (founder or resurrected agent).
NO_PARENT = -1

# And -1 again for "nobody recorded when this agent was born", which happens
# only when a checkpoint written before ages were tracked is resumed. It is
# both the stored birth and the reported age, because a negative age is not an
# age: readers test the sign rather than carrying two spellings of the same
# gap. Inventing a plausible number here instead would be worse than the gap —
# it cannot be told apart from a real one.
UNKNOWN_BIRTH = -1

#: What record_lines counts along every agent's line of descent: copies of its
#: brain at a birth and into a node won, changes of its genotype (one at most a
#: copy or a phase), and births that mixed it with a mate's into a new genotype.
LINE_COUNTS = ("births", "conquests", "changes", "mixes")
#: What it counts of the whole world, as Experiment 48's reader of the frames
#: counts it (research/long/e48_line.py): copies that lived through their
#: phase, newborns and nodes won, and how many were changed; brains that stayed
#: on their node through a game and how many were changed; and the agents alive
#: as each iteration begins, summed over iterations; and of the copies, the
#: newborns and how many of them were changed (a birth that mixes is changed
#: far more often than a node won).
LINE_WHOLE = ("copies", "copies_changed", "brain_games", "brain_games_changed", "agent_iterations",
              "birth_copies", "birth_copies_changed")

#: Brain ids at or above this are strategies written by hand (gol_strategies, which
#: sets KEPT_STRATEGY when it is imported, to rebuild one from a kept world). The
#: engine itself never makes one, and the browser's engine never sees one.
STRATEGY_BASE = 1_900_000_000
KEPT_STRATEGY = None


def build_heads(cfg: SimConfig):
    """
    Which output rows mean what, for this configuration.

    Read straight off `cfg.head_layout()`, which the settings card already
    displays, so there is one statement of where the rows are rather than two.
    It used to be two — the same offsets counted out again here — and they had
    to be edited together every time a head was added. They were not: adding
    the gift heads to the layout and not to this list produced a brain with
    rows nobody could name, and the run died reaching for one.

    The optional rows exist only when their option is on. Always reserving them
    would change the brain's shape for every run, and a checkpoint saved under
    one shape cannot be resumed under another — so a run keeps exactly the
    architecture it started with.

    Two rows are named differently from the way they are laid out, because of
    how they are read rather than where they live:

      BLOTTO         one row, wanted as a plain vector. As a slice it would
                     arrive as a 1-by-n matrix and every use would have to
                     unwrap it.
      MESSAGE_START  an offset the message vector is counted from, rather than
                     a span taken whole.
    """
    layout = cfg.head_layout()
    heads = {name: slice(start, end) for name, (start, end) in layout.items()
             if name not in ("BLOTTO", "MESSAGE")}
    heads["BLOTTO"] = layout["BLOTTO"][0]
    heads["MESSAGE_START"] = layout["MESSAGE"][0]
    return heads


# ----------------------------------------------------------------------------
# Mathematical utilities
# ----------------------------------------------------------------------------

def _six_quantiles(sorted_vals: List[float]) -> List[float]:
    """Compress a sorted distribution into 6 representative quantiles."""
    if not sorted_vals:
        return [0.0] * 6
    out: List[float] = []
    for q in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        x = (len(sorted_vals) - 1) * q
        i0, i1 = int(np.floor(x)), int(np.ceil(x))
        if i0 == i1:
            out.append(float(sorted_vals[i0]))
        else:
            w = x - i0
            out.append(float((1 - w) * sorted_vals[i0] + w * sorted_vals[i1]))
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """
    Numerically stable sigmoid.

    exp(-|x|) is exp(-x) where x is positive and exp(x) where it is not, so
    both branches come out of one exponential that can never overflow, with
    the same arithmetic as splitting the array by sign and at half the cost.
    """
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def decision_keys(cfg: SimConfig) -> Dict[str, frozenset]:
    """
    Which keys each decision record of a frame holds for a run of these
    settings: the reproduction phase's record and each birth in it, the
    game's record and each stake and each conquest in it.

    The statistics and the viewer read these records, and some of them read a
    key by whether it is there, so this is the contract they read against and
    a test holds every frame to it. Every key is always written — an empty
    list when its mechanic is off, so whether a mechanic was on is the run's
    settings to say, not the frame's — with one exception: a stake's and a
    conquest's `revolt` is left out when revolutions are off, a conquest's
    `island` when agents are not islands, the reproduction
    record's `proposals` when nobody may search for strangers, its `upkeep`
    when links cost no upkeep, its `mate_paid` when mates pay nothing and its
    `cut` when no agent may cut a link, so
    that "not part of these rules" can be told from "allowed and unused".
    """
    revolt = frozenset({"revolt"}) if cfg.allow_revolutions else frozenset()
    search = frozenset({"proposals"}) if cfg.link_search != "off" else frozenset()
    upkeep = frozenset({"upkeep"}) if cfg.link_upkeep != "off" else frozenset()
    mates = frozenset({"mate_paid"}) if cfg.mate_pays else frozenset()
    cuts = frozenset({"cut"}) if cfg.link_cut != "off" else frozenset()
    island = frozenset({"island"}) if cfg.islands else frozenset()
    return {
        "reproduction": frozenset({"births", "gifts", "pruned_edges"}) | search | upkeep | mates | cuts,
        "birth": frozenset({"agent", "tokens_before", "invested", "child", "links",
                            "handed_over"}),
        "game": frozenset({"allocations", "winners", "pruned_edges"}),
        "allocation": frozenset({"agent", "tokens", "spread", "targets", "alloc"}) | revolt,
        "winner": frozenset({"node", "winner", "amount"}) | revolt | island,
    }


def _share_of_first(a: float, b: float) -> float:
    """
    Turn a pair of raw logits into the share belonging to `a`.

    Negative logits are clipped to zero; a fully non-positive pair falls back to
    an even split. Used both for fractions ("how much?") and for probabilities
    ("how likely?").
    """
    va, vb = max(0.0, float(a)), max(0.0, float(b))
    total = va + vb
    return (va / total) if total > 0.0 else 0.5


def _choose_binary(yes: float, no: float, mode_yes: float, mode_no: float,
                   rng: np.random.RandomState) -> bool:
    """
    A yes/no decision whose *interpretation* the agent picks for itself.

    `mode_yes > mode_no` means "read (yes, no) as a probability and sample".
    Otherwise the larger of (yes, no) simply wins. Because the mode head is part
    of the genome, whether a lineage decides sharply or stochastically is itself
    subject to selection.
    """
    if mode_yes > mode_no:
        return bool(rng.random() < _share_of_first(yes, no))
    # An exact tie is not a "no", it is the absence of a preference, and
    # answering no would be a decision the agent never made. Floats effectively
    # never land here; integer outputs do it constantly, and a brain whose
    # every tie fell the same way would carry a bias it could not evolve out
    # of. Undetermined at the maximum falls back to the probabilistic reading,
    # which for a tie is a coin.
    if yes == no:
        return bool(rng.random() < 0.5)
    return bool(yes > no)


def opens(key: str, lock: str) -> bool:
    """
    Whether a key opens a lock under `locks`: each a string of bits read as a
    point on a circle (the binary fraction 0.b1b2b3...), and a key opens the
    locks of the half circle behind it, its own point included. Compared at
    the longer of the two lengths, the shorter padded with zeros (which is the
    same point), so the answer is exact at any length.
    """
    n = max(len(key), len(lock), 1)
    k = int(key.ljust(n, "0"), 2)
    l = int(lock.ljust(n, "0"), 2)
    return (k - l) % (1 << n) < (1 << (n - 1))


def _apportion(weights: np.ndarray, total: int) -> np.ndarray:
    """
    Split `total` indivisible tokens across `weights` without losing any.

    Uses largest-remainder apportionment: hand out the floors, then give the
    leftovers to whoever was rounded down hardest.
    """
    vals = np.maximum(0.0, weights)
    s = float(vals.sum())
    probs = (vals / s) if s > 0.0 else np.full(len(vals), 1.0 / len(vals))

    raw = probs * float(total)
    alloc = np.floor(raw).astype(int)
    leftover = total - int(alloc.sum())
    if leftover > 0:
        for idx in np.argsort(-(raw - alloc))[:leftover]:
            alloc[idx] += 1
    return alloc


def _apportion_as_one(asked: List[Tuple[np.ndarray, bool, int]]) -> List[np.ndarray]:
    """
    Stake the tokens of several nodes as one pile (islands, `tokens` = island).

    Each node brings its scores, its doctrine and the tokens it may stake. The
    pile is shared among all the choices of all the nodes by their scores, so
    a node's share of it is the sum of its scores above nothing among those of
    every node, whatever it held itself. A node that spreads lays its share
    out by its scores; one that goes all-in puts its share on its best choice.
    If no score is above nothing the pile is shared evenly among all the
    choices. Returns each node's stakes, in the order of its choices.
    """
    weights = []
    for scores, spread, _ in asked:
        w = np.maximum(0.0, scores)
        if not spread:
            share = float(w.sum())
            w = np.zeros(len(scores))
            w[int(np.argmax(scores))] = share
        weights.append(w)
    alloc = _apportion(np.concatenate(weights), int(sum(stake for _, _, stake in asked)))
    return np.split(alloc, np.cumsum([len(w) for w in weights])[:-1])


def bridge_splits(ids, adj) -> List[Tuple[int, int, int]]:
    """
    Every bridge, and how much of the graph sits behind it.

    A bridge is an edge on no cycle: cut it and the graph falls in two. Counting
    them says how fragile the graph is; it does not say how *badly* it would
    break, and here that is the number that matters. Cleanup keeps only the
    largest connected component, so a bridge with a tenth of the population
    behind it is a tenth-of-the-population extinction waiting for the zero-flow
    prune to reach that one edge.

    Returns `(u, v, below)` per bridge, where `below` counts the nodes reachable
    through `v` without recrossing the edge. The other side is the rest of that
    component, so the caller has both.

    Tarjan's low-link, iterative because these graphs get deep enough to blow
    the recursion limit, with subtree sizes accumulated on the way back up —
    the walk that discovers a bridge has already visited exactly the nodes
    behind it, so the split costs nothing extra.

    `adj` is anything where `adj[u]` yields neighbours: a dict of sets, or a
    networkx `G.adj`. Kept general so the engine can pass its live graph and
    gol_series can pass the lists a recorded frame carries, without either one
    building a copy or growing a second implementation of this.
    """
    disc: Dict[int, int] = {}
    low: Dict[int, int] = {}
    size: Dict[int, int] = {}
    found: List[Tuple[int, int, int]] = []
    timer = 0

    for root in ids:
        if root in disc:
            continue
        stack = [[root, None, iter(adj[root])]]
        disc[root] = low[root] = timer
        size[root] = 1
        timer += 1

        while stack:
            top = stack[-1]
            node, parent, it = top[0], top[1], top[2]
            nxt = next(it, None)

            if nxt is None:
                stack.pop()
                if stack:
                    u, v = stack[-1][0], node
                    low[u] = min(low[u], low[v])
                    size[u] += size[v]
                    if low[v] > disc[u]:
                        found.append((u, v, size[v]))
                continue

            if nxt == parent:
                # Skip the edge we arrived on, but only once: a genuine second
                # edge between the same pair would make neither a bridge.
                top[1] = None
                continue
            if nxt in disc:
                low[node] = min(low[node], disc[nxt])
                continue
            disc[nxt] = low[nxt] = timer
            size[nxt] = 1
            timer += 1
            stack.append([nxt, node, iter(adj[nxt])])

    return found


def worst_cut_share(ids, adj, splits=None) -> float:
    """
    The largest share of the graph a single edge can sever.

    0 when there are no bridges, or when every bridge only lops off a leaf;
    0.5 when some bridge splits the population down the middle. This is the
    number `Graphs.md` §3 turns the "no bridge with more than a tenth on one
    side" rule into: the rule is `worst_cut_share < 0.10`.

    Measured against the whole node count rather than the containing component,
    because what is at stake is a share of the *population*, and after cleanup
    the graph is connected anyway.

    `splits` is bridge_splits(ids, adj) when the caller has already walked it,
    as the series statistics have for their bridge count.
    """
    n = len(ids)
    if n < 2:
        return 0.0
    if splits is None:
        splits = bridge_splits(ids, adj)
    return max((min(below, n - below) / n for _, _, below in splits), default=0.0)


def worst_node_cut_share(ids, adj) -> float:
    """
    The largest share of the graph a single agent's loss can sever.

    worst_cut_share asks it of a connection; this asks it of an agent, which is
    the stricter question — an agent is a cut whenever it is the only way in to
    some part of the graph, bridge or no bridge. For every articulation point
    and every piece it alone holds on, the smaller of that piece and the rest,
    over the whole node count: 0 when no agent's loss can cut anything off, and
    near 0.5 when one agent holds two halves together.

    One depth-first walk with low-links and subtree sizes, iterative for the
    same reason bridge_splits is.
    """
    n = len(ids)
    if n < 3:
        return 0.0
    disc: Dict[int, int] = {}
    low: Dict[int, int] = {}
    size: Dict[int, int] = {}
    worst = 0
    timer = 0
    for root in ids:
        if root in disc:
            continue
        disc[root] = low[root] = timer
        size[root] = 1
        timer += 1
        stack = [(root, None, iter(adj[root]))]
        while stack:
            node, parent, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                stack.pop()
                if stack:
                    u = stack[-1][0]
                    low[u] = min(low[u], low[node])
                    size[u] += size[node]
                    if low[node] >= disc[u]:
                        piece = size[node]
                        worst = max(worst, min(piece, n - 1 - piece))
                continue
            if nxt == parent:
                continue
            if nxt in disc:
                low[node] = min(low[node], disc[nxt])
                continue
            disc[nxt] = low[nxt] = timer
            size[nxt] = 1
            timer += 1
            stack.append((nxt, node, iter(adj[nxt])))
    return worst / n


def two_core_size(ids, adj) -> int:
    """
    How many nodes survive peeling degree-1 nodes until there are none left.

    What is left is the 2-core: the graph with every hanging tree stripped off.
    The nodes that were peeled are the whiskers of `Graphs.md` §3, so the ratio
    of the two says how much of the population is periphery rather than core.
    """
    degree = {u: sum(1 for _ in adj[u]) for u in ids}
    peeled = set()
    queue = [u for u in ids if degree[u] <= 1]
    while queue:
        u = queue.pop()
        if u in peeled:
            continue
        peeled.add(u)
        for v in adj[u]:
            if v in peeled:
                continue
            degree[v] -= 1
            if degree[v] == 1:
                queue.append(v)
    return len(ids) - len(peeled)


# ----------------------------------------------------------------------------
# The Brain (neural substrate)
# ----------------------------------------------------------------------------

class Brain:
    """
    A feed-forward network with sigmoid (or tanh, hidden_activation) hidden
    layers and a linear output.

    Evaluated on a whole candidate set at once: pass a matrix of shape
    (n_inputs, n_candidates) and get back (n_outputs, n_candidates), so one
    forward pass scores an entire neighborhood.

    Brain ids are assigned from a counter owned by the World, not a class
    global, so a resumed run continues its lineage numbering exactly.
    """

    __slots__ = ("weights", "biases", "brain_id", "parent_brain_id", "cfg", "step")

    #: What weights are stored as. Subclasses narrow it; the arithmetic below
    #: still happens in double precision, so this is about what is kept rather
    #: than what is computed with.
    dtype = np.float64

    def __init__(self, cfg: SimConfig, brain_id: int,
                 rng: Optional[np.random.RandomState] = None) -> None:
        self.cfg = cfg
        self.brain_id = brain_id
        self.parent_brain_id: int = -1
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        #: Under inherited_step, how many of its numbers a mutation of this brain changes; 0 without.
        self.step: int = self.first_step(cfg) if cfg.inherited_step else 0

        # Weights are drawn only when there is something to draw them from. A
        # copy, a restore and a question about shape all fill in or need no
        # weights, and none of them should spend a draw of the world's chance.
        if rng is not None:
            self._allocate(rng)

    def layer_sizes(self) -> List[int]:
        cfg = self.cfg
        return [cfg.n_inputs()] + list(cfg.hidden_layers) + [cfg.n_outputs()]

    @classmethod
    def numbers(cls, cfg: SimConfig) -> int:
        """How many numbers a brain of these settings holds: its weights and its biases."""
        sizes = [cfg.n_inputs()] + list(cfg.hidden_layers) + [cfg.n_outputs()]
        return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))

    @classmethod
    def first_step(cls, cfg: SimConfig) -> int:
        """A founder's step under inherited_step: the share of its numbers the engine's own mutation touches."""
        return max(1, int(round(cls.numbers(cfg) * cfg.mutation_sparsity)))

    def _allocate(self, rng: np.random.RandomState) -> None:
        sizes = self.layer_sizes()
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            self.weights.append(
                rng.normal(0.0, 1.0 / np.sqrt(fan_in),
                                 size=(fan_out, fan_in)).astype(self.dtype))
            self.biases.append(np.zeros((fan_out, 1), dtype=self.dtype))

    # ---- what the world around a brain depends on its kind ------------------
    #
    # A few things about a world follow from what kind of brain lives in it,
    # and the World used to ask `brain_kind == "binary"` at each of them. They
    # are the brain's to answer, so a new kind brings its answers with it.

    @staticmethod
    def draw_noise(shape: Tuple[int, int], rng: np.random.RandomState) -> np.ndarray:
        """The random inputs, one row per candidate: a spread of magnitudes."""
        return rng.uniform(-2.0, 2.0, size=shape)

    @staticmethod
    def speak(heads: np.ndarray) -> np.ndarray:
        """What the message heads' raw outputs say: squashed into (-1, 1)."""
        return np.tanh(heads)

    @staticmethod
    def checkpoint_extras(cfg: SimConfig) -> Dict[str, np.ndarray]:
        """What a checkpoint must carry for its weights to mean what they meant."""
        return {}

    @staticmethod
    def check_checkpoint(cfg: SimConfig, blob: Any) -> None:
        """Refuse a checkpoint whose weights these settings would read otherwise."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Always returns a 2-D array of shape (n_outputs, n_candidates)."""
        a = np.asarray(x, dtype=float)
        if a.ndim == 1:
            a = a.reshape(-1, 1)
        squash = np.tanh if self.cfg.hidden_activation == "tanh" else _sigmoid
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            # Computed in double precision whatever the weights are stored as:
            # the saving being tested is in what a population has to hold, not
            # in how each sum is added up.
            z = W.astype(np.float64) @ a + b.astype(np.float64)
            a = z if i == len(self.weights) - 1 else squash(z)
        return a

    def copy(self) -> "Brain":
        """
        An identical brain, carrying the same identity.

        A copy is the same genotype, so it keeps the same `brain_id` and the
        same ancestry. It used to be given a fresh id, which made `brain_id` an
        allocation counter rather than a name for anything: two agents with
        byte-identical weights were recorded as unrelated, and every id in the
        chain between two recorded ones was invisible because a copy was
        immediately mutated and only the mutation was ever written to a frame.
        Half the ids a run created never reached a frame, and the genealogy
        could not be reconstructed from what was recorded.

        Now an id names a genotype. It changes only where the weights change,
        which is in `mutate`.
        """
        clone = type(self)(self.cfg, self.brain_id)
        clone.weights = [w.copy() for w in self.weights]
        clone.biases = [b.copy() for b in self.biases]
        clone.parent_brain_id = self.parent_brain_id
        clone.step = self.step
        return clone

    def mixed_with(self, other: "Brain", rng: np.random.RandomState) -> "Brain":
        """
        A copy of this brain with each of its units, by an even chance, the
        other brain's instead.

        With one hidden layer a unit is a hidden unit whole — the weights into
        it, its bias and the weights out of it — so a unit that works arrives
        with everything it needs; then each output's bias is drawn the same
        way. With more hidden layers a unit is a row of a layer, its weights in
        and its bias, layer by layer up to the outputs.

        The copy still carries this brain's identity. Whether the mixture is a
        new genotype is for the world to say, which owns the ids. A mate with
        no units, a strategy written as a rule (gol_strategies), gives none.
        """
        child = self.copy()
        if len(other.weights) != len(self.weights):
            return child
        if len(self.weights) == 2:
            take = rng.random_sample(self.weights[0].shape[0]) < 0.5
            child.weights[0][take] = other.weights[0][take]
            child.biases[0][take] = other.biases[0][take]
            child.weights[1][:, take] = other.weights[1][:, take]
            take = rng.random_sample(self.biases[1].shape[0]) < 0.5
            child.biases[1][take] = other.biases[1][take]
        else:
            for i, (W, b) in enumerate(zip(other.weights, other.biases)):
                take = rng.random_sample(W.shape[0]) < 0.5
                child.weights[i][take] = W[take]
                child.biases[i][take] = b[take]
        return child

    def same_weights(self, other: "Brain") -> bool:
        """Whether two brains hold exactly the same numbers: one genotype, whatever their ids."""
        return all(np.array_equal(x, y) for x, y in zip(self.weights + self.biases,
                                                         other.weights + other.biases))

    def mutate(self, brain_id: int, rng: np.random.RandomState, certain: bool = False) -> bool:
        """
        Sparse Gaussian perturbation, plus an occasional structural reset.

        Returns True if the genome actually changed, in which case it has taken
        on `brain_id` as a new identity. `certain` leaves out the draw of
        mutation_probability: the brain is changed whatever the chance is.
        """
        cfg = self.cfg
        if not certain and rng.random() > cfg.mutation_probability:
            return False

        if cfg.inherited_step:
            # The step itself changes first, doubling or halving by an even chance, and never below one
            # number nor above all of them; the brain is then changed by its new step.
            self.step = int(min(self.numbers(cfg), self.step * 2)) if rng.random() < 0.5 else int(max(1, self.step // 2))
            self.nudge(self.step, rng)
            self.parent_brain_id = self.brain_id
            self.brain_id = brain_id
            return True

        if cfg.mutation_numbers:
            self.nudge(cfg.mutation_numbers, rng)
            self.parent_brain_id = self.brain_id
            self.brain_id = brain_id
            return True

        reset_fraction = float(np.clip(cfg.mutation_sparsity, 0.0, 1.0))
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            base_scale = 1.0 / np.sqrt(W.shape[1])
            std = cfg.mutation_noise_std * base_scale
            self.weights[i] = self._perturb(
                W, std, base_scale, reset_fraction, cfg, rng).astype(self.dtype)
            self.biases[i] = self._perturb(
                b, std, std if std > 0 else 0.01, reset_fraction, cfg, rng).astype(self.dtype)

        self.parent_brain_id = self.brain_id
        self.brain_id = brain_id
        return True

    def nudge(self, k: int, rng: np.random.RandomState) -> None:
        """
        Change exactly k of this brain's numbers in place (one may be drawn
        twice), each by the noise of its layer: mutation_noise_std over the
        root of the layer's inputs. Nothing is redrawn. A mutation as small as
        one likes (mutation_numbers), beside the one above, which changes a
        share of all the numbers at once.
        """
        parts = self.weights + self.biases
        sizes = np.array([p.size for p in parts], dtype=float)
        scale = [self.cfg.mutation_noise_std / np.sqrt(w.shape[1]) for w in self.weights] * 2
        for which in rng.choice(len(parts), size=k, p=sizes / sizes.sum()):
            p = parts[which]
            at = tuple(int(rng.randint(n)) for n in p.shape)
            p[at] = p.dtype.type(float(p[at]) + rng.normal(0.0, scale[which]))

    @staticmethod
    def _perturb(M: np.ndarray, noise_std: float, reset_std: float,
                 reset_fraction: float, cfg: SimConfig,
                 rng: np.random.RandomState) -> np.ndarray:
        """Jitter a sparse subset of entries, then rarely re-draw some outright."""
        if cfg.mutation_sparsity <= 0.0:
            return M

        if noise_std > 0.0:
            jitter = rng.random(M.shape) < cfg.mutation_sparsity
            M = M + rng.normal(0.0, noise_std, size=M.shape) * jitter

        if reset_fraction > 0.0 and rng.random() < cfg.mutation_sparsity:
            reset_mask = rng.random(M.shape) < reset_fraction
            if np.any(reset_mask):
                M = np.where(reset_mask, rng.normal(0.0, reset_std, size=M.shape), M)

        return M.astype(float, copy=False)


# ----------------------------------------------------------------------------
# The Arena
# ----------------------------------------------------------------------------

class Float16Brain(Brain):
    """
    The same network on half-precision weights.

    A quarter of the memory of the float brain, and about three decimal digits
    of precision instead of sixteen. The arithmetic is unchanged — the question
    it asks is whether evolution ever needed the digits that were thrown away,
    and a population that behaves the same on three of them is a population
    whose brains are mostly empty.
    """

    __slots__ = ()
    dtype = np.float16


class BinaryBrain(Brain):
    """
    Weights of -1, 0 or +1, and hidden units that are simply on or off.

    Every input arrives as a ladder of bits: bit i is set when the value clears
    the i-th threshold, so two nearby numbers differ in one bit and a distant
    one differs in many. Plain binary would not do — 127 and 128 share no bits
    at all, and the network would have to learn every magnitude as an unrelated
    pattern rather than as a place on a scale.

    A hidden unit fires when its weighted count of set inputs clears its
    threshold. The output layer does not fire: it hands back the count itself,
    because the decisions downstream do not only ask which output is larger,
    they divide tokens in proportion to them, and an on-or-off answer cannot
    say "twice as much".

    No weight here is a float. The whole forward pass is integer addition,
    which takes away the largest difference between machines: matrix
    multiplication on floats rounds differently on different hardware, and
    this simulation turns a last-bit difference into a different history.
    Not every difference, though. What the brain sees is still worked out in
    floating point — the log of a count, the quantiles of a neighbourhood —
    before it becomes bits, and a value sitting on a threshold can land on
    either side of it.
    """

    __slots__ = ()
    dtype = np.int8

    @staticmethod
    def draw_noise(shape: Tuple[int, int], rng: np.random.RandomState) -> np.ndarray:
        """
        Coins. A binary brain cannot read a magnitude that is not on its ladder,
        so noise drawn as a float would arrive as a single bit anyway — this
        just makes it an honest one.
        """
        return rng.randint(0, 2, size=shape)

    @staticmethod
    def speak(heads: np.ndarray) -> np.ndarray:
        """
        Bits. The output layer hands back a count, and squashing that through
        tanh produced a value that was neither a bit nor a useful magnitude —
        eleven distinct values across a whole phase, then read back through a
        ladder that could only see the bottom of it.
        """
        return (heads > 0).astype(float)

    @staticmethod
    def checkpoint_extras(cfg: SimConfig) -> Dict[str, np.ndarray]:
        """
        How a magnitude was encoded, and how many rows came before the
        magnitudes. The shape check on the way back in cannot see either:
        splitting the ladder into a band and a place inside it keeps the row
        count identical and changes what every one of those rows means, and
        so did the encoder that cut an observation one flag in when gifting
        had put two there. Weights written under one are nonsense under the
        other, and nothing about their shape says so.
        """
        return {"ladder": np.array(cfg.ladder_split(), dtype=np.int64),
                "flags": np.array(cfg.flag_inputs(), dtype=np.int64)}

    @staticmethod
    def check_checkpoint(cfg: SimConfig, blob: Any) -> None:
        # `in` rather than .files: a checkpoint arrives here as an npz or as a
        # plain dict of arrays, and only one of those has a .files.
        saved = tuple(int(v) for v in blob["ladder"]) if "ladder" in blob else None
        if saved != cfg.ladder_split():
            raise ValueError(
                f"this checkpoint's magnitudes were encoded as "
                f"{saved or 'a single ladder'} and these settings encode them "
                f"as {cfg.ladder_split()} (band rows, rows within a band). "
                f"The rows are the same in number and not the same in "
                f"meaning, so the weights cannot be carried across.")
        # Written since the encoder reads the layout. Before that it always cut
        # after one flag, which only gifting made wrong.
        flags = int(blob["flags"]) if "flags" in blob else 1
        if flags != cfg.flag_inputs():
            raise ValueError(
                f"this checkpoint's brains read {flags} flag row(s) before the "
                f"magnitudes and these settings have {cfg.flag_inputs()}: it was "
                f"written before binary brains with gifting encoded the at-risk "
                f"flag as a flag, so its weights mean something else now.")

    # The ladder the magnitudes are spread across. It used to start below zero
    # because the noise and message inputs ran a little under it — they are not
    # on the ladder any more, and everything that is left is log1p of a count
    # or a quantile of one, so nothing can be negative. Three of sixteen rungs
    # sat under zero where nothing could ever reach them.
    #
    # Twelve at the top is about 160,000 tokens held by one agent.
    INPUT_LOW = 0.0
    INPUT_HIGH = 12.0

    def band_width(self) -> float:
        bands, _ = self.cfg.ladder_split()
        return (self.INPUT_HIGH - self.INPUT_LOW) / bands

    def thresholds(self) -> np.ndarray:
        """
        The band ladder: the lower edge of each stretch of the range.

        Edges, not points spread across the range — a band covers everything
        from its own edge up to the next one, and the last one takes the top.
        Reporting linspace here instead described a ladder the encoder was not
        using, which is a fine way to debug the wrong thing.
        """
        bands, _ = self.cfg.ladder_split()
        return self.INPUT_LOW + np.arange(bands, dtype=np.float64) * self.band_width()

    def fine_thresholds(self) -> np.ndarray:
        """The ladder inside one band, in units of that band's width."""
        _, within = self.cfg.ladder_split()
        return np.linspace(0.0, 1.0, within, dtype=np.float64)

    def layer_sizes(self) -> List[int]:
        # Every magnitude became `brain_bits` of them. The rest were already
        # bits and stay one row each.
        cfg = self.cfg
        return [cfg.binary_rows()] + list(cfg.hidden_layers) + [cfg.n_outputs()]

    def _allocate(self, rng: np.random.RandomState) -> None:
        sizes = self.layer_sizes()
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            # Two in three weights start at zero. A layer of mostly -1 and +1
            # saturates: with hundreds of inputs the sum is far from its
            # threshold whatever any single input does, and nothing the agent
            # sees can move it.
            draw = rng.random(size=(fan_out, fan_in))
            weights = np.zeros((fan_out, fan_in), dtype=np.int8)
            weights[draw < 1.0 / 6.0] = -1
            weights[draw > 5.0 / 6.0] = 1
            self.weights.append(weights)
            self.biases.append(np.zeros((fan_out, 1), dtype=np.int8))

    def encode(self, x: np.ndarray) -> np.ndarray:
        """
        Spread each magnitude across its ladder, and pass the rest straight in.

        Only the tokens, degrees and quantiles are magnitudes. The is-self
        flag, the messages and the noise are already 0 or 1 in a binary world,
        and laddering them spent sixteen rows apiece to say one thing — the
        ladder covers roughly -2 to 12, so a value that never leaves 0 to 1
        could only ever reach its bottom rung. Measured before this: three
        hundred of the eight hundred and sixty-four rows in the first layer
        were permanently zero, carrying weights that were mutated for the whole
        of a run and could never affect anything.
        """
        cfg = self.cfg
        a = np.asarray(x, dtype=np.float64)
        if a.ndim == 1:
            a = a.reshape(-1, 1)

        # Cut where the layout says. It used to be cut at a constant one flag,
        # which was right until gifting added a second: the at-risk flag was
        # then laddered as if it were a magnitude, and the last magnitude went
        # in unladdered — the same number of rows, so nothing noticed.
        kinds = cfg.input_kinds()
        flags = a[kinds["flag"]]
        scale = a[kinds["magnitude"]]
        rest = a[kinds["bit"]]

        bands, _within = cfg.ladder_split()
        step = self.band_width()

        # Which band, and where inside it. Clipped at the top so a value above
        # the range lands in the last band, fully, rather than wrapping.
        placed = (scale - self.INPUT_LOW) / step
        band = np.clip(np.floor(placed), 0, bands - 1)
        within = np.clip(placed - band, 0.0, 1.0)

        coarse = (band[:, None, :] >= np.arange(bands)[None, :, None])
        fine = (within[:, None, :] >= self.fine_thresholds()[None, :, None])

        # Both fields of one magnitude sit together, so a unit reading a
        # contiguous run of rows is reading one quantity.
        pair = np.concatenate([coarse, fine], axis=1)
        ladder = pair.reshape(scale.shape[0] * cfg.brain_bits, a.shape[1])

        return np.vstack([flags, ladder, rest]).astype(np.int32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        a = self.encode(x)
        last = len(self.weights) - 1
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = W.astype(np.int32) @ a + b.astype(np.int32)
            if i == last:
                # The count itself, so proportions downstream mean something.
                return z.astype(np.float64)
            # On when the count clears zero. Exactly zero counts as off, so the
            # rule is decided rather than left to whichever way a tie falls.
            a = (z > 0).astype(np.int32)
        return a.astype(np.float64)

    def mutate(self, brain_id: int, rng: np.random.RandomState, certain: bool = False) -> bool:
        """
        A weight steps to a neighbouring value rather than being redrawn.

        Redrawing from -1, 0, +1 outright looked like the obvious thing and was
        far too violent: measured against the float brain's jitter, which moves
        a weight about a sixth of the spread of its layer, a redraw moved it
        twice the spread — thirteen times as far. At the same mutation_sparsity
        every child was substantially brain-damaged, and populations died out
        in five runs of nine.

        Stepping by one keeps the same sparsity meaning roughly the same thing
        in both representations: a small move in genotype space rather than a
        teleport. A weight already at an end sometimes stays there, which makes
        the extremes slightly stickier than the middle — the discrete analogue
        of a jitter that cannot push a value past its range.
        """
        cfg = self.cfg
        if not certain and rng.random() > cfg.mutation_probability:
            return False

        fraction = float(np.clip(cfg.mutation_sparsity, 0.0, 1.0))
        if fraction <= 0.0:
            return False

        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            self.weights[i] = self._redraw(W, fraction, rng)
            # Thresholds move by one step at a time, and are held in a range
            # where they can still be reached by a plausible count.
            picked = rng.random(b.shape) < fraction
            step = rng.choice(np.array([-1, 1], dtype=np.int8), size=b.shape)
            limit = np.int8(min(127, max(1, W.shape[1] // 4)))
            self.biases[i] = np.clip(b + picked * step, -limit, limit).astype(np.int8)

        self.parent_brain_id = self.brain_id
        self.brain_id = brain_id
        return True

    @staticmethod
    def _redraw(M: np.ndarray, fraction: float, rng: np.random.RandomState) -> np.ndarray:
        """Nudge a sparse subset one step along -1, 0, +1, and no further."""
        picked = rng.random(M.shape) < fraction
        step = rng.choice(np.array([-1, 1], dtype=np.int8), size=M.shape)
        stepped = np.clip(M.astype(np.int16) + picked * step, -1, 1)
        return stepped.astype(np.int8)


#: Every kind a brain can be, by the name a configuration uses.
BRAIN_KINDS = {
    "float": Brain,
    "float16": Float16Brain,
    "binary": BinaryBrain,
}


def make_brain(cfg: SimConfig, brain_id: int,
               rng: Optional[np.random.RandomState] = None) -> Brain:
    """The brain this configuration asks for, with weights drawn from `rng` if given."""
    return BRAIN_KINDS[cfg.brain_kind](cfg, brain_id, rng)


def brain_shape(cfg: SimConfig) -> Dict[str, Any]:
    """
    What a brain of this configuration is, before one is built: its layers,
    what its weights cost, and the seed graph it starts on.

    Read off an unallocated brain rather than worked out again. The new-run
    form did work it out again, in JavaScript, and fell behind the engine as
    soon as gifting added an input and six outputs.
    """
    brain = make_brain(cfg, 0)
    sizes = brain.layer_sizes()
    return {
        "inputs": cfg.n_inputs(),
        "firstLayer": sizes[0],
        "outputs": sizes[-1],
        "weights": sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:])),
        "bytesPerWeight": np.dtype(brain.dtype).itemsize,
        "agents": cfg.resolved_n(),
        "neighbours": cfg.resolved_k(),
    }


def stream_seed(cfg: SimConfig) -> Optional[int]:
    """The run's seed as a random stream takes it: any integer, folded to 32 bits."""
    return None if cfg.seed is None else int(cfg.seed) % (2 ** 32)


class GraphOfLife:
    #: Whether this world plays the pilots' rules (SimConfig.proto). This one does not:
    #: gol_proto's world does, and a run that asks for them is refused here, not run without.
    PLAYS_PROTO = False

    def __init__(self, G_init: nx.Graph | None, cfg: SimConfig, _empty: bool = False) -> None:
        if cfg.proto and not self.PLAYS_PROTO:
            raise ValueError(f"this world does not play the pilots' rules ({', '.join(sorted(cfg.proto))}): "
                             "gol_proto's does")
        self.cfg = cfg
        # Every draw this world makes comes from here and from nowhere else.
        # It used to be numpy's one global stream, which every world in a
        # process shares: the server runs simulations as threads of one
        # process, so two of them running at once drew from, and reseeded,
        # the same stream, and neither could be reproduced from its seed. A
        # RandomState seeded the same way is the same stream the global one
        # was, so a run on its own is exactly the run it always was.
        self.rng = np.random.RandomState(stream_seed(cfg))
        self.kind = BRAIN_KINDS[cfg.brain_kind]
        self.heads = build_heads(cfg)
        # Asked for on every look a control run takes; the layout is worked
        # out once rather than each time.
        self.output_rows = cfg.n_outputs()
        self.G = nx.Graph()
        self.next_agent_id = 0
        self.next_brain_id = 1
        self.iteration = 0
        # Under pool = family, each living genotype's family tag: a copy keeps
        # its genotype and so its tag; a mutated brain starts a family of its
        # own with chance tag_rate, else stays in its parent's.
        self.tag_of: Dict[int, int] = {}
        # Under locks, each living genotype's lock and key, strings of bits; a
        # genotype not named has the founders' empty lock and key.
        self.lock_of: Dict[int, str] = {}
        self.key_of: Dict[int, str] = {}

        self.tokens: Dict[int, int] = {}
        self.brains: Dict[int, Brain] = {}
        self.messages: Dict[int, Dict[int, List[float]]] = {}
        # Set to a callable to be offered a snapshot at each step of a phase.
        # Nothing in the engine sets it; see tools/record_explain_run.py.
        self.on_step = None
        self.parent_of: Dict[int, int] = {}
        # The iteration each agent came into existence, so its age can be read
        # off directly. The node id was standing in for this — ids are handed
        # out in order, so a low one means old — but an ordinal is not a
        # duration: it cannot say how many iterations an agent has lasted, and
        # it cannot be compared between two runs.
        self.born_at: Dict[int, int] = {}

        # What the senses remember (sense_time, sense_last_game, sense_gifts):
        # whether the phase under way is the game; of the last game, each node's
        # tokens before it, every stake as (staker, node) -> tokens, and each
        # node's winner; of the last reproduction, every gift paid as
        # (giver, taker) -> tokens. Kept by node, like tokens, and filled only
        # under the sense that reads it.
        self._in_game = False
        self.last_before: Dict[int, int] = {}
        self.last_stakes: Dict[Tuple[int, int], int] = {}
        self.last_won: Dict[int, int] = {}
        self.last_gifts: Dict[Tuple[int, int], int] = {}

        # Under record_lines, each agent's line of descent (LINE_COUNTS): its
        # counts since the world began, then the same at the last kept world;
        # and the world's own counts (LINE_WHOLE), the chance a copy, or a
        # brain in a game, is changed.
        self.lines: Dict[int, List[int]] = {}
        self.line_whole: List[int] = [0] * len(LINE_WHOLE)
        self._mixed_new = False
        self._line_newborns: Dict[int, bool] = {}

        # Phases run, counted straight through rather than per iteration, so
        # "the last two phases" is arithmetic rather than a special case at the
        # boundary between one iteration and the next.
        self.phase_count = 0
        # For each connection, the phase in which tokens last crossed it —
        # keyed by the edge with its ends sorted, the same key the prune uses.
        # Creating a connection stamps it with the current phase, so a
        # newborn's links count as active and cannot be pruned before anyone
        # has had a chance to use them.
        self.edge_active_at: Dict[Tuple[int, int], int] = {}
        # Under link_search "walk", the node each searching agent's scout stands
        # on. Only agents whose scout is out are in it, which is why it is not
        # one of the books.
        self.scouts: Dict[int, int] = {}
        # Under mix_mates = parents, the agents with a living child as of the
        # phase's first birth, and those who have had one since; worked out
        # again in each phase from the world itself, so it is not kept.
        self._parents_at, self._parents = -1, set()
        # Under buy_life, the iteration whose life the old last paid for: they
        # pay at the first cleanup of an iteration and are spared at the second.
        # A world restored from a checkpoint begins an iteration, so it is not kept.
        self._life_paid_at = -1
        # Under link_upkeep, the iteration each connection was last paid for, or
        # made in — keyed like edge_active_at, and kept in checkpoints with it.
        self.edge_paid_at: Dict[Tuple[int, int], int] = {}
        # Each of these lives inside one phase, so none is kept: under mate_pays
        # the mate of the birth under way and what each mate of the phase owes;
        # under upkeep_to = estate the upkeep paid into the estate of the dead;
        # and the links the phase let lapse, across which a local estate may
        # still flow to the living.
        self._mate_of_birth: Optional[int] = None
        self._dues_of_mates: List[Tuple[int, int, int]] = []
        self._upkeep_pool = 0
        self._lapsed: List[Tuple[int, int]] = []
        # The world's books. Its tokens are a fixed sum only while nothing comes
        # in or goes out; with a source, a sink, tokens_created_per_phase or a
        # resurrection they are not. So the world keeps what it held when it
        # began (or was restored) and every token that has come in or gone out
        # since, and what it holds is always the first, plus the second, less
        # the third (`tokens_held`, `tokens_booked`).
        self.tokens_start = 0
        self.tokens_in = 0
        self.tokens_out = 0
        # Under source = node, the node tokens come in on, or None once it is lost.
        self.source: Optional[int] = None
        # Under islands, the island each node belongs to. The nodes of one
        # island hold one brain between them: self.brains names the same object
        # for each. An island keeps its id for as long as it has a node, and
        # ids are never used twice.
        self.island_of: Dict[int, int] = {}
        self.next_island_id = 0
        # What each island is as a whole, as the brains see it: measured with
        # the other features at the start of a phase (_measure_islands).
        self._island_view: Dict[int, Tuple[float, ...]] = {}
        # How many children of this phase became islands of their own.
        self._islands_born = 0

        if _empty:
            return

        # Relabel the seed graph to dense integer agent ids.
        old2new: Dict[Any, int] = {}
        for n in G_init.nodes():
            old2new[n] = self.next_agent_id
            self.G.add_node(self.next_agent_id)
            self.next_agent_id += 1
        # The seed graph is built before any phase has run, so it is stamped
        # with the first phase that will — not with the count as it stands.
        # Stamped with the count, every one of these arrives already a phase
        # stale, and a run whose accounting falls due after reproduction and
        # judges a single phase cut the entire seed graph at the end of its
        # first reproduction, before one token had ever been sent across it.
        for u, v in G_init.edges():
            self._add_edge(old2new[u], old2new[v], when=self._first_unrun_phase())

        share = cfg.total_tokens // self.G.number_of_nodes()
        # Under islands the founders are grouped first, and each group starts
        # with one brain; else every founder has a brain of its own.
        founding = self._found_islands() if cfg.islands else {}
        for aid in self.G.nodes():
            self._register_agent(aid, share, founding[aid] if cfg.islands else self._new_brain(), NO_PARENT)

        # Hand any rounding remainder to the founders so the count is exact.
        self._settle_remainder()
        if cfg.link_token:
            self._pay_for_seed_links()
        self.tokens_start = self.tokens_held()
        # The source starts on the first founder's node: the lowest id.
        if cfg.source == "node":
            self.source = min(self.G.nodes())

    # ------------------------------------------------------------------------
    # Identity helpers
    # ------------------------------------------------------------------------

    @property
    def _books(self) -> Tuple[Dict[int, Any], ...]:
        """
        The per-agent dicts, which mean anything only while they agree on their
        keys. Every write to any of them goes through _register_agent and every
        removal through _forget_agent, so a sixth book is this line, that one,
        and nothing else.
        """
        return (self.tokens, self.brains, self.messages,
                self.parent_of, self.born_at, self.lines)

    def tokens_held(self) -> int:
        """Every token in the world now: what the agents hold, and under link_token one on every link."""
        return int(sum(self.tokens.values())) + (self.G.number_of_edges() if self.cfg.link_token else 0)

    def tokens_booked(self) -> int:
        """What the books say the world holds: what it began with, plus what came in, less what went out."""
        return self.tokens_start + self.tokens_in - self.tokens_out

    def _keeps_books(self) -> bool:
        """Whether tokens may come in or go out in play, so that checkpoints carry the books."""
        return (self.cfg.source != "off" or self.cfg.sink != "off"
                or self.cfg.tokens_created_per_phase != 0)

    def _register_agent(self, aid: int, tokens: int, brain: Brain, parent: int,
                        born: int | None = None) -> None:
        """
        Everything an agent needs in order to exist, in one place.

        An agent can appear in four ways — a founder, a newborn, a
        resurrection, a restored checkpoint — and each used to fill the books
        inline, so adding one book meant finding all four, and missing one left
        an agent the rest of the engine believes in and that book has never
        heard of. This is the only place any of them is written.

        Birth time defaults to the clock, which is why a founder needs no
        special case: it is registered while `iteration` still reads zero. A
        restore passes the birth it read, since it runs before the clock is
        set and would otherwise call every agent a founder.
        """
        self.tokens[aid] = tokens
        self.brains[aid] = brain
        self.messages[aid] = {}
        self.parent_of[aid] = parent
        self.born_at[aid] = self.iteration if born is None else born
        if self.cfg.record_lines:
            self.lines[aid] = [0] * (2 * len(LINE_COUNTS))

    def _forget_agent(self, aid: int) -> None:
        """The other half of _register_agent: leave nothing behind."""
        for book in self._books:
            book.pop(aid, None)
        self.scouts.pop(aid, None)
        self.island_of.pop(aid, None)

    # ------------------------------------------------------------------------
    # Agent islands
    # ------------------------------------------------------------------------

    def _new_island(self) -> int:
        """A fresh island id. Ids are handed out in order and never used twice."""
        island = self.next_island_id
        self.next_island_id += 1
        return island

    def _found_islands(self) -> Dict[int, Brain]:
        """
        Group the founders into islands, and give each island one new brain.

        The seed graph's nodes are taken in a random order. One that is in no
        island yet founds one, with those of its neighbours that are in none:
        so an island starts as a node and what is left of its neighbourhood,
        joined through that node, and its size comes from the seed graph alone.
        Returns each node's brain, the same object for the nodes of an island.
        """
        nodes = sorted(self.G.nodes())
        brains: Dict[int, Brain] = {}
        for i in self.rng.permutation(len(nodes)):
            u = nodes[int(i)]
            if u in self.island_of:
                continue
            island, brain = self._new_island(), self._new_brain()
            for v in [u] + [v for v in sorted(self.G.neighbors(u)) if v not in self.island_of]:
                self.island_of[v] = island
                brains[v] = brain
        return brains

    def islands(self) -> Dict[int, List[int]]:
        """Every island's nodes, in the order of their ids."""
        members: Dict[int, List[int]] = {}
        for u in sorted(self.G.nodes()):
            members.setdefault(self.island_of[u], []).append(u)
        return members

    def _island_brains(self) -> List[Brain]:
        """One brain for each island, in the order of the islands' ids."""
        members = self.islands()
        return [self.brains[members[island][0]] for island in sorted(members)]

    def _measure_islands(self) -> Dict[int, Tuple[float, ...]]:
        """
        What each island is as a whole, in the order of ISLAND_VIEW: its
        tokens, its nodes, and how many foreign islands and foreign nodes it
        touches, each log-scaled like every other magnitude a brain reads.

        Every node of an island reads the same four numbers at once, however
        far apart the nodes are: this is the one thing a brain sees that is
        not its own neighbourhood.
        """
        of = self.island_of
        held: Dict[int, int] = {}
        size: Dict[int, int] = {}
        islands_near: Dict[int, set] = {}
        nodes_near: Dict[int, set] = {}
        for u in self.G.nodes():
            i = of[u]
            held[i] = held.get(i, 0) + max(0, int(self.tokens.get(u, 0)))
            size[i] = size.get(i, 0) + 1
            for v in self.G.neighbors(u):
                if of[v] != i:
                    islands_near.setdefault(i, set()).add(of[v])
                    nodes_near.setdefault(i, set()).add(v)
        return {i: (float(np.log1p(held[i])), float(np.log1p(size[i])),
                    float(np.log1p(len(islands_near.get(i, ())))),
                    float(np.log1p(len(nodes_near.get(i, ())))))
                for i in size}

    def _child_of_island(self, child: int, parent: int, candidates: List[int]) -> Brain:
        """
        Which island a newborn belongs to, and the brain it then holds (the
        switch `births`).

        joined: it is a new node of its parent's island and holds the island's
        brain. If it is not linked to the island, the cleanup splits it off
        like any other part. mutant: its brain is its parent's, copied and
        mutated (or mixed) as at any birth; if that left it the parent's
        genotype it is a node of the island, and else a new island of one
        node. always: a new island of one node, whatever its copy is. Under
        `mutation` = split no copy is changed at a birth.
        """
        births, own = self.cfg.island("births"), self.brains[parent]
        if births != "joined":
            brain = self._inherit(parent, candidates)
            if self.cfg.island("mutation") != "split":
                self._mutate_brain(brain)
            if births == "always" or brain.brain_id != own.brain_id:
                self.island_of[child] = self._new_island()
                self._islands_born += 1
                return brain
        self.island_of[child] = self.island_of[parent]
        return own

    def _island_winner(self, v: int, offers: Dict[int, int],
                       revolts: Dict[int, int]) -> Tuple[int, float, bool, int]:
        """
        Who takes node `v` under islands, given every stake placed on it.

        Under `stakes` = alone every node's stake counts for itself, as in a
        world without islands, and v goes to the island of the node that wins
        it. Else the stakes of one island's nodes count as one offer, and so do the
        tokens they flag as revolutionary. If only v's own island staked on
        it there is no contest: the tokens have moved inside the island. Else
        the islands contest the node by the world's own rule, with the islands
        in the place of the stakers: the largest offer or a coalition that
        outweighs it, or a lottery; under incumbency the offer of v's own
        island counts that many times over.

        Returns (a node to name as the winner, the largest offer, whether a
        revolution won, the island that takes v). The node is v itself when
        its island keeps it, and else the winning island's largest staker on
        v, the lowest id among equals.
        """
        of = self.island_of
        own = of[v]
        if self.cfg.island("stakes") == "alone":
            # Each node's stake for itself, as in a world without islands; the
            # node goes to the island of the node that wins it.
            if self.cfg.contest == "lottery":
                winner, most, by_revolt = self._lottery(self._weighed(v, offers))
            else:
                winner, most, by_revolt = self._resolve_winner(
                    self._weighed(v, self._claims(offers, revolts)), revolts, self.rng,
                    heads=self.cfg.wealth_guard == "heads")
            return (v if of[winner] == own else winner), most, by_revolt, of[winner]
        stakes: Dict[int, float] = {}
        lead: Dict[int, int] = {}
        for u in sorted(offers):
            i = of[u]
            stakes[i] = stakes.get(i, 0) + offers[u]
            if i not in lead or offers[u] > offers[lead[i]]:
                lead[i] = u
        if len(stakes) == 1 and own in stakes:
            return v, stakes[own], False, own

        flagged: Dict[int, int] = {}
        for u in sorted(revolts):
            flagged[of[u]] = flagged.get(of[u], 0) + revolts[u]
        claims = self._claims(stakes, flagged)
        h = self.cfg.incumbency
        if h != 1.0 and own in claims:
            claims = {**claims, own: claims[own] * h}
        if self.cfg.contest == "lottery":
            island, most, by_revolt = self._lottery(claims)
        else:
            island, most, by_revolt = self._resolve_winner(
                claims, flagged, self.rng, heads=self.cfg.wealth_guard == "heads")
        return (v if island == own else lead[island]), most, by_revolt, island

    def _settle_islands(self) -> int:
        """
        After a cleanup, split every island that is no longer in one piece.

        An island is in one piece while each of its nodes can be reached from
        every other through its own nodes. Lost links, dead nodes and nodes
        another island took can leave it in several parts. One part stays the
        island and keeps the brain: under `keeps` = nodes the one with most
        nodes, between equals the one holding most tokens; under `keeps` =
        tokens the other way round; and between parts equal in both, a draw.
        Every other part becomes an island of its own, with a copy of the
        brain that is changed for certain, or (`split` = chance) with the
        chance a child's brain has.

        Returns how many islands were made this way.
        """
        of = self.island_of
        adj = self.G.adj
        made = 0
        members = self.islands()
        for island in sorted(members):
            nodes = members[island]
            if len(nodes) < 2:
                continue
            # The island's parts, each in the order of its ids, by a walk that
            # never leaves the island.
            seen: set = set()
            parts: List[List[int]] = []
            for start in nodes:
                if start in seen:
                    continue
                seen.add(start)
                part, stack = [start], [start]
                while stack:
                    for w in adj[stack.pop()]:
                        if w not in seen and of.get(w) == island:
                            seen.add(w)
                            part.append(w)
                            stack.append(w)
                parts.append(sorted(part))
            if len(parts) < 2:
                continue
            weight = [(len(part), sum(int(self.tokens.get(u, 0)) for u in part)) for part in parts]
            if self.cfg.island("keeps") == "tokens":
                weight = [(held, size) for size, held in weight]
            best = max(weight)
            tied = [k for k, w in enumerate(weight) if w == best]
            keeps = tied[self.rng.randint(len(tied))] if len(tied) > 1 else tied[0]
            brain = self.brains[nodes[0]]
            for k, part in enumerate(parts):
                if k == keeps:
                    continue
                copy = self._copy_brain(brain)
                self._mutate_brain(copy, certain=self.cfg.island("split") == "changed")
                fresh = self._new_island()
                for u in part:
                    of[u] = fresh
                    self.brains[u] = copy
                made += 1
        return made

    def _secede(self) -> int:
        """
        `mutation` = node: after a game every node's copy of its island's
        brain may change, with the world's chance of it. A node whose copy
        changed leaves: it is a new island of one node, with that copy. An
        island of one node changes where it is. Returns how many nodes left.
        """
        left = 0
        members = self.islands()
        for island in sorted(members):
            nodes = members[island]
            brain = self.brains[nodes[0]]
            if len(nodes) == 1:
                self._mutate_brain(brain)
                continue
            for u in nodes:
                copy = self._copy_brain(brain)
                self._mutate_brain(copy)
                if copy.brain_id != brain.brain_id:
                    self.island_of[u] = self._new_island()
                    self.brains[u] = copy
                    left += 1
        return left

    # ------------------------------------------------------------------------
    # Edge upkeep
    # ------------------------------------------------------------------------

    @staticmethod
    def _edge_key(u: int, v: int) -> Tuple[int, int]:
        """One key per connection, whichever end is named first."""
        return (int(u), int(v)) if u < v else (int(v), int(u))

    def _add_edge(self, u: int, v: int, when: Optional[int] = None) -> None:
        """
        Create a connection and mark it used.

        Stamping it with the current phase is what makes a new connection
        active by default. Judged on flow alone a newborn's links carry nothing
        in the phase they are made and would be pruned at the first accounting
        — reproduction would build a graph that the very next step tore down.

        `when` overrides that for connections which are not made *during* a
        phase. A connection built before the world starts running has not lived
        through any phase at all, and stamping it with the count as it stands
        would have it arrive already a phase stale.
        """
        if u == v:
            return
        self.G.add_edge(int(u), int(v))
        key = self._edge_key(u, v)
        self.edge_active_at[key] = self.phase_count if when is None else int(when)
        if self.cfg.link_upkeep != "off":
            # A new connection counts as paid for the iteration it is made in.
            self.edge_paid_at[key] = self.iteration

    def _first_unrun_phase(self) -> int:
        """
        The phase that will run next, which is the earliest one a connection
        existing right now could possibly be used in.

        A connection stamped with this survives its first accounting under
        every window and every schedule, and is judged from the second
        onwards. That is the whole of what "a connection cannot be cut before
        anybody has had a chance to use it" means, and it is needed wherever
        connections appear outside a running phase: the seed graph, and a
        checkpoint written before this was recorded.
        """
        return self.phase_count + 1

    def _drop_edges(self, edges) -> None:
        """Remove connections and forget their history in the same breath."""
        edges = list(edges)
        if not edges:
            return
        self.G.remove_edges_from(edges)
        for u, v in edges:
            key = self._edge_key(u, v)
            self.edge_active_at.pop(key, None)
            self.edge_paid_at.pop(key, None)

    def _make_link(self, maker: int, other: int) -> bool:
        """
        Make a connection in play, and say whether it was made.

        Under link_token a link holds one token, which its maker pays; a maker
        without a token makes no link. The seed graph, a restored checkpoint
        and a handover add their connections with _add_edge itself, since none
        of them makes a link in play: the founders pay for theirs afterwards,
        a checkpoint's were paid for when they were made, and a handed link
        moves with its token.
        """
        if self.cfg.link_token and maker != other and not self.G.has_edge(maker, other):
            if self.tokens.get(maker, 0) < 1:
                return False
            self.tokens[maker] -= 1
        self._add_edge(maker, other)
        return True

    def _lapse(self, edges: List[Tuple[int, int]]) -> None:
        """
        Let unused connections go, and remember them for the phase's cleanup: a
        local estate may still flow across a link that has just lapsed. Under
        link_token each gives its token to one of its two ends, drawn at
        random, in the order of the links so that a resumed run draws alike.
        """
        if self.cfg.link_token:
            for u, v in sorted(self._edge_key(u, v) for u, v in edges):
                end = (u, v)[self.rng.randint(2)]
                self.tokens[end] = self.tokens.get(end, 0) + 1
        self._lapsed.extend(self._edge_key(u, v) for u, v in edges)
        self._drop_edges(edges)

    def _release_links(self, doomed: set) -> None:
        """
        Under link_token, what the links of agents about to be removed held. A
        link to an agent that lives on gives its token to that agent; a link
        between two of the doomed gives it to one of them, drawn at random, to
        go with that one's estate. The links themselves go with the agents.
        """
        if not self.cfg.link_token:
            return
        for u, v in sorted({self._edge_key(u, v) for u in doomed for v in self.G.neighbors(u)}):
            if u in doomed and v in doomed:
                end = (u, v)[self.rng.randint(2)]
            else:
                end = v if u in doomed else u
            self.tokens[end] = self.tokens.get(end, 0) + 1

    def _pay_for_seed_links(self) -> None:
        """
        Under link_token the seed graph's links are paid like any other: one
        token each, from one of its two ends that has one, drawn at random.
        """
        for u, v in sorted(self._edge_key(u, v) for u, v in self.G.edges()):
            ends = [x for x in (u, v) if self.tokens.get(x, 0) > 0]
            if not ends:
                raise ValueError("too few tokens to pay for the seed graph's links under link_token")
            self.tokens[ends[self.rng.randint(len(ends))]] -= 1

    def _mark_flow(self, u: int, v: int) -> None:
        """Tokens crossed this connection in the current phase."""
        key = self._edge_key(u, v)
        if key in self.edge_active_at or self.G.has_edge(*key):
            self.edge_active_at[key] = self.phase_count

    def _window_phases(self) -> int:
        """How many phases back the accounting looks."""
        return self.cfg.INACTIVE_WINDOW[self.cfg.inactive_window]

    def _stale_edges(self) -> List[Tuple[int, int]]:
        """
        Connections that have carried nothing inside the window.

        The window ends at the current phase and reaches back one phase, or two
        when a whole iteration counts. An edge whose last activity — a crossing
        or its own creation — falls before that has lapsed. Under link_upkeep a
        link paid for this iteration stands whether or not anything crossed it,
        and under `paid_only` nothing else keeps one.
        """
        oldest = self.phase_count - self._window_phases() + 1
        upkeep = self.cfg.link_upkeep
        if upkeep == "paid_only":
            # Only a link paid for this iteration lives, used or not.
            stale = [self._edge_key(u, v) for u, v in self.G.edges()
                     if self.edge_paid_at.get(self._edge_key(u, v), -1) < self.iteration]
        else:
            stale = [self._edge_key(u, v) for u, v in self.G.edges()
                     if self.edge_active_at.get(self._edge_key(u, v), -1) < oldest]
            if upkeep == "paid_or_used":
                # Paying for a link is the other way to keep it.
                stale = [e for e in stale if self.edge_paid_at.get(e, -1) < self.iteration]
        return self._redundant(stale) if self.cfg.prune_needs else stale

    def _redundant(self, stale: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """
        Of the unused links, those whose ends stay joined without them.

        A link may lapse only if its two ends share at least prune_needs
        neighbours through links that are not lapsing too. Taken in order and
        against the links already let go, so two links that each looked
        redundant because of the other cannot both go. With one shared
        neighbour pruning can never cut the graph; with two it cannot even
        leave the ends hanging on a single agent.
        """
        need = self.cfg.prune_needs
        adj = self.G.adj
        # Each end's neighbours as a set, made once: the neighbours two ends
        # share are an intersection, not a walk along one end's links.
        neighbours: Dict[int, set] = {}

        def of(u: int) -> set:
            if u not in neighbours:
                neighbours[u] = set(adj[u])
            return neighbours[u]

        gone: set = set()
        out: List[Tuple[int, int]] = []
        for a, b in sorted(stale):
            shared = 0
            for c in of(a) & of(b):
                if self._edge_key(a, c) not in gone and self._edge_key(b, c) not in gone:
                    shared += 1
                    if shared >= need:
                        break
            if shared >= need:
                gone.add((a, b))
                out.append((a, b))
        return out

    def _prunes_after(self, phase: int) -> bool:
        """Whether the accounting falls due at the end of this phase."""
        return phase in self.cfg.PRUNE_AFTER[self.cfg.prune_after]

    def _age_of(self, aid: int) -> int:
        """
        Iterations lived. Indexed rather than fetched with a default, because
        every living agent was registered: a missing birth is a broken
        invariant and should say so instead of reporting a newborn.
        """
        born = self.born_at[aid]
        return UNKNOWN_BIRTH if born == UNKNOWN_BIRTH else self.iteration - born

    def _new_brain(self) -> Brain:
        brain = make_brain(self.cfg, self.next_brain_id, self.rng)
        self.next_brain_id += 1
        if self.cfg.pool == "family":
            self.tag_of[brain.brain_id] = brain.brain_id
        return brain

    def lock_and_key(self, node: int) -> Tuple[str, str]:
        """The lock and key of the genotype on `node`, under locks."""
        b = self.brains[node].brain_id
        return self.lock_of.get(b, ""), self.key_of.get(b, "")

    def _opens(self, u: int, v: int) -> bool:
        """Whether u's key opens v's lock (always, with locks off, or where u is v)."""
        return (not self.cfg.locks or u == v
                or opens(self.key_of.get(self.brains[u].brain_id, ""),
                         self.lock_of.get(self.brains[v].brain_id, "")))

    def _retag(self, old: int, new: int, edit: bool) -> None:
        """
        Under locks, genotype `new` takes the lock and key of `old`, and for
        `edit` changes one of the two, each as likely, by one of three edits,
        each as likely: a bit flipped, a bit added at the end, or the last bit
        dropped (an empty string gains a bit).
        """
        lock, key = self.lock_of.get(old, ""), self.key_of.get(old, "")
        if edit:
            which = self.rng.randint(2)
            bits = lock if which == 0 else key
            kind = self.rng.randint(3) if bits else 1
            if kind == 0:
                i = self.rng.randint(len(bits))
                bits = bits[:i] + ("1" if bits[i] == "0" else "0") + bits[i + 1:]
            elif kind == 1:
                bits += "01"[self.rng.randint(2)]
            else:
                bits = bits[:-1]
            lock, key = (bits, key) if which == 0 else (lock, bits)
        if lock:
            self.lock_of[new] = lock
        if key:
            self.key_of[new] = key

    def family(self, brain_id: int) -> int:
        """A genotype's family under pool = family: its tag, which a founder's own id starts."""
        return self.tag_of.get(brain_id, brain_id)

    def _same_side(self, u: int, v: int) -> bool:
        """Whether agents u and v pool their stakes: one genotype, or under pool = family one family."""
        a, b = self.brains[u].brain_id, self.brains[v].brain_id
        return a == b if self.cfg.pool == "genotype" else self.family(a) == self.family(b)

    def _copy_brain(self, source: Brain) -> Brain:
        # No id is allocated: copying does not make a new genotype.
        return source.copy()

    def _inherit(self, parent: int, candidates: List[int]) -> Brain:
        """
        The brain a newborn starts from, before it mutates: a copy of its
        parent's, or under mix_at_birth its parent's mixed with a mate's — one
        of the parent's neighbours, drawn at random; under mix_mates = parents,
        one with a living child of its own. A parent without such a neighbour
        has a copy.
        """
        brain = self.brains[parent]
        self._mate_of_birth = None
        if self.cfg.mix_at_birth:
            mates = [v for v in candidates[1:] if v != parent and self.G.has_node(v)]
            if self.cfg.mix_mates == "parents":
                parents = self._parents_now()
                mates = [v for v in mates if v in parents]
                parents.add(parent)          # the child about to be born makes it one
            if mates:
                self._mate_of_birth = mates[self.rng.randint(len(mates))]
                return self._mixed_brain(brain, self.brains[self._mate_of_birth])
        return self._copy_brain(brain)

    def _parents_now(self) -> set:
        """The agents with a living child: worked out at the phase's first birth, then kept up."""
        if self._parents_at != self.phase_count:
            self._parents = {p for p in (self.parent_of.get(c, NO_PARENT) for c in self.G.nodes())
                             if p != NO_PARENT}
            self._parents_at = self.phase_count
        return self._parents

    def _mixed_brain(self, brain: Brain, mate: Brain) -> Brain:
        """
        A brain mixed from `brain` and `mate`, a new genotype if the mixture
        is anything but `brain` again — as it is whenever the mate is a clone.
        """
        child = brain.mixed_with(mate, self.rng)
        if not child.same_weights(brain):
            child.parent_brain_id = brain.brain_id
            child.brain_id = self.next_brain_id
            self.next_brain_id += 1
            self._mixed_new = True
            if self.cfg.pool == "family":
                self.tag_of[child.brain_id] = self.family(brain.brain_id)
            if self.cfg.locks:
                self._retag(brain.brain_id, child.brain_id, edit=False)
        return child

    def _mutate_brain(self, brain: Brain, certain: bool = False) -> None:
        """Change a brain with the world's chance of it, or for `certain`; a changed brain is a new genotype."""
        old = brain.brain_id
        if (brain.mutate(self.next_brain_id, self.rng, certain=True) if certain
                else brain.mutate(self.next_brain_id, self.rng)):
            self.next_brain_id += 1
            if self.cfg.pool == "family":
                fresh = self.rng.random_sample() < self.cfg.tag_rate
                self.tag_of[brain.brain_id] = brain.brain_id if fresh else self.family(old)
            if self.cfg.locks:
                self._retag(old, brain.brain_id, edit=True)

    def _settle_remainder(self) -> None:
        """Give any integer-division leftover to random survivors."""
        deficit = self.cfg.total_tokens - sum(self.tokens.values())
        survivors = list(self.G.nodes())
        if deficit > 0 and survivors:
            draws = self.rng.multinomial(deficit, [1 / len(survivors)] * len(survivors))
            for u, extra in zip(survivors, draws):
                self.tokens[u] += int(extra)

    # ------------------------------------------------------------------------
    # Sensory manifold
    # ------------------------------------------------------------------------

    def _precompute_features(self) -> Tuple[
        Dict[int, float], Dict[int, List[int]], Dict[int, List[float]],
        Dict[int, List[float]], Dict[int, float], set
    ]:
        """
        Build every node-level feature once per phase, in O(N).

        Everything is log-scaled so the brain perceives orders of magnitude
        rather than raw counts — the difference between 10 and 20 tokens should
        not look like the difference between 10,000 and 10,010.
        """
        log_tokens = {u: np.log1p(max(0, val)) for u, val in self.tokens.items()}
        log_degrees = {u: np.log1p(float(self.G.degree[u])) for u in self.G.nodes()}

        # Sorted, and that matters more than it looks. These lists become the
        # columns of the matrix an agent reads its neighbours from, so their
        # order decides which output refers to whom. Taken straight from
        # networkx they came back in insertion order — the order edges happened
        # to be added over the run's history — which meant the same graph could
        # present its neighbours differently depending on how it was arrived at.
        # A checkpoint rebuilt from an edge list did exactly that, so resuming a
        # run silently continued a different one. By node id it is the same
        # ordering every time, however the graph was built.
        neighs = {u: sorted(self.G.neighbors(u)) for u in self.G.nodes()}

        q_tok: Dict[int, List[float]] = {}
        q_deg: Dict[int, List[float]] = {}
        for u, N in neighs.items():
            if not N:
                q_tok[u] = [0.0] * 6
                q_deg[u] = [0.0] * 6
                continue
            q_tok[u] = _six_quantiles(sorted(log_tokens[n] for n in N))
            q_deg[u] = _six_quantiles(sorted(log_degrees[n] for n in N))

        # Which connections would lapse if nothing more crossed them. Taken
        # once, here, before anything this phase has moved a token, so every
        # agent reads the same answer whatever order the loop reaches them in —
        # the same reason messages are delivered from an outbox.
        at_risk = set(self._stale_edges()) if self.cfg.allow_gifting else set()

        # Under islands, what each island is as a whole. Kept beside the
        # features, not among them, so that everything that reads those six
        # reads what it always read.
        if self.cfg.islands:
            self._island_view = self._measure_islands()

        return log_degrees, neighs, q_tok, q_deg, log_tokens, at_risk

    def _inputs(self, u: int, candidates: List[int], log_deg, q_tok, q_deg,
                log_tok, at_risk) -> np.ndarray:
        """
        What observer `u` senses of each candidate: one column per candidate,
        one row per input.

        Filled a row at a time across every candidate. Built a column at a
        time, each candidate copied the observer's own features again and
        made its own call for noise and its own array, and building the input
        was most of what an agent's look at its neighbours cost.
        """
        cfg = self.cfg
        m = cfg.message_amount
        rows = {name: slice(start, stop) for name, (start, stop, _) in cfg.input_layout().items()}
        # The prototype adds the rows after the noise itself; the engine's pools add one of their own.
        X = np.empty((rows["same_side"].stop if cfg.pool != "off" else rows["noise"].stop, len(candidates)))

        # Whether the candidate is the observer itself, and, with gifting,
        # whether the connection to it lapses unless something crosses it.
        # That second flag is only present when gifting is, because it is the
        # fact that turns a gift into a decision — and because a run keeps
        # the input width it was checkpointed with.
        X[rows["self"]] = [u == v for v in candidates]
        if cfg.allow_gifting:
            X[rows["at_risk"]] = [u != v and self._edge_key(u, v) in at_risk for v in candidates]
        if cfg.islands:
            # Another node of the observer's own island, and the island as a whole.
            mine = self.island_of[u]
            X[rows["same_island"]] = [v != u and self.island_of[v] == mine for v in candidates]
            theirs = np.array([self._island_view[self.island_of[v]] for v in candidates])
            for k, name in enumerate(ISLAND_VIEW):
                X[rows[name]] = self._island_view[mine][k]
                X[rows["its_" + name]] = theirs[:, k]

        # The senses, where they are on (gol_config, sense_*).
        if cfg.sense_time:
            X[rows["in_game"]] = float(self._in_game)
            X[rows["own_age"]] = np.log1p(max(0, self._age_of(u)))
        if cfg.sense_last_game:
            stakes, won = self.last_stakes, self.last_won
            X[rows["it_took_me"]] = [v != u and won.get(u) == v for v in candidates]
            X[rows["i_took_it"]] = [v != u and won.get(v) == u for v in candidates]
            X[rows["own_tokens_before"]] = np.log1p(self.last_before.get(u, 0))
            X[rows["its_stake_on_me"]] = np.log1p([stakes.get((v, u), 0) for v in candidates])
            X[rows["my_stake_on_it"]] = np.log1p([stakes.get((u, v), 0) for v in candidates])
        if cfg.locks:
            X[rows["key_opens_it"]] = [self._opens(u, v) for v in candidates]
            X[rows["its_key_opens_me"]] = [self._opens(v, u) for v in candidates]
        if cfg.sense_gifts:
            gifts = self.last_gifts
            X[rows["its_gift_to_me"]] = np.log1p([gifts.get((v, u), 0) for v in candidates])
            X[rows["my_gift_to_it"]] = np.log1p([gifts.get((u, v), 0) for v in candidates])

        # Tokens and degree, the observer's then the candidate's, then the six
        # quantiles of each over their neighbourhoods.
        X[rows["own_tokens"]] = log_tok.get(u, 0.0)
        X[rows["its_tokens"]] = [log_tok.get(v, 0.0) for v in candidates]
        X[rows["own_degree"]] = log_deg[u]
        X[rows["its_degree"]] = [log_deg[v] for v in candidates]
        X[rows["own_token_quantiles"]] = np.array(q_tok[u])[:, None]
        X[rows["its_token_quantiles"]] = np.array([q_tok[v] for v in candidates]).T
        X[rows["own_degree_quantiles"]] = np.array(q_deg[u])[:, None]
        X[rows["its_degree_quantiles"]] = np.array([q_deg[v] for v in candidates]).T
        # Under a step allocation the game's board has rows of its own, filled
        # only while its tokens are being placed (gol_rounds); anywhere else it
        # is empty.
        if "board" in rows:
            X[rows["board"]] = 0.0

        def msg(src: int, dst: int) -> List[float]:
            vec = self.messages.get(src, {}).get(dst)
            if vec is None:
                return [0.0] * m
            out = list(vec[:m])
            return out + [0.0] * (m - len(out))

        # What each of the two wrote to itself and to the other.
        X[rows["message_to_self"]] = np.array(msg(u, u))[:, None]
        X[rows["message_to_it"]] = np.array([msg(u, v) for v in candidates]).T
        X[rows["message_from_it"]] = np.array([msg(v, u) for v in candidates]).T
        X[rows["message_its_own"]] = np.array([msg(v, v) for v in candidates]).T

        # Noise of whatever kind this world's brains can read. Drawn candidate
        # after candidate, so a seed gives the same run it gave when each
        # column drew its own.
        X[rows["noise"]] = self.kind.draw_noise((len(candidates), cfg.random_input_amount),
                                                self.rng).T
        # Under pools, whether the candidate's stakes would count with the observer's.
        if cfg.pool != "off":
            X[rows["same_side"]] = [v != u and self._same_side(u, v) for v in candidates]
        return X

    def _observe(self, u: int, candidates: List[int], log_deg, q_tok, q_deg,
                 log_tok, at_risk) -> np.ndarray:
        """
        One forward pass scoring every candidate.

        Unless the world is running as a control, in which case the pass does
        not happen: the outputs are noise of the same shape and every decision
        downstream is taken from that. This is the one place a brain speaks, so
        it is the only place the control needs to touch — reproduction, linking,
        handover, messages and staking all read this array and none of them can
        tell the difference.
        """
        if self.cfg.random_decisions:
            return self.rng.standard_normal((self.output_rows, len(candidates)))
        X = self._inputs(u, candidates, log_deg, q_tok, q_deg, log_tok, at_risk)
        return self.brains[u].forward(X)

    def _note(self, step: str, marks: Optional[Callable[[], Dict[str, Any]]] = None,
              over: Optional[Dict[str, Any]] = None) -> None:
        """
        Offer a snapshot of the world partway through a phase.

        Off unless something sets `on_step`, and then it costs one call per
        step. A frame is only written at the end of a phase, which is the right
        grain for a viewer replaying a run and far too coarse for anything
        trying to explain the algorithm: reproduction, the cull, the staking
        and the conquest all land in the same frame and cannot be told apart.

        The shape handed over is deliberately the same one a frame uses — ids,
        tokens, edges — plus a bag of marks naming who did what. Anything that
        can produce that shape can drive the same picture, which is what keeps
        this useful to more than the one page it was written for.

        The marks come as a function, called only when something listens: a
        game's marks list every connection and every stake, and building them
        in every game of every run only to drop them cost every run that
        nobody watches. `over` is a snapshot taken earlier in the step, for a
        step whose picture is of the world as it was before it.
        """
        if self.on_step is None:
            return
        self.on_step({**(over or self._snapshot()),
                      "step": step,
                      "iteration": int(self.iteration),
                      "marks": marks() if marks else {}})

    def _snapshot(self) -> Dict[str, Any]:
        """The graph as it stands, in the shape a frame uses."""
        nodes = sorted(self.G.nodes())
        return {
            "ids": [int(u) for u in nodes],
            "tokens": [int(self.tokens.get(u, 0)) for u in nodes],
            "edges": [[int(a), int(b)] for a, b in self.G.edges()],
        }

    def _emit_messages(self, u: int, targets: List[int], Y: np.ndarray,
                       outbox: Dict[int, Dict[int, List[float]]]) -> None:
        """
        Write `u`'s message head to each observed target, into an outbox.

        Into an outbox and not straight into self.messages, because the loop
        that calls this is also reading self.messages. Writing live meant an
        agent observed partly with messages from last phase and partly with
        ones written moments earlier in this one, and which it got depended on
        where its id fell in the loop: 17% of all message reads in a phase were
        of values written earlier in that same phase. Low ids read stale
        signals, high ids read fresh ones, for no reason anybody chose. The
        outbox is delivered once the phase is over, so every agent reads the
        same generation of messages.
        """
        cfg = self.cfg
        if not cfg.exchange_messages or cfg.message_amount <= 0:
            return
        start = self.heads["MESSAGE_START"]
        rows = self.kind.speak(Y[start:start + cfg.message_amount, :])
        for j, v in enumerate(targets):
            outbox.setdefault(u, {})[int(v)] = rows[:, j].astype(float).tolist()
        # Under self_message = largest, what an agent writes to itself is the
        # largest, number by number, of what it writes to any of its candidates
        # (its own column is the first of them): news one column marks reaches
        # every neighbour, which reads what the agent wrote to itself.
        if cfg.self_message == "largest" and targets:
            outbox[u][int(u)] = rows.max(axis=1).astype(float).tolist()

    def _message_prepass(self, step: str, features) -> None:
        """
        A look that only talks, before the look that acts.

        Without it a phase is one pass — observe, speak, act — so the messages
        an agent acts on were written by its neighbours a phase ago, before the
        births, deaths and conquests since. It acts on a description of a graph
        that no longer exists.

        This runs the whole population through a forward pass whose only
        product is messages, delivers them, and leaves the acting pass to read
        a generation written from the graph as it stands. The acting pass still
        writes messages of its own afterwards; this adds a fresher generation
        rather than replacing the exchange.

        Everyone speaks here, including agents holding nothing. They are still
        present, their neighbours can still see them, and they still have
        something to say — the same rule the game phase has always used, and
        the reproduction phase's own acting pass does not, because that one
        skips anyone who cannot afford a child.
        """
        cfg = self.cfg
        if not (cfg.message_prepass and cfg.exchange_messages and cfg.message_amount > 0):
            return

        log_deg, neighs, q_tok, q_deg, log_tok, at_risk = features
        outbox: Dict[int, Dict[int, List[float]]] = {}
        for u in sorted(self.G.nodes()):
            targets = [u] + list(neighs[u])
            Y = self._observe(u, targets, log_deg, q_tok, q_deg, log_tok, at_risk)
            self._emit_messages(u, targets, Y, outbox)
        self._deliver_messages(outbox)
        self._note(step)

    def _deliver_messages(self, outbox: Dict[int, Dict[int, List[float]]]) -> None:
        """What was written this phase becomes what is read next."""
        if not outbox:
            return
        for u, notes in outbox.items():
            self.messages[u] = notes

    # ------------------------------------------------------------------------
    # Phase 1: Reproduction
    # ------------------------------------------------------------------------

    def reproduction_phase(self, record_decisions: bool) -> Dict[str, Any]:
        """
        Agents spend their own tokens to spawn children and choose the newborn's
        connections. No other topology change happens here.
        """
        if self.cfg.network == "fixed":
            return self._no_reproduction(record_decisions)
        decisions: List[Dict[str, Any]] = []
        handovers: List[Tuple[int, int, int]] = []
        gifts: List[Tuple[int, int, int]] = []
        upkeep: List[Tuple[int, int, float]] = []
        cuts: List[Tuple[int, int]] = []
        searches: List[Tuple[int, int]] = []
        outbox: Dict[int, Dict[int, List[float]]] = {}
        self.phase_count += 1
        self._lapsed = []
        self._islands_born = 0
        self._in_game = False
        line_start = self._line_start()
        # Captured before anything changes, so the viewer can express births and
        # deaths as a share of the population that actually faced this phase,
        # and show how much each agent gained or lost across it.
        nodes_before = self.G.number_of_nodes()
        tokens_before = dict(self.tokens)
        came_in = self._feed_source()
        features = self._precompute_features()
        # Nothing here depends on what anyone said, so the features are
        # measured once and both passes read the same ones.
        self._message_prepass("repro.messages", features)
        log_deg, neighs, q_tok, q_deg, log_tok, at_risk = features
        self._note("repro.observe")

        for u in sorted(self.G.nodes()):
            tokens_u = int(self.tokens.get(u, 0))
            if tokens_u <= 0:
                continue

            candidates = [u] + list(neighs[u])
            Y = self._observe(u, candidates, log_deg, q_tok, q_deg, log_tok, at_risk)
            self._emit_messages(u, candidates, Y, outbox)

            # How much of myself do I give away? Averaged over the whole view.
            frac = np.mean(Y[self.heads["REPRO_FRACTION"], :], axis=1)
            child_tokens = int(np.floor(_share_of_first(frac[0], frac[1]) * tokens_u))
            child_tokens = self._endowment(u, tokens_u, max(0, min(tokens_u, child_tokens)))

            if child_tokens >= 1:
                child_id, links = self._spawn_child(u, tokens_u, child_tokens,
                                                    candidates, Y)

                # Which of the parent's own connections move to the newborn.
                # Applied after every birth, so nobody's neighbour list changes
                # underfoot.
                given = self._choose_handovers(u, child_id, candidates, Y)
                for v in given:
                    handovers.append((u, int(v), child_id))

                if record_decisions:
                    decisions.append({
                        "agent": int(u),
                        "tokens_before": tokens_u,
                        "invested": child_tokens,
                        "child": int(child_id),
                        "links": [int(v) for v in links],
                        "handed_over": [int(v) for v in given],
                    })

            # Gifts come out of whatever reproduction left, and are offered
            # whether or not there was a birth — an agent with nothing to spare
            # for a child may still have a connection worth keeping. Collected
            # rather than paid here, for the reason the handovers are: a
            # transfer that landed immediately would change what every agent
            # after this one sees, and which agents those are is an accident of
            # their ids.
            gifts.extend(self._choose_gifts(u, tokens_u - child_tokens,
                                            candidates, Y))
            upkeep.extend(self._choose_upkeep(u, candidates, Y))
            cuts.extend(self._choose_cuts(u, candidates, Y))
            spend = self._choose_search(tokens_u - child_tokens, Y)
            if spend:
                searches.append((int(u), spend))

        # Hand the chosen edges over: the child gains the connection, the parent
        # loses it. If the newborn was already wired to that neighbour by the
        # link decision, adding it again is a no-op — the graph holds an edge
        # once — so a handover can never leave a duplicate behind, only move
        # where the single edge is anchored.
        for parent, v, child in handovers:
            if not (self.G.has_node(child) and self.G.has_edge(parent, v)):
                continue
            # A handed link keeps its token; one that joins a link the child
            # already has to that neighbour leaves its token with the child.
            merged = self.G.has_edge(child, v)
            if child != v:
                self._add_edge(child, v)
            self._drop_edges([(parent, v)])
            if merged and self.cfg.link_token:
                self.tokens[child] = self.tokens.get(child, 0) + 1

        self._drop_edges(list(nx.selfloop_edges(self.G)))
        self._note("repro.born", lambda: {
            "born": [int(d["child"]) for d in decisions],
            "parents": [[int(d["agent"]), int(d["child"])] for d in decisions],
            "handed": [[int(p), int(v), int(c)] for p, v, c in handovers]})

        # Pay the gifts. A giver may have handed a connection to its newborn
        # since deciding, so the edge is checked rather than assumed — and a
        # gift that no longer has a connection to cross is not paid, because
        # what it was for was keeping that connection.
        paid: List[Tuple[int, int, int]] = []
        for giver, taker, amount in gifts:
            if not self.G.has_edge(giver, taker):
                continue
            amount = min(amount, int(self.tokens.get(giver, 0)))
            if amount < 1:
                continue
            self.tokens[giver] = int(self.tokens.get(giver, 0)) - amount
            self.tokens[taker] = int(self.tokens.get(taker, 0)) + amount
            self._mark_flow(giver, taker)
            paid.append((int(giver), int(taker), amount))
        if self.cfg.sense_gifts:
            self.last_gifts = {}
            for giver, taker, amount in paid:
                self.last_gifts[(giver, taker)] = self.last_gifts.get((giver, taker), 0) + amount
        self._note("repro.gifts", lambda: {"gifts": [[g, t, a] for g, t, a in paid]})

        # A mate pays its child once every birth of the phase is made, as the
        # gifts are; then the upkeep the agents chose, out of what is left.
        mate_paid = self._pay_mates()
        kept = self._pay_upkeep(upkeep)

        # Searches go out once the gifts have landed, so a searcher spends only
        # what it has left.
        proposals: List[Tuple[int, int, bool]] = []
        if self.cfg.link_search != "off":
            proposals = self._search_strangers(searches)
            self._note("repro.search", lambda: {
                "proposals": [[u, w, int(made)] for u, w, made in proposals]})

        # The links the agents chose to cut go first: what an agent cut is not
        # judged for being unused as well.
        cut_edges = self._cut_links(cuts)
        self._lapse(cut_edges)

        # The accounting may fall due here rather than after the game. When it
        # does, a gift paid moments ago is what keeps a connection standing.
        dead_edges = self._stale_edges() if self._prunes_after(1) else []
        self._lapse(dead_edges)
        self._note("repro.prune", lambda: {"cut": [[int(a), int(b)] for a, b in cut_edges + dead_edges]})

        self._deliver_messages(outbox)

        before = self._snapshot() if self.on_step else None
        alive_before = set(self.G.nodes())
        cleanup = self._cleanup_and_redistribute()
        self._note("repro.cleanup", lambda: {
            "removed": [int(u) for u in sorted(alive_before - set(self.G.nodes()))]},
            over=before)
        if self.cfg.source == "node":
            cleanup["tokensIn"] = came_in
        if self.cfg.islands:
            cleanup["islandSplits"] = self._settle_islands()
            cleanup["islandsBorn"] = self._islands_born

        payload = None
        if record_decisions:
            payload = {
                "births": decisions,
                "gifts": [[g, t, a] for g, t, a in paid],
                **({"proposals": [[int(u), int(w), bool(made)] for u, w, made in proposals]}
                   if self.cfg.link_search != "off" else {}),
                **({"upkeep": [[int(p), int(o)] for p, o in kept]}
                   if self.cfg.link_upkeep != "off" else {}),
                **({"mate_paid": [[int(m), int(c), int(a)] for m, c, a in mate_paid]}
                   if self.cfg.mate_pays else {}),
                # The links agents cut by their own choice (link_cut), which
                # are not among the pruned ones below.
                **({"cut": [[int(a), int(b)] for a, b in cut_edges]}
                   if self.cfg.link_cut != "off" else {}),
                # The prune can run here now, so a reproduction frame says what
                # it cut — an empty list on a run that settles up only after the
                # game. Whether this phase prunes at all is the run's
                # prune_after, not this field (decision_keys).
                "pruned_edges": [[int(a), int(b)] for a, b in dead_edges],
            }

        self._line_changes(line_start)
        return self._frame(phase=1, cleanup=cleanup, nodes_before=nodes_before,
                           tokens_before=tokens_before, decisions=payload)

    def _endowment(self, parent: int, tokens: int, wanted: int) -> int:
        """
        What a birth may actually take from a parent who wants to give `wanted`.

        Under the old rules, whatever was asked for: anything from one token up
        is a child. The rules added for open-ended evolution
        (book/pages/settings.md#rules-added-for-open-ended-evolution) can
        refuse a birth outright — a parent
        at its valence is crowded, and an endowment below min_child is no
        child — and keep_home leaves the parent its last token. Under
        child_floor = neighbours, neither is a child that would start poorer
        than the median holding of its parent's neighbours: a world grows only
        as rich as it is.
        """
        cfg = self.cfg
        if cfg.keep_home > 0:
            wanted = min(wanted, tokens - 1)
        if wanted < cfg.min_child:
            return 0
        if cfg.child_floor == "neighbours":
            held = [self.tokens.get(v, 0) for v in self.G.neighbors(parent)]
            if held and wanted < np.median(held):
                return 0
        if cfg.valence and self.G.degree(parent) >= cfg.valence:
            return 0
        return wanted

    def _spawn_child(self, parent: int, parent_tokens: int, child_tokens: int,
                     candidates: List[int], Y: np.ndarray) -> Tuple[int, List[int]]:
        """Create the newborn, wire it up, and debit the parent."""
        child_id = self.next_agent_id
        self.next_agent_id += 1
        self.G.add_node(child_id)
        self._mixed_new = False

        # The child inherits a mutated copy, or a mutated mixture; the parent
        # pays the full price.
        if self.cfg.islands:
            child_brain = self._child_of_island(child_id, parent, candidates)
        else:
            child_brain = self._inherit(parent, candidates)
            self._mutate_brain(child_brain)
        # Under islands the child is a new node of its parent's island if its
        # brain came out unchanged, and a new island if it did not.
        self._register_agent(child_id, child_tokens, child_brain, int(parent))
        if self.cfg.record_lines:
            self._line_of_birth(parent, child_id)
        self.tokens[parent] = parent_tokens - child_tokens
        if self.cfg.mate_pays and self._mate_of_birth is not None:
            self._dues_of_mates.append((int(self._mate_of_birth), int(child_id), int(child_tokens)))

        link_logits = Y[self.heads["LINK"], :]
        link_mode = Y[self.heads["LINK_MODE"], :]

        # The links space gives a newborn before it chooses any: its parent, and
        # some of its parent's neighbours. Drawn at random rather than by the
        # brain's liking, because a liking for the well-connected is
        # preferential attachment, and the pilots grew hubs of a third of the
        # world from it.
        linked: List[int] = self._birth_links(child_id, parent, candidates)

        valence = self.cfg.valence
        for col, v in enumerate(candidates):
            if v in linked:
                continue
            if valence and (self.G.degree(child_id) >= valence
                            or (self.G.has_node(v) and self.G.degree(v) >= valence)):
                continue
            if _choose_binary(link_logits[0, col], link_logits[1, col],
                              link_mode[0, col], link_mode[1, col], self.rng):
                if v != child_id and self.G.has_node(v) and self._make_link(child_id, v):
                    linked.append(v)

        return child_id, linked

    def _birth_links(self, child: int, parent: int, candidates: List[int]) -> List[int]:
        """Join a newborn to its parent and to birth_links of the parent's neighbours."""
        k = self.cfg.birth_links
        if not k:
            return []
        linked = [parent] if self._make_link(child, parent) else []
        others = [v for v in candidates if v != parent and v != child and self.G.has_node(v)]
        chosen = [others[i] for i in self.rng.permutation(len(others))[:k]] if others else []
        linked += [v for v in chosen if self._make_link(child, v)]
        return linked

    def _choose_gifts(self, u: int, purse: int, candidates: List[int],
                      Y: np.ndarray) -> List[Tuple[int, int, int]]:
        """
        Which neighbours `u` hands tokens to, and how many each receives.

        Read in the same three moves every other decision here uses: a fraction
        head says how much of the purse to give away at all, a pair of logits
        says yes or no to each neighbour, and a mode pair decides whether that
        pair is a probability or a plain maximum. The budget is then split
        across whoever was chosen in proportion to how strongly they were, by
        the same largest-remainder apportionment the Blotto stake uses, so no
        token is lost to rounding.

        Column zero is the agent looking at itself. There is no connection
        there and nothing to keep alive, so a gift to oneself is not a gift and
        is not offered.

        The purse is what reproduction left behind, which is what stops an
        agent promising the same tokens twice.
        """
        if not self.cfg.allow_gifting or purse < 1 or len(candidates) < 2:
            return []

        frac = np.mean(Y[self.heads["GIFT_FRACTION"], :], axis=1)
        budget = int(np.floor(_share_of_first(frac[0], frac[1]) * purse))
        budget = max(0, min(purse, budget))
        if budget < 1:
            return []

        logits = Y[self.heads["GIFT"], :]
        mode = Y[self.heads["GIFT_MODE"], :]

        cols: List[int] = []
        for col in range(1, len(candidates)):
            if _choose_binary(logits[0, col], logits[1, col],
                              mode[0, col], mode[1, col], self.rng):
                cols.append(col)
        if not cols:
            return []

        weights = np.array([max(0.0, float(logits[0, col] - logits[1, col]))
                            for col in cols])
        shares = _apportion(weights, budget)
        return [(int(u), int(candidates[col]), int(amount))
                for col, amount in zip(cols, shares) if amount > 0]

    def _choose_upkeep(self, u: int, candidates: List[int],
                       Y: np.ndarray) -> List[Tuple[int, int, float]]:
        """
        Which of its links `u` would pay a token to keep this iteration
        (link_upkeep): yes or no to each neighbour, read like the link decision,
        with how strongly it said yes, so that an agent short of tokens keeps
        the links it wants most. Column zero is the agent itself: no link there.
        """
        if self.cfg.link_upkeep == "off" or len(candidates) < 2:
            return []
        logits = Y[self.heads["UPKEEP"], :]
        mode = Y[self.heads["LINK_MODE"], :]
        wanted: List[Tuple[int, int, float]] = []
        for col in range(1, len(candidates)):
            if _choose_binary(logits[0, col], logits[1, col], mode[0, col], mode[1, col], self.rng):
                wanted.append((int(u), int(candidates[col]), float(logits[0, col] - logits[1, col])))
        return wanted

    def _choose_cuts(self, u: int, candidates: List[int], Y: np.ndarray) -> List[Tuple[int, int]]:
        """
        Which of its links `u` says it would cut this iteration (link_cut): yes
        or no to each neighbour, read like the link decision. Column zero is the
        agent itself: no link there.
        """
        if self.cfg.link_cut == "off" or len(candidates) < 2:
            return []
        logits = Y[self.heads["CUT"], :]
        mode = Y[self.heads["LINK_MODE"], :]
        return [(int(u), int(candidates[col])) for col in range(1, len(candidates))
                if _choose_binary(logits[0, col], logits[1, col], mode[0, col], mode[1, col], self.rng)]

    def _cut_links(self, said: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """
        The links that are cut by their ends' choice, in order: under `either`
        every link one of whose ends said so, under `both` those both ends
        named. A link handed on or gone since the choice is not there to cut.
        """
        votes: Dict[Tuple[int, int], set] = {}
        for u, v in said:
            votes.setdefault(self._edge_key(u, v), set()).add(u)
        need = 2 if self.cfg.link_cut == "both" else 1
        return [edge for edge in sorted(votes)
                if len(votes[edge]) >= need and self.G.has_edge(*edge)]

    def _pay_upkeep(self, wanted: List[Tuple[int, int, float]]) -> List[Tuple[int, int]]:
        """
        Pay the upkeep each agent chose: a token a link, the link it wanted most
        first, as far as its tokens go and never its last. A paid link is paid
        for this iteration; its token goes to the link's other end, or into the
        estate of the dead (upkeep_to). A link handed on or gone since the
        choice is not paid for. Paid in the order of the payers' ids, after
        every choice is made, as gifts are.
        """
        by_payer: Dict[int, List[Tuple[float, int]]] = {}
        for payer, other, strength in wanted:
            by_payer.setdefault(payer, []).append((-strength, other))
        paid: List[Tuple[int, int]] = []
        for payer in sorted(by_payer):
            for _, other in sorted(by_payer[payer]):
                if not self.G.has_edge(payer, other) or self.tokens.get(payer, 0) < 2:
                    continue
                self.tokens[payer] -= 1
                if self.cfg.upkeep_to == "end":
                    self.tokens[other] = self.tokens.get(other, 0) + 1
                else:
                    self._upkeep_pool += 1
                self.edge_paid_at[self._edge_key(payer, other)] = self.iteration
                paid.append((payer, other))
        return paid

    def _pay_mates(self) -> List[Tuple[int, int, int]]:
        """
        Under mate_pays, each mate of the phase pays its child what the parent
        gave it, as far as it can and never its last token. A mate or child
        gone since the birth pays or gets nothing.
        """
        dues, self._dues_of_mates = self._dues_of_mates, []
        paid: List[Tuple[int, int, int]] = []
        for mate, child, wanted in dues:
            if not (self.G.has_node(mate) and self.G.has_node(child)):
                continue
            amount = min(wanted, int(self.tokens.get(mate, 0)) - 1)
            if amount < 1:
                continue
            self.tokens[mate] -= amount
            self.tokens[child] = self.tokens.get(child, 0) + amount
            paid.append((mate, child, amount))
        return paid

    def _choose_search(self, purse: int, Y: np.ndarray) -> int:
        """
        How many steps an agent searches beyond its neighbours this iteration
        (link_search): the SEEK head's share of what reproduction left, read
        like the gift's fraction. In a jump each step costs a token, so this is
        also what it spends; a reach is a jump of as many steps, which cost
        nothing; a scout goes one step at most in an
        iteration, so there it says only whether to go on.
        """
        if self.cfg.link_search == "off" or purse < 1:
            return 0
        frac = np.mean(Y[self.heads["SEEK"], :], axis=1)
        spend = int(np.floor(_share_of_first(frac[0], frac[1]) * purse))
        if self.cfg.link_search == "walk":
            spend = min(spend, 1)
        return max(0, min(purse, spend))

    def _search_strangers(self, searches: List[Tuple[int, int]]) -> List[Tuple[int, int, bool]]:
        """
        Walk, pay, propose, and link where the rule for consent allows.

        Every searcher walks in turn, in the order of their ids: one token a
        step, paid to the agent the step enters, and never its last token —
        except in a reach, whose steps are free. In a jump or a reach the walk
        starts from home and a link is proposed where it ends;
        a scout (walk) goes on from where it stood, and may also be standing
        on someone without having stepped this iteration. A searcher proposes
        to a stranger only if its own ACCEPT head says yes to it; with mutual
        consent the stranger's must say yes too, and nobody at its valence is
        linked. A proposal, taken up or not, brings a scout home.
        """
        cfg = self.cfg
        walkers = dict(searches)
        if cfg.link_search == "walk":
            for u in self.scouts:
                walkers.setdefault(u, 0)
        if not walkers:
            return []
        # Measured again, since the births and the gifts have changed the world.
        features = self._precompute_features()
        proposals: List[Tuple[int, int, bool]] = []
        for u in sorted(walkers):
            here = self.scouts.get(u, u) if cfg.link_search == "walk" else u
            if not self.G.has_node(here):
                here = u                         # the agent its scout stood on is gone
            paid = cfg.link_search != "reach"
            steps = min(walkers[u], int(self.tokens[u]) - 1) if paid else walkers[u]
            for _ in range(max(0, steps)):
                step = self._search_step(u, here, features)
                if step is None:
                    break
                here = step
                if paid:
                    self.tokens[u] -= 1
                    self.tokens[here] += 1
            self.scouts.pop(u, None)
            stranger = here != u and not self.G.has_edge(u, here)
            if not stranger or not self._would_link(u, here, features):
                if cfg.link_search == "walk" and here != u:
                    self.scouts[u] = here        # nobody to propose to here: on next time
                continue
            agreed = cfg.link_consent == "forced" or self._would_link(here, u, features)
            room = not cfg.valence or (self.G.degree(u) < cfg.valence
                                       and self.G.degree(here) < cfg.valence)
            if agreed and room:
                self._make_link(u, here)
            # Recorded as the graph has it, which a link that has to be paid for may not.
            proposals.append((u, here, self.G.has_edge(u, here)))
        return proposals

    def _search_step(self, u: int, here: int, features) -> Optional[int]:
        """
        One step of `u`'s search on from `here`: to a neighbour drawn at random,
        or to the one `u` would most like a link with, ties drawn at random.
        """
        # Sorted, like every neighbourhood read here: a graph rebuilt from a
        # checkpoint lists a node's neighbours in another order.
        options = sorted(self.G.neighbors(here))
        if not options:
            return None
        if self.cfg.link_steering == "random":
            return options[self.rng.randint(len(options))]
        log_deg, _, q_tok, q_deg, log_tok, at_risk = features
        Y = self._observe(u, [u] + options, log_deg, q_tok, q_deg, log_tok, at_risk)
        liking = Y[self.heads["ACCEPT"], 1:]
        liking = liking[0] - liking[1]
        best = np.flatnonzero(liking == liking.max())
        return options[int(best[self.rng.randint(len(best))])]

    def _would_link(self, u: int, w: int, features) -> bool:
        """Whether `u`'s ACCEPT head says yes to a link with `w`, read like the link decision."""
        log_deg, _, q_tok, q_deg, log_tok, at_risk = features
        Y = self._observe(u, [u, w], log_deg, q_tok, q_deg, log_tok, at_risk)
        accept, mode = Y[self.heads["ACCEPT"], 1], Y[self.heads["LINK_MODE"], 1]
        return _choose_binary(accept[0], accept[1], mode[0], mode[1], self.rng)

    def _choose_handovers(self, parent: int, child: int,
                          candidates: List[int], Y: np.ndarray) -> List[int]:
        """
        Which of the parent's connections are handed to the newborn.

        Read exactly like the link decision: a pair of logits says yes or no,
        and a second pair decides whether that pair is read as a probability or
        as a plain maximum. Only the neighbour columns are considered — column
        zero is the parent looking at itself, and there is no edge there to give
        away.
        """
        if not self.cfg.allow_handover:
            return []

        logits = Y[self.heads["HANDOVER"], :]
        mode = Y[self.heads["HANDOVER_MODE"], :]

        given: List[int] = []
        for col in range(1, len(candidates)):
            v = candidates[col]
            if v == child:
                continue
            if _choose_binary(logits[0, col], logits[1, col], mode[0, col], mode[1, col],
                              self.rng):
                given.append(v)
        return given

    # ------------------------------------------------------------------------
    # Phase 2: Blotto
    # ------------------------------------------------------------------------

    def blotto_phase(self, record_decisions: bool) -> Dict[str, Any]:
        """
        Every agent spends its entire token pool bidding on itself and its
        neighbors. The winner of each node implants its brain there.
        """
        if not self.cfg.game:
            return self._no_game(record_decisions)
        nodes_before = self.G.number_of_nodes()
        tokens_before = dict(self.tokens)
        self.phase_count += 1
        self._lapsed = []
        self._in_game = True
        line_start = self._line_start()
        came_in = self._feed_source()
        features = self._precompute_features()
        self._message_prepass("game.messages", features)
        log_deg, neighs, q_tok, q_deg, log_tok, at_risk = features

        # --- 1. One look, which decides both what to say and where to stake ---
        #
        # This used to be two passes: everyone observed and wrote messages, then
        # everyone observed again to place their stakes, so that the stakes read
        # messages written in this phase rather than the last. It cost every
        # agent a second forward pass through its brain for the same
        # neighbourhood, and it made the game phase behave unlike the
        # reproduction phase, which has only ever looked once. One look now, and
        # its output feeds both heads.
        outbox: Dict[int, Dict[int, List[float]]] = {}
        self._note("game.observe")

        # --- 2. One-shot allocation ------------------------------------------
        allocations_to: Dict[int, Dict[int, int]] = {v: {} for v in self.G.nodes()}
        revolution_to: Dict[int, Dict[int, int]] = {v: {} for v in self.G.nodes()}
        incoming_totals: Dict[int, int] = {v: 0 for v in self.G.nodes()}
        edge_flow: Dict[Tuple[int, int], int] = {tuple(sorted(e)): 0 for e in self.G.edges()}
        alloc_records: List[Dict[str, Any]] = []

        if self.cfg.allocation != "full":
            # A token at a time, with the board in view: the original engine's game.
            alloc_records = stake_in_rounds(self, features, outbox, allocations_to, revolution_to,
                                            incoming_totals, edge_flow, record_decisions)
        else:
            def place(u: int, targets: List[int], Y: np.ndarray, alloc: np.ndarray, kept: int, spread: bool,
                      tokens_u: int) -> None:
                """Put a node's stakes on the board, with what it keeps at home, and note them."""
                if self.cfg.locks:
                    # A stake whose key does not open the node's lock stays at home.
                    shut = np.array([not self._opens(u, v) for v in targets[1:]], dtype=bool)
                    if shut.any():
                        alloc[0] += int(alloc[1:][shut].sum())
                        alloc[1:][shut] = 0
                if self.cfg.wealth_guard == "limit":
                    # On another's node at most what its agent holds; what is over stays at home.
                    held = np.array([self.tokens.get(v, 0) for v in targets[1:]], dtype=int)
                    over = np.maximum(alloc[1:] - held, 0)
                    if self.cfg.islands:
                        # Another's node is a foreign one: inside its island an agent moves what it likes.
                        mine = self.island_of[u]
                        over *= np.array([self.island_of[v] != mine for v in targets[1:]], dtype=int)
                    alloc[1:] -= over
                    alloc[0] += int(over.sum())
                alloc[0] += kept

                revolts_allowed = self.cfg.allow_revolutions
                rev_logits = Y[self.heads["REV_FRACTION"], :] if revolts_allowed else None
                rev_amounts: List[int] = []

                for idx, v in enumerate(targets):
                    amount = int(alloc[idx])
                    if amount <= 0:
                        rev_amounts.append(0)
                        continue

                    incoming_totals[v] += amount
                    allocations_to[v][u] = allocations_to[v].get(u, 0) + amount

                    # Only part of what I send here needs to be revolutionary.
                    if revolts_allowed:
                        rev_share = _share_of_first(rev_logits[0, idx], rev_logits[1, idx])
                        rev_amount = int(np.floor(rev_share * amount))
                        rev_amounts.append(rev_amount)
                        if rev_amount > 0:
                            revolution_to[v][u] = revolution_to[v].get(u, 0) + rev_amount
                    else:
                        rev_amounts.append(0)

                    if u != v and amount > 0:
                        edge = tuple(sorted((u, v)))
                        if edge in edge_flow:
                            edge_flow[edge] += amount
                            self._mark_flow(u, v)

                if record_decisions:
                    record = {
                        "agent": int(u),
                        "tokens": tokens_u,
                        "spread": spread,
                        "targets": [int(v) for v in targets],
                        "alloc": [int(a) for a in alloc],
                    }
                    # Absent rather than zero when revolutions are off, so the
                    # viewer can tell "not part of these rules" from "allowed but
                    # nobody used it".
                    if revolts_allowed:
                        record["revolt"] = rev_amounts
                    alloc_records.append(record)

            # Under islands with `tokens` = island a node does not stake what it
            # holds: its island stakes all its tokens as one pile.
            as_one = bool(self.cfg.islands) and self.cfg.island("tokens") == "island"
            asked: Dict[int, List[Tuple[Any, ...]]] = {}
            for u in sorted(self.G.nodes()):
                targets = [u] + list(neighs[u])
                Y = self._observe(u, targets, log_deg, q_tok, q_deg, log_tok, at_risk)
                # Written even by an agent with nothing to stake: it is still there,
                # its neighbours can still see it, and it still has something to say.
                self._emit_messages(u, targets, Y, outbox)

                tokens_u = int(self.tokens.get(u, 0))
                if tokens_u <= 0:
                    continue

                scores = np.asarray(Y[self.heads["BLOTTO"], :], dtype=float)
                mode = np.mean(Y[self.heads["BLOTTO_MODE"], :], axis=1)

                # Under keep_home part of the tokens is not the agent's to stake: it
                # stays on its own node whatever the brain says, at least one token,
                # and only the rest is placed. That is what makes starving oneself
                # impossible.
                share = self.cfg.keep_home
                kept = max(1, int(np.ceil(share * tokens_u))) if share > 0 else 0
                stake = tokens_u - kept

                # The agent picks its own doctrine: spread by score, or all-in.
                spread = bool(mode[0] > mode[1])
                if as_one:
                    # Staked with the island's other nodes, once every node has been asked.
                    asked.setdefault(self.island_of[u], []).append(
                        (u, targets, Y, scores, spread, kept, stake, tokens_u))
                    continue
                if spread:
                    alloc = _apportion(scores, stake)
                else:
                    alloc = np.zeros(len(targets), dtype=int)
                    alloc[int(np.argmax(scores))] = stake
                place(u, targets, Y, alloc, kept, spread, tokens_u)
            for island in sorted(asked):
                rows = asked[island]
                shares = _apportion_as_one([(scores, spread, stake) for _, _, _, scores, spread, _, stake, _ in rows])
                for (u, targets, Y, _, spread, kept, _, tokens_u), alloc in zip(rows, shares):
                    place(u, targets, Y, alloc, kept, spread, tokens_u)

        # --- 3. Resolve every contested node ---------------------------------
        new_tokens = dict(self.tokens)
        new_brains = dict(self.brains)
        winners: List[Dict[str, int]] = []
        # Who won what is needed by the frame's decision record and by the
        # stage notes, which are switched on separately. Building it for
        # whichever of the two is listening keeps the cost off a plain run and
        # the dependency in one visible place.
        wanted = record_decisions or self.on_step is not None
        islands = self.cfg.islands
        # Under islands, the nodes that pass to another island in this game,
        # applied once every node is decided so that all are decided alike.
        taken: Dict[int, int] = {}
        # Each node's winner, for sense_last_game.
        won: Dict[int, int] = {}

        for v in list(self.G.nodes()):
            offers = allocations_to[v]
            if not offers:
                # Nobody wanted this node, not even itself. It starves, but its
                # lineage gets one last copy before cleanup decides its fate.
                # Under islands it stays its island's node, with the island's
                # brain, until the cleanup removes it. Under network = fixed it
                # stays, an empty place with the brain it had.
                new_tokens[v] = 0
                if not islands and self.cfg.network != "fixed":
                    new_brains[v] = self._copy_brain(self.brains[v])
                continue

            if islands:
                # The node goes to an island, and holds its brain: no copy is
                # made, so nothing mutates here under mutate_on_replication.
                winner, max_amount, by_revolt, island = self._island_winner(v, offers, revolution_to[v])
                won[v] = int(winner)
                if island != self.island_of[v]:
                    taken[v] = island
                    new_brains[v] = self.brains[winner]
                new_tokens[v] = int(incoming_totals[v])
                if wanted:
                    entry = {"node": int(v), "winner": int(winner), "amount": int(max_amount)}
                    if self.cfg.allow_revolutions:
                        entry["revolt"] = int(by_revolt)
                    entry["island"] = int(island)
                    winners.append(entry)
                continue

            if self.cfg.contest == "lottery":
                winner, max_amount, by_revolt = self._lottery(self._weighed(v, offers))
            else:
                winner, max_amount, by_revolt = self._resolve_winner(
                    self._weighed(v, self._claims(offers, revolution_to[v])), revolution_to[v], self.rng,
                    heads=self.cfg.wealth_guard == "heads")
            won[v] = int(winner)
            new_brains[v] = self._copy_brain(self.brains[winner])
            # A won node is a copy of its winner's brain made somewhere new, so
            # under mutate_on_replication it is a replication like a birth.
            if self.cfg.mutate_on_replication and winner != v:
                self._mutate_brain(new_brains[v])
            new_tokens[v] = int(incoming_totals[v])

            # Kept whenever anything downstream reads it. This used to be built
            # only under `record_decisions`, which also fed the stage notes
            # below — so a recording of the stages taken without decisions got
            # an empty list of winners and drew a game in which nobody won
            # anything, with nothing to say why.
            if wanted:
                entry = {
                    "node": int(v),
                    "winner": int(winner),
                    "amount": int(max_amount),
                }
                if self.cfg.allow_revolutions:
                    entry["revolt"] = int(by_revolt)
                winners.append(entry)

        self._note("game.stake", lambda: {
            "flow": [[int(a), int(b), int(f)] for (a, b), f in edge_flow.items()],
            "staked": [[int(v), int(who), int(amount)]
                       for v, offers in allocations_to.items()
                       for who, amount in offers.items()]})
        self._note("game.winner", lambda: {
            "won": [[int(x["node"]), int(x["winner"]), int(x["amount"])] for x in winners],
            "revolts": [[int(x["node"]), int(x.get("revolt", 0))] for x in winners]})

        self.tokens = new_tokens
        self.brains = new_brains
        self.island_of.update(taken)
        # Under record_lines, a node won by another island's or agent's brain
        # carries the winner's line, one copy on.
        copied: Dict[int, int] = {}
        if self.cfg.record_lines:
            copied = {v: w for v, w in won.items() if w != v and (not islands or v in taken)}
            carried = {v: list(self.lines[w]) for v, w in copied.items()}
            for v, counts in carried.items():
                counts[LINE_COUNTS.index("conquests")] += 1
                self.lines[v] = counts
        if self.cfg.sense_last_game:
            self.last_before = {int(u): int(t) for u, t in tokens_before.items()}
            self.last_stakes = {(int(who), int(v)): int(amount) for v, offers in allocations_to.items()
                                for who, amount in offers.items() if amount > 0}
            self.last_won = won
        self._note("game.conquer", lambda: {
            "taken": [[int(x["node"]), int(x["winner"])] for x in winners
                      if int(x["winner"]) != int(x["node"])]})

        # --- 4. Aftermath -----------------------------------------------------
        #
        # Which connections lapse is no longer "carried nothing this phase": it
        # is whatever falls outside the window, and the accounting may not even
        # fall due here. A run that settles up after reproduction instead
        # leaves every connection standing at this point.
        dead_edges = self._stale_edges() if self._prunes_after(2) else []
        self._lapse(dead_edges)
        self._note("game.prune", lambda: {"cut": [[int(a), int(b)] for a, b in dead_edges]})

        self._deliver_messages(outbox)
        # Under sink = agents, the game is over and every agent with a token
        # pays one out of the world before the cleanup, which starves whoever it
        # leaves with none.
        paid_out = self._pay_sink() if self.cfg.sink == "agents" else 0
        before = self._snapshot() if self.on_step else None
        alive_before = set(self.G.nodes())
        cleanup = self._cleanup_and_redistribute()
        self._note("game.cleanup", lambda: {
            "removed": [int(u) for u in sorted(alive_before - set(self.G.nodes()))]},
            over=before)
        if self.cfg.source == "node":
            cleanup["tokensIn"] = came_in
        if self.cfg.sink == "agents":
            cleanup["tokensOut"] = paid_out
        if self.cfg.islands:
            cleanup["islandSplits"] = self._settle_islands()
        if self.cfg.wealth_guard == "level":
            self._level()

        # Every brain mutates, and it happens after the clearing-up rather than
        # before it. Nothing between the two reads a brain — the pruning goes on
        # token flow and the cleanup on tokens and connectivity — so the only
        # difference is that the brains of agents about to be removed are no
        # longer jittered on their way out the door. Under
        # mutate_on_replication nothing happens here: a brain has changed
        # already, if at all, where it was copied.
        if islands:
            # When the brains of islands change is their switch `mutation`. An
            # island is one creature: its one brain may change once. Or every
            # node's copy may change, and a node whose copy changed leaves; what
            # that cuts in two is split as after the cleanup.
            when = self.cfg.island("mutation")
            if when == "island":
                for brain in self._island_brains():
                    self._mutate_brain(brain)
            elif when == "node":
                cleanup["islandsLeft"] = self._secede()
                cleanup["islandSplits"] += self._settle_islands()
        elif not self.cfg.mutate_on_replication:
            for brain in self.brains.values():
                self._mutate_brain(brain)
        self._note("game.mutate")
        self._line_changes(line_start, copied)

        self._prune_stale_messages()

        decisions = None
        if record_decisions:
            decisions = {
                "allocations": alloc_records,
                "winners": winners,
                "pruned_edges": [[int(a), int(b)] for a, b in dead_edges],
            }
        return self._frame(phase=2, cleanup=cleanup, nodes_before=nodes_before,
                           tokens_before=tokens_before, decisions=decisions)

    # ------------------------------------------------------------------------
    # Lines of descent (record_lines)
    # ------------------------------------------------------------------------

    def _line_start(self) -> Optional[Dict[int, int]]:
        """Every living agent's genotype as a phase begins, under record_lines."""
        if not self.cfg.record_lines:
            return None
        if not self._in_game:
            self.line_whole[LINE_WHOLE.index("agent_iterations")] += len(self.brains)
        self._line_newborns = {}
        return {u: b.brain_id for u, b in self.brains.items()}

    def _line_of_birth(self, parent: int, child: int) -> None:
        """A newborn carries its parent's line, one birth on, changed if its genotype is not the parent's."""
        counts = list(self.lines[parent])
        changed = self.brains[child].brain_id != self.brains[parent].brain_id
        counts[LINE_COUNTS.index("births")] += 1
        counts[LINE_COUNTS.index("changes")] += changed
        counts[LINE_COUNTS.index("mixes")] += self._mixed_new
        self.lines[child] = counts
        self._line_newborns[child] = changed

    def _line_changes(self, start: Optional[Dict[int, int]], copied: Optional[Dict[int, int]] = None) -> None:
        """
        At a phase's end, each agent that lived through it, or took its node
        from another (`copied`: node -> winner), is changed if its genotype is
        not the one it began the phase with (or its winner began with). A node
        won is a copy; any other is a brain that stayed where it was.
        """
        if start is None:
            return
        copied = copied or {}
        whole = self.line_whole
        for u, brain in self.brains.items():
            if u not in start:                              # born in this phase, its line counted at its birth
                if u in self._line_newborns:
                    whole[LINE_WHOLE.index("copies")] += 1
                    whole[LINE_WHOLE.index("copies_changed")] += self._line_newborns[u]
                    whole[LINE_WHOLE.index("birth_copies")] += 1
                    whole[LINE_WHOLE.index("birth_copies_changed")] += self._line_newborns[u]
                continue
            changed = brain.brain_id != start[copied.get(u, u)]
            self.lines[u][LINE_COUNTS.index("changes")] += changed
            if u in copied:
                whole[LINE_WHOLE.index("copies")] += 1
                whole[LINE_WHOLE.index("copies_changed")] += changed
            elif self._in_game:
                whole[LINE_WHOLE.index("brain_games")] += 1
                whole[LINE_WHOLE.index("brain_games_changed")] += changed

    def mark_lines(self) -> None:
        """A kept world was taken: every living line's counts become its counts at the last kept world."""
        k = len(LINE_COUNTS)
        for counts in self.lines.values():
            counts[k:] = counts[:k]

    def _no_reproduction(self, record_decisions: bool) -> Dict[str, Any]:
        """
        network = fixed: the first phase of an iteration, in which nothing
        happens. Nobody looks, nobody has a child, gives or hands a link over,
        and no link is judged. The cleanup is run as after any phase, so that
        the frame says what every frame says; under this rule it removes nobody.
        """
        nodes_before = self.G.number_of_nodes()
        tokens_before = dict(self.tokens)
        self.phase_count += 1
        self._lapsed = []
        self._in_game = False
        self._line_changes(self._line_start())
        cleanup = self._cleanup_and_redistribute()
        self._prune_stale_messages()
        decisions = ({key: [] for key in decision_keys(self.cfg)["reproduction"]}
                     if record_decisions else None)
        return self._frame(phase=1, cleanup=cleanup, nodes_before=nodes_before,
                           tokens_before=tokens_before, decisions=decisions)

    def _no_game(self, record_decisions: bool) -> Dict[str, Any]:
        """
        game = false: the second phase of an iteration, in which nothing is
        played. Nobody is asked, nobody stakes, no node changes hands, no link
        is judged and no brain changes. The cleanup is run as after any phase,
        so that the frame says what every frame says; after a reproduction
        phase that has cleaned up already it finds only those who grew too old.
        """
        nodes_before = self.G.number_of_nodes()
        tokens_before = dict(self.tokens)
        self.phase_count += 1
        self._lapsed = []
        cleanup = self._cleanup_and_redistribute()
        self._prune_stale_messages()
        decisions = {"allocations": [], "winners": [], "pruned_edges": []} if record_decisions else None
        return self._frame(phase=2, cleanup=cleanup, nodes_before=nodes_before,
                           tokens_before=tokens_before, decisions=decisions)

    def _feed_source(self) -> int:
        """
        source = node: at the start of a phase, before anyone looks, the agent
        on the source node is given tokens_created_per_phase tokens. Returns
        how many came in: none without a source, or once it is lost.
        """
        if self.cfg.source != "node" or self.source is None:
            return 0
        amount = int(self.cfg.tokens_created_per_phase)
        self.tokens[self.source] = self.tokens.get(self.source, 0) + amount
        self.tokens_in += amount
        return amount

    def _pay_sink(self) -> int:
        """
        sink = agents: every agent holding a token pays one, and the token
        leaves the world. Returns how many were paid.
        """
        paying = [u for u in sorted(self.G.nodes()) if self.tokens.get(u, 0) >= 1]
        for u in paying:
            self.tokens[u] -= 1
        self.tokens_out += len(paying)
        return len(paying)

    def _heir_of_source(self, candidates: Dict[int, int]) -> Optional[int]:
        """
        Of the neighbours a dying source node leaves, with what each holds, the
        one that holds most: the source passes to it. A tie is drawn at random
        among the tied, taken in order of id. None when there is no one.
        """
        if not candidates:
            return None
        most = max(candidates.values())
        tied = sorted(v for v, held in candidates.items() if held == most)
        if len(tied) == 1:
            return int(tied[0])
        return int(tied[self.rng.randint(len(tied))])

    def _level(self) -> None:
        """
        wealth_guard = level: across every link, taken in a random order, one
        token passes from the richer end to the poorer if they differ by two or
        more (by one, the token would only change which end is the richer).
        """
        links = sorted(tuple(sorted(e)) for e in self.G.edges())
        for i in self.rng.permutation(len(links)):
            u, v = links[i]
            gap = self.tokens[u] - self.tokens[v]
            if abs(gap) >= 2:
                rich, poor = (u, v) if gap > 0 else (v, u)
                self.tokens[rich] -= 1
                self.tokens[poor] += 1

    def _weighed(self, v: int, offers: Dict[int, int]) -> Dict[int, float]:
        """
        The offers on node `v` as the game weighs them.

        Under incumbency an agent's stake on its own node counts that many times
        over, and nothing else changes: the tokens the node ends with are what
        was staked, whoever takes it. Under pools the stakes then count as one
        offer per side (_pooled).
        """
        h = self.cfg.incumbency
        weighed = offers if h == 1.0 or v not in offers else {**offers, v: offers[v] * h}
        return self._pooled(v, weighed) if self.cfg.pool != "off" and len(weighed) > 1 else weighed

    def _pooled(self, v: int, weighed: Dict[int, float]) -> Dict[int, float]:
        """
        Under pools, the weighed stakes on node v as one offer per side: the
        side's total, made by the owner if it is the owner's side and else by
        the side's largest staker, so that the owner keeps its node when its
        side wins (the pilots' rule, research/oee/pilots/proto.py).
        """
        side_of = ((lambda b: self.brains[b].brain_id) if self.cfg.pool == "genotype"
                   else (lambda b: self.family(self.brains[b].brain_id)))
        own = side_of(v)
        totals: Dict[int, float] = {}
        maker: Dict[int, int] = {}
        for b in sorted(weighed):
            side = side_of(b)
            totals[side] = totals.get(side, 0) + weighed[b]
            if side == own:
                maker[side] = v
            elif side not in maker or weighed[b] > weighed[maker[side]]:
                maker[side] = b
        return {maker[side]: total for side, total in totals.items()}

    def _claims(self, offers: Dict[int, int], revolts: Dict[int, int]) -> Dict[int, int]:
        """
        What each stake on a node counts for the claim to be its largest
        staker. Under revolt_tokens = both, the whole stake, its revolutionary
        part counting again for the coalition; under separate, only the part
        not flagged, so that what a staker flags is the coalition's alone.
        """
        if self.cfg.revolt_tokens == "both":
            return offers
        return {u: amount - revolts.get(u, 0) for u, amount in offers.items()}

    def _lottery(self, offers: Dict[int, float]) -> Tuple[int, float, bool]:
        """
        contest = lottery: the node goes to a staker drawn with a chance in
        proportion to its stake as the game weighs it (Tullock's contest).
        The stakers are taken in the order of their ids, so the draw does not
        depend on the order the stakes were made in. Returns the winner, the
        largest stake, and that no revolution won.
        """
        keys = sorted(offers)
        weights = np.array([float(offers[k]) for k in keys])
        pick = int(self.rng.choice(len(keys), p=weights / weights.sum()))
        return int(keys[pick]), max(offers.values()), False

    @staticmethod
    def _resolve_winner(offers: Dict[int, int], revolutionaries: Dict[int, int],
                        rng: np.random.RandomState, heads: bool = False) -> Tuple[int, int, bool]:
        """
        Decide who takes a node, given every offer made on it.

        The establishment is the HEGEMON — the single largest allocator. Against
        it stands the MOB: every revolutionary except the hegemon itself (it is
        the one being fought, so its own revolution tokens never count).

        The mob is sorted weakest-first and walked upward, accumulating a
        "lower class". At each rung we ask whether the lower class outweighs
        everyone still above it plus the hegemon. The first rung where that
        tips, the revolution succeeds and the winner is drawn from the group
        that tipped it — so a crowd of small allocators can take a node from
        someone who outspent all of them individually.

        With revolutions disabled no tokens are ever flagged, so the mob is
        always empty and the node simply goes to whoever allocated the most,
        ties broken at random. That is the whole of the alternative rule; it
        needs no separate branch.

        Under `heads` (wealth_guard = heads) the two sides are counted by their
        members and not by their tokens: every member of the mob counts one,
        and so does the hegemon. The mob is still walked weakest-first, so the
        winner is still drawn from the rung that tips it; but no stake is large
        enough to hold a node against two who flag a token there.

        Returns (winner_id, hegemon's allocation, whether a revolution won).
        """
        max_amount = max(offers.values())
        hegemon = int(rng.choice([a for a, amt in offers.items() if amt == max_amount]))

        mob = [(agent, tokens) for agent, tokens in revolutionaries.items() if agent != hegemon]
        if not mob:
            return hegemon, max_amount, False

        mob.sort(key=lambda pair: pair[1])
        weight = (lambda tokens: 1) if heads else (lambda tokens: tokens)
        total_mob_tokens = sum(weight(tokens) for _, tokens in mob)

        lower_class = 0
        i = 0
        while i < len(mob):
            # Everyone allocating the same amount rises together.
            rung_amount = mob[i][1]
            rung: List[int] = []
            while i < len(mob) and mob[i][1] == rung_amount:
                rung.append(mob[i][0])
                lower_class += weight(mob[i][1])
                i += 1

            upper_class = total_mob_tokens - lower_class
            if lower_class > upper_class + weight(max_amount):
                return int(rng.choice(rung)), max_amount, True

        # The mutiny never reached critical mass.
        return hegemon, max_amount, False

    # ------------------------------------------------------------------------
    # Cleanup: the physics of death
    # ------------------------------------------------------------------------

    def _cleanup_and_redistribute(self) -> Dict[str, Any]:
        """
        Starve the broke, cull the disconnected, and share out the estate.

        1. Nodes holding <= 0 tokens are removed, and under max_age so are the
           old. Under mend_on_death each is removed on its own and its
           neighbourhood joined up again before the next, so none of these
           removals can split the graph.
        2. Of what remains, only the largest connected component survives
           (under cull = off, every piece does).
        3. Every token held by the dead is pooled and shared out over the
           survivors by the rule `redistribution` names (`_share_out`), so
           the global count stays conserved.
        4. An empty world resurrects a single fresh agent holding everything.
        """
        report: Dict[str, Any] = {
            "resurrected": False,
            "starved": 0,
            "orphaned": 0,
            "redistributed": 0,
        }

        # How fragile the graph was *before* anything was removed.
        #
        # The recorded frame is the graph after the cull, so `bridges` and
        # `orphaned` land in the same row and a cull that severs a whole side
        # of a bridge moves both at once. That makes the two indistinguishable
        # after the fact, which is exactly why the first pass at the thesis in
        # `Graphs.md` §6 could not be settled either way. Taken here, before the
        # removals, it is a state the cull has not touched yet — so it can be
        # read as a predictor of the cull rather than a consequence of it.
        ids_before = list(self.G.nodes())
        report["cutRiskBefore"] = worst_cut_share(ids_before, self.G.adj)

        # Under network = fixed nobody is removed: a node that holds nothing
        # stays, an empty place.
        fixed = self.cfg.network == "fixed"
        starved = [] if fixed else [u for u in self.G.nodes() if self.tokens.get(u, 0) <= 0]
        # Old age, under max_age. An agent whose birth was never recorded has
        # no age to reach, and is spared rather than guessed at.
        limit = self.cfg.max_age
        aged = ([u for u in self.G.nodes() if self.tokens.get(u, 0) > 0
                 and self.born_at.get(u, UNKNOWN_BIRTH) != UNKNOWN_BIRTH
                 and self._age_of(u) >= limit] if limit else [])
        bought = 0
        if aged and self.cfg.buy_life:
            # A life past max_age is bought, a token an iteration, into the
            # estate of the dead; whoever would have to give its last token dies.
            if self._life_paid_at == self.iteration:
                aged = []
            else:
                self._life_paid_at = self.iteration
                paying = {u for u in aged if self.tokens.get(u, 0) >= 2}
                for u in sorted(paying):
                    self.tokens[u] -= 1
                bought = len(paying)
                report["bought"] = bought
                aged = [u for u in aged if u not in paying]
        report["starved"] = len(starved)
        report["aged"] = len(aged)
        dying = starved + aged

        # Under source = node the new tokens came in on the source node at the
        # start of the phase, so they do not also join the pool here.
        created = 0 if self.cfg.source == "node" else int(self.cfg.tokens_created_per_phase)
        self.tokens_in += created
        global_pool = created + bought + self._upkeep_pool
        self._upkeep_pool = 0
        # Under source = node, where the source stood when the cleanup began,
        # and, if its node dies while deaths are mended one at a time, the
        # neighbours it left and what each held then: it passes to one of them
        # once the cull below has said which of them live on.
        source_was = self.source
        source_heirs: Optional[Dict[int, int]] = None
        # Each dead agent's estate, for the rule that leaves it to its children.
        estates: Dict[int, int] = {}
        # Under the local rule an estate flows to the nearest of the living
        # before its agent is removed, rather than joining the pool.
        local = self.cfg.redistribution == "local"
        given = 0
        if self.cfg.mend_on_death:
            # Each death on its own, its neighbourhood mended before the next:
            # then no death can split the graph, and the cull below finds one
            # piece. Their estates join the pool like any other.
            pending = set(dying)
            for u in sorted(dying):
                self._release_links({u})
                if local:
                    flowed, rest = self._flow_estates({u: max(0, self.tokens.get(u, 0))}, pending)
                    given += flowed
                    global_pool += rest
                else:
                    estates[u] = max(0, self.tokens.get(u, 0))
                    global_pool += estates[u]
                pending.discard(u)
                if u == self.source:
                    source_heirs = {int(v): int(self.tokens.get(v, 0))
                                    for v in self.G.neighbors(u) if v not in pending}
                    self.source = None
                self._remove_and_mend(u)
            dying = []

        G_active = self.G.copy()
        G_active.remove_nodes_from(dying)

        # Under cull = off every piece lives on, so none is orphaned.
        orphaned: set[int] = set()
        if G_active.number_of_nodes() > 0 and self.cfg.cull == "largest" and not fixed:
            components = sorted(nx.connected_components(G_active), key=len, reverse=True)
            for c in components[1:]:
                orphaned.update(c)

        doomed = set(dying) | orphaned
        report["orphaned"] = len(orphaned)
        if source_heirs is not None:
            self.source = self._heir_of_source(
                {v: held for v, held in source_heirs.items() if v not in orphaned})

        self._release_links(doomed)
        if local:
            flowed, rest = self._flow_estates({u: max(0, self.tokens.get(u, 0)) for u in doomed}, doomed)
            given += flowed
            global_pool += rest
        else:
            for u in doomed:
                estates[u] = max(0, self.tokens.get(u, 0))
                global_pool += estates[u]

        if self.source is not None and self.source in doomed:
            # The source's node dies with the rest: it passes to the richest of
            # its neighbours that live on, as they stand before it is removed.
            self.source = self._heir_of_source(
                {int(v): int(self.tokens.get(v, 0)) for v in self.G.neighbors(self.source) if v not in doomed})

        if doomed:
            # Their connections go first, so the upkeep record loses them with
            # them. Removing the nodes alone would leave entries naming agents
            # that no longer exist — harmless, since ids are never reused, but
            # it grows for the length of the run and never shrinks.
            self._drop_edges([(u, v) for u in doomed for v in self.G.neighbors(u)])
            self.G.remove_nodes_from(list(doomed))
            for u in doomed:
                self._forget_agent(u)

        # Counted by what was given rather than beside the pool, because with
        # nobody left to receive it the pool is not redistributed — it is
        # dropped, and the resurrection below mints a whole world's worth
        # instead. It was reported all the same, which put a number on a chart
        # for tokens that went nowhere.
        shared = self._share_out(global_pool, estates)
        report["redistributed"] = given + shared
        # A pool with nobody left to receive it leaves the world.
        self.tokens_out += max(0, int(global_pool)) - shared

        if self.G.number_of_nodes() == 0:
            aid = self.next_agent_id
            self.next_agent_id += 1
            self.G.add_node(aid)
            # Emptied in place rather than rebound, so there is no instant at
            # which some books describe the new world and the rest the old one.
            for book in self._books:
                book.clear()
            # Not a per-agent book — it is keyed by pairs — but it names agents
            # that no longer exist, and ids are handed out fresh from here.
            self.edge_active_at.clear()
            self.edge_paid_at.clear()
            self._register_agent(aid, self.cfg.total_tokens,
                                 self._new_brain(), NO_PARENT)
            self.tokens_in += int(self.cfg.total_tokens)
            # Under islands the fresh agent is an island of one node.
            self.island_of.clear()
            if self.cfg.islands:
                self.island_of[aid] = self._new_island()
            report["resurrected"] = True
            # The fresh agent's node is the source, whether or not one was lost.
            if self.cfg.source == "node":
                self.source = aid

        if self.cfg.source == "node":
            report["sourceMoved"] = self.source is not None and self.source != source_was
            report["sourceLost"] = source_was is not None and self.source is None

        # Family tags are needed only while a genotype lives: a mutation reads
        # its brain's tag before it changes, and a mixture its parent's, both
        # living. Keeping every genotype ever made would grow without end.
        if self.cfg.pool == "family":
            alive = {self.brains[u].brain_id for u in self.G.nodes()}
            self.tag_of = {b: t for b, t in self.tag_of.items() if b in alive}
        if self.cfg.locks:
            alive = {self.brains[u].brain_id for u in self.G.nodes()}
            self.lock_of = {b: t for b, t in self.lock_of.items() if b in alive}
            self.key_of = {b: t for b, t in self.key_of.items() if b in alive}

        return report

    def _share_out(self, pool: int, estates: Optional[Dict[int, int]] = None) -> int:
        """
        Give `pool` tokens to the living by the rule `redistribution` names, and
        return how many were given: all of them, or none when nobody is alive.
        `estates` says what each dead agent left, when the pool is theirs.

        - `uniform`: every survivor has the same chance at each token, which
          makes a death a leveller.
        - `by_tokens`: each survivor's chance is what it already holds, so the
          largest holders take most of what the dead leave and every death
          concentrates rather than spreads. Anyone at zero was starved out
          already, so the weights are never all zero.
        - `poorest`: water poured on an uneven floor. The poorest are raised to
          one common level, as high as the pool reaches; the whole tokens left
          over go one each to agents drawn at that level.
        - `newborns`: an even chance for each child born this iteration that is
          still alive.
        - `parents`: an even chance for each such child's parent, once per
          child, which pays for having had children that lived.
        - `children`: each dead agent's estate to its own living children, an
          even chance for each; an estate without a living child, and anything
          else in the pool, as `uniform`.
        - `local`: each estate has flowed to the nearest of the living already,
          in the cleanup (`_flow_estates`); what is left here is no one's
          estate, or an estate with no way to the living and no parent alive,
          and goes as `uniform`.

        `newborns` and `parents` fall back to `uniform` in an iteration without
        any heir, and `children` for a pool that is no one's estate.
        A node keeps its id when it is taken, so "newborn" and "parent" are of
        the node — whoever holds it now. Every draw is a multinomial or a draw
        without replacement from the world's stream, so the count of tokens is
        exactly conserved.
        """
        survivors = list(self.G.nodes())
        if pool <= 0 or not survivors:
            return 0
        rule = self.cfg.redistribution
        if rule == "poorest":
            self._fill_from_the_bottom(survivors, pool)
            return int(pool)
        given = pool
        if rule == "children":
            pool -= self._to_children(estates or {}, survivors)
            rule = "uniform"
            if pool <= 0:
                return int(given)
        heirs = survivors
        if rule == "by_tokens":
            held = np.array([max(0, int(self.tokens.get(u, 0)))
                             for u in survivors], dtype=float)
            total_held = float(held.sum())
            probs = ((held / total_held) if total_held > 0
                     else np.full(len(survivors), 1 / len(survivors)))
        elif rule in ("newborns", "parents"):
            # Born this iteration to someone: not a founder, not a
            # resurrection, not an agent restored from a checkpoint.
            born = [u for u in survivors if self.born_at.get(u) == self.iteration
                    and self.parent_of.get(u, NO_PARENT) != NO_PARENT]
            if rule == "parents":
                children = Counter(self.parent_of[c] for c in born)
                heirs = [u for u in survivors if u in children]
                weights = np.array([children[u] for u in heirs], dtype=float)
            else:
                heirs = born
                weights = np.ones(len(heirs))
            if not heirs:
                heirs = survivors
                weights = np.ones(len(heirs))
            probs = weights / weights.sum()
        elif rule in ("uniform", "local"):
            probs = np.full(len(survivors), 1 / len(survivors))
        else:
            raise ValueError(f"no rule for sharing out the dead: {rule!r}")
        draws = self.rng.multinomial(pool, probs)
        for u, extra in zip(heirs, draws):
            self.tokens[u] = self.tokens.get(u, 0) + int(extra)
        return int(given)

    def _to_children(self, estates: Dict[int, int], survivors: List[int]) -> int:
        """
        Each estate to the dead agent's living children, an even chance for each
        of them at each token; return how many tokens found an heir. A child is
        of the node, as for `parents`: whoever holds the node its parent's node
        gave birth to.
        """
        heirs: Dict[int, List[int]] = {}
        for c in survivors:
            parent = self.parent_of.get(c, NO_PARENT)
            if parent in estates:
                heirs.setdefault(parent, []).append(c)
        given = 0
        for dead in sorted(heirs):
            estate, kids = int(estates[dead]), heirs[dead]
            if estate <= 0:
                continue
            for c, extra in zip(kids, self.rng.multinomial(estate, [1 / len(kids)] * len(kids))):
                self.tokens[c] = self.tokens.get(c, 0) + int(extra)
            given += estate
        return given

    def _fill_from_the_bottom(self, survivors: List[int], pool: int) -> None:
        """
        Raise the poorest to the highest whole level the pool can pay for
        everyone below it, then give the tokens left over one each to agents
        drawn at that level — fewer of them than stand there, or the level
        would have been one higher.
        """
        held = np.array([int(self.tokens.get(u, 0)) for u in survivors], dtype=np.int64)
        low, high = int(held.min()), int(held.min()) + int(pool)
        while low < high:
            level = (low + high + 1) // 2
            if int(np.maximum(0, level - held).sum()) <= pool:
                low = level
            else:
                high = level - 1
        give = np.maximum(0, low - held)
        rest = int(pool) - int(give.sum())
        if rest:
            at_level = np.flatnonzero(held <= low)
            give[self.rng.choice(at_level, size=rest, replace=False)] += 1
        for u, extra in zip(survivors, give):
            if extra:
                self.tokens[u] = self.tokens.get(u, 0) + int(extra)

    def _remove_and_mend(self, u: int) -> int:
        """
        Remove a dying agent, then join what its death would have split.

        Its former neighbours fall into groups: those linked to one another
        directly are one group. Each group is joined to the next through its
        least-linked member (the lowest id among equals), and with three groups
        or more the last is joined back to the first: the neighbours close in
        a ring round the gap, as the edge of a hole closes, rather than a chain
        any one of whose new links would be a bridge. A neighbourhood that was
        already one piece gains nothing; no agent is made a hub by it. Returns
        the links made.

        In the space-only model of research/oee/space.py (1,500 agents, two
        birth links), the ring leaves no agent able to cut off more than 1.3%
        of the world and a dimension near 3.5; a chain, 3.4% and 2.2.
        """
        nbrs = sorted(self.G.neighbors(u))
        self._drop_edges([(u, v) for v in nbrs])
        self.G.remove_node(u)
        self._forget_agent(u)

        adj = self.G.adj
        group_of: Dict[int, int] = {}
        groups: List[List[int]] = []
        for x in nbrs:
            joined = sorted({group_of[y] for y in adj[x] if y in group_of})
            if not joined:
                group_of[x] = len(groups)
                groups.append([x])
                continue
            keep = joined[0]
            groups[keep].append(x)
            group_of[x] = keep
            for g in joined[1:]:
                for y in groups[g]:
                    group_of[y] = keep
                groups[keep].extend(groups[g])
                groups[g] = []
        groups = [g for g in groups if g]

        pairs = list(zip(groups, groups[1:]))
        if len(groups) >= 3:
            pairs.append((groups[-1], groups[0]))
        made = 0
        for first, second in pairs:
            a = min(first, key=lambda z: (len(adj[z]), z))
            b = min(second, key=lambda z: (len(adj[z]), z))
            # Under link_token the mend is a link like any other, paid by `a`,
            # which the dead agent's link to it has just paid back a token.
            self._make_link(a, b)
            made += 1
        return made

    def _flow_estates(self, estates: Dict[int, int], doomed: set) -> Tuple[int, int]:
        """
        redistribution = local: let each estate flow to the nearest of the living.

        Distances are counted from the living into the doomed, over the network
        as it stands with the links this phase let lapse put back, so that a
        piece cut off whole flows out across the link it lost. Each doomed
        agent, farthest first, passes on what it holds to its neighbours one
        step nearer the living, split evenly, the tokens left over one each to
        neighbours drawn at random, until everything has reached the living.
        An estate with no way to them goes to the dead agent's parent if it
        lives; what is left after that is returned, for the pool. Returns
        (tokens given to the living, tokens left).
        """
        extra: Dict[int, set] = {}
        for a, b in self._lapsed:
            if self.G.has_node(a) and self.G.has_node(b):
                extra.setdefault(a, set()).add(b)
                extra.setdefault(b, set()).add(a)

        def around(u: int) -> List[int]:
            return sorted(set(self.G.adj[u]) | extra.get(u, set()))

        # The doomed agents an estate may have to cross, and how far each is
        # from the living.
        region: set = set()
        stack = [u for u, amount in estates.items() if amount > 0]
        while stack:
            u = stack.pop()
            if u not in region:
                region.add(u)
                stack.extend(v for v in around(u) if v in doomed and v not in region)
        dist: Dict[int, int] = {}
        frontier = sorted(u for u in region if any(v not in doomed for v in around(u)))
        for u in frontier:
            dist[u] = 1
        while frontier:
            nearer = []
            for u in frontier:
                for v in around(u):
                    if v in region and v not in dist:
                        dist[v] = dist[u] + 1
                        nearer.append(v)
            frontier = sorted(nearer)

        carry = {u: int(amount) for u, amount in estates.items() if amount > 0}
        for u in estates:
            self.tokens[u] = 0
        given = 0
        for u in sorted(dist, key=lambda x: (-dist[x], x)):
            amount = carry.pop(u, 0)
            if amount <= 0:
                continue
            d = dist[u]
            onward = [v for v in around(u) if (v not in doomed if d == 1 else dist.get(v) == d - 1)]
            share, left = divmod(amount, len(onward))
            lucky = set(onward[i] for i in self.rng.permutation(len(onward))[:left]) if left else set()
            for v in onward:
                n = share + (1 if v in lucky else 0)
                if n <= 0:
                    continue
                if v in doomed:
                    carry[v] = carry.get(v, 0) + n
                else:
                    self.tokens[v] = self.tokens.get(v, 0) + n
                    given += n
        rest = 0
        for u, amount in sorted(carry.items()):
            parent = self.parent_of.get(u, NO_PARENT)
            if parent != NO_PARENT and parent not in doomed and self.G.has_node(parent):
                self.tokens[parent] = self.tokens.get(parent, 0) + amount
                given += amount
            else:
                rest += amount
        return given, rest

    def _prune_stale_messages(self) -> None:
        """Forget messages to or from anyone who is no longer a neighbor."""
        for u in list(self.messages.keys()):
            if not self.G.has_node(u):
                self.messages.pop(u, None)
                continue
            allowed = {u} | {int(w) for w in self.G.neighbors(u)}
            self.messages[u] = {v: vec for v, vec in self.messages[u].items() if v in allowed}

    # ------------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------------

    def step(self, record_decisions: bool = True) -> List[Dict[str, Any]]:
        """Advance one full iteration. Returns one frame per phase."""
        frames = [
            self.reproduction_phase(record_decisions),
            self.blotto_phase(record_decisions),
        ]
        self.iteration += 1
        return frames

    def is_extinct(self) -> bool:
        return self.G.number_of_nodes() <= self.cfg.extinction_threshold

    # ------------------------------------------------------------------------
    # Frames (what the viewer consumes)
    # ------------------------------------------------------------------------

    def _frame(self, phase: int, cleanup: Dict[str, Any], nodes_before: int,
               tokens_before: Dict[int, int],
               decisions: Dict[str, Any] | None) -> Dict[str, Any]:
        """
        Snapshot the world for the viewer.

        Node arrays are parallel and index-aligned; edges reference node ids
        directly. Both lineages travel with every frame so the UI can build
        genealogies without replaying the run.
        """
        nodes = sorted(self.G.nodes())
        brains = self.brains

        frame: Dict[str, Any] = {
            "iteration": self.iteration,
            "phase": phase,
            "nodes_before": int(nodes_before),
            "ids": [int(u) for u in nodes],
            "tokens": [int(self.tokens.get(u, 0)) for u in nodes],
            "brain_ids": [int(brains[u].brain_id) for u in nodes],
            "parent_brain_ids": [int(brains[u].parent_brain_id) for u in nodes],
            "parent_ids": [int(self.parent_of.get(u, NO_PARENT)) for u in nodes],
            # Iterations lived, not a birth stamp: a reader of one frame should
            # not have to know when the run started to know how old anyone is.
            "ages": [self._age_of(u) for u in nodes],
            **({"family_ids": [int(self.family(brains[u].brain_id)) for u in nodes]}
               if self.cfg.pool == "family" else {}),
            # Under locks, each agent's lock and key, as strings of bits.
            **({"locks": [self.lock_of.get(brains[u].brain_id, "") for u in nodes],
                "keys": [self.key_of.get(brains[u].brain_id, "") for u in nodes]}
               if self.cfg.locks else {}),
            # Under islands, the island each node belongs to.
            **({"island_ids": [int(self.island_of[u]) for u in nodes]}
               if self.cfg.islands else {}),
            # What this phase did to each agent's pile, end to end: a parent
            # paying for a child, a newborn receiving its endowment, a node
            # conquered or defended, plus whatever cleanup redistributed. A
            # node that did not exist beforehand counts its whole balance as
            # gained.
            "delta": [int(self.tokens.get(u, 0)) - int(tokens_before.get(u, 0)) for u in nodes],
            "edges": [[int(u), int(v)] for u, v in self.G.edges()],
            "cleanup": cleanup,
            "summary": {
                "nodes": self.G.number_of_nodes(),
                "edges": self.G.number_of_edges(),
                "tokens": int(sum(self.tokens.values())),
            },
        }
        if self.cfg.source == "node":
            frame["source"] = None if self.source is None else int(self.source)
        if decisions is not None:
            frame["decisions"] = decisions
        return frame

    # ------------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------------

    def to_checkpoint(self) -> Dict[str, np.ndarray]:
        """
        Flatten the whole world into arrays for np.savez_compressed.

        Every brain shares one architecture, so layer `i` of all agents stacks
        into a single (n_agents, fan_out, fan_in) array. That is what makes
        checkpoints compress well.
        """
        nodes = sorted(self.G.nodes())
        index = {u: i for i, u in enumerate(nodes)}

        blob: Dict[str, np.ndarray] = {
            "ids": np.array(nodes, dtype=np.int64),
            "tokens": np.array([self.tokens[u] for u in nodes], dtype=np.int64),
            "brain_ids": np.array([self.brains[u].brain_id for u in nodes], dtype=np.int64),
            "parent_brain_ids": np.array([self.brains[u].parent_brain_id for u in nodes], dtype=np.int64),
            "parent_ids": np.array([self.parent_of.get(u, NO_PARENT) for u in nodes], dtype=np.int64),
            "born_at": np.array([self.born_at[u] for u in nodes], dtype=np.int64),
            "edges": np.array([[index[u], index[v]] for u, v in self.G.edges()],
                              dtype=np.int64).reshape(-1, 2),
            "counters": np.array([self.next_agent_id, self.next_brain_id, self.iteration],
                                 dtype=np.int64),
            # When each connection last carried tokens, in the same order the
            # edges are written, and the phase counter those numbers are
            # against. This is world state for the same reason messages in
            # flight are: without it a resumed run cannot tell a connection
            # that has been idle for a phase from one that has just been made,
            # and the next accounting either spares everything or cuts it.
            "edge_active_at": np.array(
                [self.edge_active_at.get(self._edge_key(u, v), self.phase_count)
                 for u, v in self.G.edges()], dtype=np.int64),
            "phase_count": np.array([self.phase_count], dtype=np.int64),
            # Which algorithm made this. A checkpoint travels on its own — it
            # gets copied, shared, resumed on another machine — and without
            # this it is a world with no way to say what rules it lived under.
            # Read back by nothing; it is here for whoever finds the file.
            "strain": np.array(self.cfg.strain_id()),
        }

        blob.update(self.kind.checkpoint_extras(self.cfg))

        # A strategy written as a rule has no weights: it is kept as zeros of
        # the world's shape, and its brain id says which rule to rebuild.
        shape = make_brain(self.cfg, 0)
        sizes = list(zip(shape.layer_sizes()[:-1], shape.layer_sizes()[1:]))
        n_layers = len(sizes) if nodes else 0
        blob["n_layers"] = np.array([n_layers], dtype=np.int64)
        for layer in range(n_layers):
            fan_in, fan_out = sizes[layer]
            blob[f"W{layer}"] = np.stack([self.brains[u].weights[layer] if self.brains[u].weights
                                          else np.zeros((fan_out, fan_in), shape.dtype) for u in nodes])
            blob[f"b{layer}"] = np.stack([self.brains[u].biases[layer] if self.brains[u].biases
                                          else np.zeros((fan_out, 1), shape.dtype) for u in nodes])
        # Under inherited_step every brain's step is part of what it is, like its weights.
        if self.cfg.inherited_step:
            blob["brain_steps"] = np.array([self.brains[u].step for u in nodes], dtype=np.int64)

        # Messages in flight are world state like any other. Leaving them out
        # meant a resumed run began deaf for one phase while the run it claimed
        # to continue did not, which is enough to send the two apart.
        #
        # Stored as three flat arrays rather than a nested structure, since
        # savez wants arrays and the shape is entirely regular: who it is for,
        # who sent it, and the values themselves.
        recipients: List[int] = []
        senders: List[int] = []
        payloads: List[List[float]] = []
        for recipient in nodes:
            for sender, values in self.messages.get(recipient, {}).items():
                recipients.append(int(recipient))
                senders.append(int(sender))
                payloads.append([float(v) for v in values])

        # Under pool = family, each agent's family tag, in the order of `ids`:
        # the prototype's format (proto.restore_tags), so either can read it.
        if self.cfg.pool == "family":
            blob["tags"] = np.array([self.family(self.brains[u].brain_id) for u in nodes], dtype=np.int64)
        # Under locks, each agent's lock and key, in the order of `ids`.
        if self.cfg.locks:
            blob["locks"] = np.array([self.lock_and_key(u)[0] for u in nodes], dtype=str)
            blob["keys"] = np.array([self.lock_and_key(u)[1] for u in nodes], dtype=str)

        width = len(payloads[0]) if payloads else 0
        blob["msg_to"] = np.array(recipients, dtype=np.int64)
        blob["msg_from"] = np.array(senders, dtype=np.int64)
        blob["msg_values"] = (np.array(payloads, dtype=np.float64)
                              if payloads else np.zeros((0, width), dtype=np.float64))

        # Under link_upkeep, the iteration each connection was last paid for, in
        # the order the edges are written: without it a resumed run could not
        # tell a link just paid for from one about to lapse. Written only under
        # that rule, so every other world's checkpoint holds what it always held.
        if self.cfg.link_upkeep != "off":
            blob["edge_paid_at"] = np.array(
                [self.edge_paid_at.get(self._edge_key(u, v), self.iteration)
                 for u, v in self.G.edges()], dtype=np.int64)

        # Where each searching agent's scout stands is world state too. Written
        # only under the rule that has scouts, so that every other world's
        # checkpoint holds what it always held.
        if self.cfg.link_search == "walk":
            searching = sorted(self.scouts)
            blob["scout_from"] = np.array(searching, dtype=np.int64)
            blob["scout_at"] = np.array([self.scouts[u] for u in searching], dtype=np.int64)

        # The books, and where the source stands (-1 once it is lost). Written
        # only where tokens may come in or go out, so that every other world's
        # checkpoint holds what it always held.
        if self._keeps_books():
            blob["books"] = np.array([self.tokens_start, self.tokens_in, self.tokens_out], dtype=np.int64)
        if self.cfg.source == "node":
            blob["source"] = np.array([-1 if self.source is None else self.source], dtype=np.int64)

        # Under islands, each node's island in the order of `ids`, and the next
        # island id. Written only under that rule, so that every other world's
        # checkpoint holds what it always held.
        if self.cfg.islands:
            blob["islands"] = np.array([self.island_of[u] for u in nodes], dtype=np.int64)
            blob["next_island"] = np.array([self.next_island_id], dtype=np.int64)

        # What the senses remember, as rows of whole numbers. Written only under
        # the sense that reads it, so that every other world's checkpoint holds
        # what it always held.
        if self.cfg.sense_last_game:
            blob["last_before"] = np.array(sorted(self.last_before.items()), dtype=np.int64).reshape(-1, 2)
            blob["last_stakes"] = np.array(sorted((w, v, a) for (w, v), a in self.last_stakes.items()),
                                           dtype=np.int64).reshape(-1, 3)
            blob["last_won"] = np.array(sorted(self.last_won.items()), dtype=np.int64).reshape(-1, 2)
        if self.cfg.sense_gifts:
            blob["last_gifts"] = np.array(sorted((g, t, a) for (g, t), a in self.last_gifts.items()),
                                          dtype=np.int64).reshape(-1, 3)
        # Under record_lines, every agent's line (in the order of `ids`), and the world's counts.
        if self.cfg.record_lines:
            blob["lines"] = np.array([self.lines[u] for u in nodes], dtype=np.int64).reshape(-1, 2 * len(LINE_COUNTS))
            blob["line_whole"] = np.array(self.line_whole, dtype=np.int64)

        # Preserve the world's stream so a resumed run is not merely similar.
        state = self.rng.get_state()
        blob["rng_keys"] = state[1].astype(np.uint32)
        blob["rng_scalars"] = np.array([state[2], state[3], state[4]], dtype=np.float64)

        return blob

    @classmethod
    def from_checkpoint(cls, blob: Any, cfg: SimConfig) -> "GraphOfLife":
        """Rebuild a world saved by `to_checkpoint`."""
        world = cls(None, cfg, _empty=True)
        world.heads = build_heads(cfg)

        ids = blob["ids"].tolist()
        tokens = blob["tokens"].tolist()
        brain_ids = blob["brain_ids"].tolist()
        parent_brain_ids = blob["parent_brain_ids"].tolist()
        parent_ids = blob["parent_ids"].tolist()
        # Checkpoints written before ages were tracked have none. Guessing zero
        # here would say every agent is exactly as old as the run, which for a
        # world resumed at iteration 500 is a confident five-hundred-iteration
        # lie about a newborn. UNKNOWN_BIRTH says nothing instead, and agents
        # born after the resume get real ages.
        born_at = (blob["born_at"].tolist() if "born_at" in blob
                   else [UNKNOWN_BIRTH] * len(parent_ids))
        if cfg.pool == "family" and "tags" in blob:
            world.tag_of = {int(b): int(t) for b, t in zip(brain_ids, blob["tags"].tolist())}
        if cfg.locks and "locks" in blob:
            world.lock_of = {int(b): str(t) for b, t in zip(brain_ids, blob["locks"].tolist()) if t}
            world.key_of = {int(b): str(t) for b, t in zip(brain_ids, blob["keys"].tolist()) if t}

        # Before the edges, because adding one stamps it with this number.
        world.phase_count = (int(blob["phase_count"][0]) if "phase_count" in blob
                             else 0)

        world.G.add_nodes_from(ids)
        edge_list = blob["edges"].tolist()
        # A checkpoint written before upkeep was tracked has no history. Every
        # connection in it is treated as active for the first phase the resumed
        # run will execute, which spares them all one accounting rather than
        # cutting the whole graph on its first step — the same choice `born_at`
        # makes for ages, and the same one the seed graph gets.
        stamps = (blob["edge_active_at"].tolist() if "edge_active_at" in blob
                  else [world._first_unrun_phase()] * len(edge_list))
        for (a, b), when in zip(edge_list, stamps):
            world._add_edge(ids[a], ids[b])
            world.edge_active_at[world._edge_key(ids[a], ids[b])] = int(when)

        n_layers = int(blob["n_layers"][0])
        weights = [blob[f"W{i}"] for i in range(n_layers)]
        biases = [blob[f"b{i}"] for i in range(n_layers)]

        # A checkpoint carries weights, not the shape they were for. If the
        # architecture has moved since — a hidden layer resized, or a change in
        # how inputs reach the first one — the arrays still load and the run
        # then dies inside a matrix multiply several steps later, saying
        # nothing about why. Checked here, where the answer is still obvious.
        world.kind.check_checkpoint(cfg, blob)

        want = make_brain(cfg, 0).layer_sizes()
        got = [int(weights[0].shape[2])] + [int(w.shape[1]) for w in weights]
        if len(got) != len(want) or got != want:
            raise ValueError(
                f"this checkpoint was written for a brain of shape {got}, and "
                f"these settings describe one of shape {want}. A run can only "
                f"be resumed into the architecture it was saved from.")

        for i, u in enumerate(ids):
            brain = make_brain(cfg, int(brain_ids[i]))
            brain.parent_brain_id = int(parent_brain_ids[i])
            brain.weights = [w[i].copy() for w in weights]
            brain.biases = [b[i].copy() for b in biases]
            # A world kept without steps, played on under inherited_step, starts every brain at a founder's.
            if cfg.inherited_step and "brain_steps" in blob:
                brain.step = int(blob["brain_steps"][i])
            # A strategy written by hand is rebuilt from its id, a frozen one around the weights kept.
            if brain.brain_id >= STRATEGY_BASE:
                if KEPT_STRATEGY is None:
                    raise ValueError(f"this kept world holds a strategy written by hand (brain "
                                     f"{brain.brain_id}): import gol_strategies to rebuild it")
                brain = KEPT_STRATEGY(cfg, brain)

            world._register_agent(u, int(tokens[i]), brain,
                                  int(parent_ids[i]), born=int(born_at[i]))

        # Messages, if this checkpoint is new enough to carry them. An older one
        # simply has none, which is the state it was restored with before.
        if "msg_to" in blob:
            msg_to = blob["msg_to"].tolist()
            msg_from = blob["msg_from"].tolist()
            values = blob["msg_values"]
            for i, recipient in enumerate(msg_to):
                if recipient in world.messages:
                    world.messages[recipient][int(msg_from[i])] = values[i].tolist()

        if "scout_from" in blob:
            world.scouts = {int(u): int(v) for u, v in zip(blob["scout_from"].tolist(),
                                                           blob["scout_at"].tolist())
                            if u in world.tokens}

        counters = blob["counters"].tolist()
        world.next_agent_id, world.next_brain_id, world.iteration = (
            int(counters[0]), int(counters[1]), int(counters[2])
        )

        # The upkeep paid for each link, against the iteration just read. A
        # checkpoint without the record counts every link paid for the iteration
        # it resumes, as one without use counts every link used.
        if cfg.link_upkeep != "off":
            paid = (blob["edge_paid_at"].tolist() if "edge_paid_at" in blob
                    else [world.iteration] * len(edge_list))
            for (a, b), when in zip(edge_list, paid):
                world.edge_paid_at[world._edge_key(ids[a], ids[b])] = int(when)

        # The books go on from the checkpoint's; one without them begins its
        # books with what it holds.
        if "books" in blob:
            world.tokens_start, world.tokens_in, world.tokens_out = (int(x) for x in blob["books"].tolist())
        else:
            world.tokens_start = world.tokens_held()
        # A checkpoint written without a source, played on under source = node,
        # starts it on the lowest node id, as a new world starts it on its
        # first founder's node.
        if cfg.source == "node":
            if "source" in blob:
                kept = int(blob["source"][0])
                world.source = kept if kept >= 0 else None
            else:
                world.source = min(world.G.nodes()) if world.G.number_of_nodes() else None

        # Under islands, the nodes of one island hold one brain between them
        # again: the first node's, which every other's was a copy of. A
        # checkpoint without islands starts every node as an island of its own.
        if cfg.islands:
            marks = blob["islands"].tolist() if "islands" in blob else list(range(len(ids)))
            shared: Dict[int, Brain] = {}
            for u, island in zip(ids, marks):
                world.island_of[u] = int(island)
                world.brains[u] = shared.setdefault(int(island), world.brains[u])
            world.next_island_id = (int(blob["next_island"][0]) if "next_island" in blob
                                    else max(marks, default=-1) + 1)

        # What the senses remember; a checkpoint written without them remembers nothing.
        if "last_before" in blob:
            world.last_before = {int(u): int(t) for u, t in blob["last_before"].tolist()}
            world.last_stakes = {(int(w), int(v)): int(a) for w, v, a in blob["last_stakes"].tolist()}
            world.last_won = {int(v): int(w) for v, w in blob["last_won"].tolist()}
        if "last_gifts" in blob:
            world.last_gifts = {(int(g), int(t)): int(a) for g, t, a in blob["last_gifts"].tolist()}
        # A checkpoint written without lines starts every line at nought.
        if cfg.record_lines and "lines" in blob:
            world.lines = {int(u): [int(x) for x in row] for u, row in zip(ids, blob["lines"].tolist())}
            world.line_whole = [int(x) for x in blob["line_whole"].tolist()]

        scalars = blob["rng_scalars"].tolist()
        world.rng.set_state((
            "MT19937", blob["rng_keys"].astype(np.uint32),
            int(scalars[0]), int(scalars[1]), float(scalars[2]),
        ))

        return world


# ----------------------------------------------------------------------------
# Construction helper
# ----------------------------------------------------------------------------

def new_world(cfg: SimConfig) -> GraphOfLife:
    """Create a fresh world from a Watts-Strogatz seed graph."""
    # networkx draws from a stream of its own, which the world's does not
    # touch, so without passing the seed through the starting graph came out
    # different every time and a seeded run was not reproducible at all.
    G0 = nx.watts_strogatz_graph(n=cfg.resolved_n(), k=cfg.resolved_k(),
                                 p=cfg.rewire_p, seed=stream_seed(cfg))
    return GraphOfLife(G0, cfg)


def _main() -> None:
    """Headless run, for driving the engine without the web UI."""
    cfg = SimConfig()
    world = new_world(cfg)
    print(f"🌍 n={cfg.resolved_n()} k={cfg.resolved_k()} tokens={cfg.total_tokens}")

    t = 0
    try:
        while True:
            world.step(record_decisions=False)
            print(f"iteration {t}: nodes={world.G.number_of_nodes()} "
                  f"edges={world.G.number_of_edges()} tokens={sum(world.tokens.values())}")
            if world.is_extinct():
                print("⚠️ Extinction.")
                break
            t += 1
    except KeyboardInterrupt:
        print(f"\nstopped at iteration {t}")


if __name__ == "__main__":
    _main()

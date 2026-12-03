"""Graph of Life as small as it gets: the script the video builds, one rule at a time.

A world is three tables: who is linked to whom, how many tokens each agent holds, and each agent's brain. `step`
plays one iteration under a set of rules, and each stage of the video switches one more rule on (STAGES, below).
Nothing here is the notebook's engine (GraphOfLife.py): it is the same idea with everything left out that the
story can do without, so that every line can be shown on the screen.

    python3 research/video/life.py <stage> [iterations] [seed] [pictures]
plays a stage, prints what happens, and keeps the counts of every iteration and the pictures asked for (a list of
iterations, "50,200") in research/video/out/stages/<stage>-s<seed>.json
"""
import sys
import numpy as np

SEES, THINKS = 5, 8                     # what a brain reads about one candidate, and the width of its two layers
STAKE, JOIN, CUT, CHILD, KEEP = range(5)    # what it says about that candidate


class Brain:
    """A small neural network. Nobody trains it: it is drawn at random, and copies of it are changed a little."""

    def __init__(self, rng, weights=None, kind=None):
        sizes = [SEES, THINKS, THINKS, 5]
        self.weights = weights or [rng.normal(0, 1 / np.sqrt(a), (b, a + 1)) for a, b in zip(sizes, sizes[1:])]
        self.kind = kind if kind is not None else rng.random(3)      # a colour, handed down with the brain

    def __call__(self, columns):
        x = columns
        for layer, w in enumerate(self.weights):
            x = x @ w[:, :-1].T + w[:, -1]
            if layer < len(self.weights) - 1:
                x = np.tanh(x)
        return x

    def copy(self, rng, mutation):
        if not mutation:
            return self
        weights = [w + rng.normal(0, mutation, w.shape) for w in self.weights]
        kind = np.clip(self.kind + rng.normal(0, mutation, 3), 0, 1)
        return Brain(rng, weights, kind)


class World:
    def __init__(self, agents, tokens, seed):
        self.rng = np.random.default_rng(seed)
        self.links = {i: {(i - 1) % agents, (i + 1) % agents} for i in range(agents)}        # a ring
        self.tokens = {i: tokens // agents for i in range(agents)}
        self.brain = {i: Brain(self.rng) for i in range(agents)}
        self.newest = agents

    # ---- what an agent sees, and how a brain's numbers become whole tokens --------------------------------

    def look(self, u):
        """One column for each candidate: the agent itself, then its neighbours."""
        candidates = [u] + sorted(self.links[u])
        mine = [self.tokens[u], len(self.links[u])]
        columns = [mine + [self.tokens[v], len(self.links[v]), v == u] for v in candidates]
        return candidates, self.brain[u](np.log1p(np.array(columns, dtype=float)))

    @staticmethod
    def split(tokens, scores):
        """Whole tokens in proportion to the scores above zero; evenly, if none is."""
        scores = np.maximum(scores, 0)
        if scores.sum() == 0:
            scores = np.ones(len(scores))
        exact = tokens * scores / scores.sum()
        whole = np.floor(exact).astype(int)
        for i in np.argsort(whole - exact)[:tokens - whole.sum()]:
            whole[i] += 1
        return whole

    def link(self, u, v):
        if u != v:
            self.links[u].add(v), self.links[v].add(u)

    def unlink(self, u, v):
        self.links[u].discard(v), self.links[v].discard(u)

    def remove(self, u):
        for v in list(self.links[u]):
            self.unlink(u, v)
        del self.links[u], self.brain[u]
        return self.tokens.pop(u)

    # ---- one iteration ---------------------------------------------------------------------------------------

    def step(self, rules):
        self.reproduce(rules)
        if rules.get("game"):
            self.play(rules)
        if rules.get("tokens"):
            for u in [u for u in self.tokens if self.tokens[u] == 0]:
                bereft = sorted(self.links[u])
                self.remove(u)
                if rules.get("mend"):                       # the neighbours of the dead close the gap
                    for v, w in zip(bereft, bereft[1:]):
                        self.link(v, w)
        if rules.get("one_world"):
            self.keep_the_largest_piece()
        if rules.get("drift"):                              # no brain stays as it is for ever
            for u in self.brain:
                if self.rng.random() < rules["drift"]:
                    self.brain[u] = self.brain[u].copy(self.rng, rules["mutation"])

    def reproduce(self, rules):
        for u in list(self.links):
            candidates, says = self.look(u)
            yes, no = max(says[:, CHILD].mean(), 0), max(says[:, KEEP].mean(), 0)
            if rules.get("tokens"):
                gift = int(self.tokens[u] * yes / (yes + no)) if yes + no > 0 else self.tokens[u] // 2
            else:
                gift = yes > no
            if gift:
                child, self.newest = self.newest, self.newest + 1
                self.links[child], self.tokens[child] = set(), 0
                self.brain[child] = self.brain[u].copy(self.rng, rules.get("mutation", 0))
                if rules.get("tokens"):
                    self.tokens[u] -= gift
                    self.tokens[child] = gift
                for v, joins in zip(candidates, says[:, JOIN] > 0):
                    if joins:
                        self.link(child, v)
            if not rules.get("game"):                       # until the game decides it, the brain cuts links itself
                for v, cuts in zip(candidates[1:], says[1:, CUT] > 0):
                    if cuts:
                        self.unlink(u, v)

    def play(self, rules):
        stakes, used = {u: [] for u in self.links}, set()
        for u in self.links:
            candidates, says = self.look(u)
            for v, stake in zip(candidates, self.split(self.tokens[u], says[:, STAKE])):
                if stake:
                    stakes[v].append((stake, u))
                    used.add((u, v))
        winners = {}
        for v, placed in stakes.items():
            self.tokens[v] = sum(stake for stake, _ in placed)
            if placed:
                amounts = np.array([stake for stake, _ in placed], dtype=float)
                if rules.get("contest") == "raffle":            # every token staked is a ticket
                    chosen = self.rng.choice(len(placed), p=amounts / amounts.sum())
                else:                                           # the highest bidder takes the place
                    chosen = self.rng.choice(np.flatnonzero(amounts == amounts.max()))
                winners[v] = placed[chosen][1]
        brains = {v: self.brain[u] if u == v else self.brain[u].copy(self.rng, rules.get("mutation", 0))
                  for v, u in winners.items()}
        self.brain.update(brains)
        self.taken = sum(u != v for v, u in winners.items())
        if rules.get("cut_unused") == "both ends":          # a link lives only if both its ends staked across it
            for u in self.links:
                for v in [v for v in self.links[u] if (u, v) not in used or (v, u) not in used]:
                    self.unlink(u, v)
        elif rules.get("cut_unused"):                       # a link lives only if a token was staked across it
            for u in self.links:
                for v in [v for v in self.links[u] if (u, v) not in used and (v, u) not in used]:
                    self.unlink(u, v)

    def keep_the_largest_piece(self):
        pieces, seen = [], set()
        for start in self.links:
            if start not in seen:
                piece, edge = {start}, [start]
                while edge:
                    for v in self.links[edge.pop()]:
                        if v not in piece:
                            piece.add(v), edge.append(v)
                pieces.append(piece)
                seen |= piece
        if len(pieces) > 1:
            largest = max(pieces, key=len)
            estate = sum(self.remove(u) for piece in pieces if piece is not largest for u in piece)
            heirs = list(self.links)
            for u in self.rng.choice(heirs, estate):
                self.tokens[int(u)] += 1

    # ---- what the video reads off a world --------------------------------------------------------------------

    def census(self):
        n = len(self.links)
        held = np.sort(np.array([self.tokens[u] for u in self.links], dtype=float))
        total = held.sum()
        degrees = [len(s) for s in self.links.values()]
        gini = float((2 * np.arange(1, n + 1) - n - 1) @ held / (n * total)) if total else 0.0
        return {"agents": n, "links": sum(degrees) // 2, "most_links": max(degrees, default=0),
                "richest": float(held[-1] / total) if total else 0.0, "gini": gini,
                "brains": len({id(b) for b in self.brain.values()})}

    def picture(self):
        """Everything needed to draw the world as it stands."""
        ids = sorted(self.links)
        return {"agents": [int(u) for u in ids], "links": sorted((int(u), int(v)) for u in ids for v in self.links[u] if u < v),
                "tokens": [int(self.tokens[u]) for u in ids],
                "kinds": [[round(float(x), 3) for x in self.brain[u].kind] for u in ids]}


STAGES = {
    "1-free": {},
    "2-tokens": {"tokens": True},
    "3-game": {"tokens": True, "game": True, "one_world": True},
    "4-cut": {"tokens": True, "game": True, "cut_unused": True, "one_world": True},
    "5-mutation": {"tokens": True, "game": True, "cut_unused": True, "one_world": True, "mutation": 0.05},
    "5-mend": {"tokens": True, "game": True, "cut_unused": True, "one_world": True, "mutation": 0.05, "mend": True},
    "5-drift": {"tokens": True, "game": True, "cut_unused": True, "one_world": True, "mutation": 0.05, "drift": 0.2},
    "6-raffle-drift": {"tokens": True, "game": True, "cut_unused": True, "one_world": True, "mutation": 0.05,
                       "drift": 0.2, "contest": "raffle"},
    "7-both-ends": {"tokens": True, "game": True, "cut_unused": "both ends", "one_world": True, "mutation": 0.05,
                    "drift": 0.2, "contest": "raffle"},
    "6-raffle": {"tokens": True, "game": True, "cut_unused": True, "one_world": True, "mutation": 0.05,
                 "contest": "raffle"},
}


def play(stage, iterations=100, seed=1, pictures=(), limit=1_000_000, say=print):
    """Play a stage; return what was counted after every iteration, and the pictures asked for. A world that passes
    a million agents or a million links is stopped: the next iteration would take this script hours."""
    world = World(agents=100, tokens=10_000, seed=seed)
    counts, drawn = [dict(world.census(), t=0)], {}
    every = max(1, iterations // 20)
    for t in range(1, iterations + 1):
        world.step(STAGES[stage])
        c = dict(world.census(), t=t)
        counts.append(c)
        if t in pictures:
            drawn[t] = world.picture()
        over = c["agents"] > limit or c["links"] > limit or c["agents"] < 3
        if t % every == 0 or over:
            say(f"{t:6d}  agents {c['agents']:7d}  links {c['links']:8d}  most links {c['most_links']:6d}  "
                f"richest {c['richest']:.3f}  gini {c['gini']:.2f}  brains {c['brains']:5d}", flush=True)
        if over:
            break
    return counts, drawn


if __name__ == "__main__":
    import json
    import os
    stage = sys.argv[1]
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    pictures = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [iterations]
    counts, drawn = play(stage, iterations, seed, pictures)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "stages")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{stage}-s{seed}.json"), "w") as f:
        json.dump({"stage": stage, "seed": seed, "counts": counts, "pictures": drawn}, f)

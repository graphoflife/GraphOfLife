"""The plan of Experiment 80: which combinations of the switches of agent islands are played.

Islands have six switches (gol_config.ISLAND_SWITCHES), and 176 of their 192 combinations are worlds the engine
plays. That is too many to play each for long enough to see whether one island takes the world. So a part of them
is played, chosen so that the part is fair to every switch: every value of a switch is played about equally often,
and meets every value of every other switch about equally often. The effect of one switch can then be read as the
difference between the worlds that have one value and those that have the other, with the other switches averaged
out, although no two worlds differ in that switch alone.

How they are chosen: one combination at a time, always the one that leaves the counts of all pairs of values most
even (the smallest sum of their squares); among equals, the first in a fixed shuffled order. No chance decides it
twice differently.

    python3 research/islands/design.py           says what would be played and how even the choice is
    python3 research/islands/design.py --write   writes book/experiments/E80.json
"""
import itertools
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
from gol_config import ISLAND_SWITCHES, SimConfig          # noqa: E402

WORLDS = 48                                  # how many combinations are played
ITERATIONS = 1000                            # how long each world is played
FIRST_SEED = 8001                            # the first world's seed; the next has the next
#: How each value is said in a world's name; the first value of a switch is not named.
WORDS = {("births", "mutant"): "a changed child is an island", ("births", "always"): "every child is an island",
         ("stakes", "alone"): "stakes alone", ("tokens", "island"): "one pile",
         ("keeps", "tokens"): "the richest part keeps the brain", ("split", "chance"): "a part changes by chance",
         ("mutation", "node"): "nodes leave", ("mutation", "births"): "brains change at births only",
         ("mutation", "split"): "brains change at splits only"}


def playable():
    """Every combination of the switches the engine accepts, as a table of the switches that differ."""
    names = list(ISLAND_SWITCHES)
    out = []
    for values in itertools.product(*(ISLAND_SWITCHES[name] for name in names)):
        table = {name: value for name, value in zip(names, values) if value != ISLAND_SWITCHES[name][0]}
        try:
            SimConfig.for_new_run(islands=table or True).validate()
        except ValueError:
            continue
        out.append(dict(zip(names, values)))
    return out


def chosen(count=WORLDS):
    """`count` combinations, each chosen to keep every pair of values as evenly played as can be."""
    all_of_them = playable()
    order = np.random.RandomState(80).permutation(len(all_of_them))
    pairs = {}

    def cost_with(world):
        items = sorted(world.items())
        return sum(2 * pairs.get((a, b), 0) + 1 for a, b in itertools.combinations(items, 2))

    out, left = [], [all_of_them[i] for i in order]
    for _ in range(count):
        best = min(left, key=cost_with)                      # min keeps the first of equals
        left.remove(best)
        out.append(best)
        for pair in itertools.combinations(sorted(best.items()), 2):
            pairs[pair] = pairs.get(pair, 0) + 1
    return out


def name_of(world):
    said = [WORDS[item] for item in world.items() if item in WORDS]
    return "islands: " + (", ".join(said) if said else "every switch as it comes")


def table_of(world):
    table = {name: value for name, value in world.items() if value != ISLAND_SWITCHES[name][0]}
    return table or True


def counts(worlds):
    """How often each value is played, and the least and most often two values of different switches meet."""
    single = {(name, value): sum(w[name] == value for w in worlds)
              for name, values in ISLAND_SWITCHES.items() for value in values}
    meets = [sum(w[a] == x and w[b] == y for w in worlds)
             for a, b in itertools.combinations(ISLAND_SWITCHES, 2)
             for x in ISLAND_SWITCHES[a] for y in ISLAND_SWITCHES[b]
             if not ({a: x, b: y} == {"births": "joined", "mutation": "births"})]
    return single, min(meets), max(meets)


def plan(worlds):
    single, _, _ = counts(worlds)
    leave = single[("mutation", "node")]
    stay = len(worlds) - leave
    most, few = int(np.ceil(0.75 * stay)), int(np.floor(0.25 * leave))
    conditions = [{"name": name_of(world), "set": {"islands": table_of(world)}, "seeds": str(FIRST_SEED + k)}
                  for k, world in enumerate(worlds)]
    # The two worlds without islands take the plan's own seeds: the two after the last island world's.
    conditions += [{"name": "no islands, for comparison"}]
    return {
        "id": "E80",
        "title": "Agent islands: does one island take the world, and which rule prevents it?",
        "thesis": {
            "claim": "In a world of agent islands one island comes to hold most of the nodes within 1,000 "
                     "iterations, whatever the other rules are, with one exception: where every node's copy of "
                     "its island's brain may change after a game and a changed node leaves its island, no "
                     "island grows large.",
            "why": "It is the author's fear, said when they proposed islands on 3 December 2026: it does not take "
                   "long until the whole world is one large island, after which nothing can happen any more. It "
                   "is what happened where stakes were pooled by family: within 1,000 iterations one family held "
                   "98 agents in 100 (Experiment 46). An island is a pool too. Its nodes do not fight one another, "
                   "so what it holds is never lost inside it, and what it wins it keeps. Nodes that leave are the "
                   "one rule here that takes nodes from an island in proportion to its size: at B1's chance of "
                   "mutation one node in five of every island leaves after every game. It may be otherwise. No "
                   "world of islands has been played. Stakes counted alone may be enough to stop a large island, "
                   "because many small stakes then win nothing together. An island that stakes all its tokens as "
                   "one pile may take the world faster, or end it. A part that splits off with a changed brain "
                   "may be enough of a rival. And a world where nodes leave may be no world of islands at all, "
                   "only single nodes.",
            "confirm": f"{len(worlds)} worlds of B1 at 10,000 tokens with islands, each with another combination "
                       f"of the six switches of islands, chosen by research/islands/design.py so that every value "
                       f"of a switch meets every value of every other about equally often. Each world has a seed "
                       f"of its own and plays {ITERATIONS:,} iterations. A world is taken if the island with the "
                       f"most nodes holds more than half of all nodes, averaged over the world's last 200 "
                       f"iterations (the last 200 before it died out, if it does: 20 agents or fewer). The thesis "
                       f"holds if at least three quarters of the {stay} worlds where nodes do not leave are taken "
                       f"({most} or more), and at most one quarter of the {leave} worlds where nodes leave "
                       f"({few} or fewer).",
            "refute": f"Fewer than {most} of the {stay} worlds where nodes do not leave are taken, or more than "
                      f"{few} of the {leave} where they leave. Reported beside it, with no line drawn: for every "
                      f"value of every switch, the share of its worlds that are taken, the size of the largest "
                      f"island and the number of islands over the last 200 iterations; the iteration at which the "
                      f"largest island first held half the nodes; how many worlds died out; and, against the two "
                      f"worlds without islands, each world's agents, links to an agent and the share of all "
                      f"tokens its richest agent holds.",
        },
        "runs": {
            "baseline": "B1",
            "world": {"total_tokens": 10000},
            "seeds": f"{FIRST_SEED + len(worlds)}..{FIRST_SEED + len(worlds) + 1}",
            "iterations": ITERATIONS,
            "record": {"heavy_every": 25, "checkpoint_every": 100, "archive_every": 500},
            "workers": 4,
            "conditions": conditions,
        },
    }


if __name__ == "__main__":
    worlds = chosen()
    single, least, most = counts(worlds)
    print(f"{len(playable())} combinations can be played; {len(worlds)} are chosen")
    for name, values in ISLAND_SWITCHES.items():
        print(f"  {name:9s}", ", ".join(f"{value} {single[(name, value)]}" for value in values))
    print(f"  two values of different switches meet {least} to {most} times")
    if "--write" in sys.argv:
        with open(os.path.join(ROOT, "book", "experiments", "E80.json"), "w", encoding="utf-8") as f:
            json.dump(plan(worlds), f, indent=1, ensure_ascii=False)
            f.write("\n")
        print("book/experiments/E80.json written")

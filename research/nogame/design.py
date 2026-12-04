"""The plan of Experiment 81: worlds without the game, in every combination of four settings.

Without the game (game = false) an iteration is only its reproduction phase. Four settings then say how a link can
end and where the tokens of the dead go, and every one of their 24 combinations is played:

    prune_after      never (no link dies unused) or reproduction (a link dies if no gift crossed it that iteration)
    allow_gifting    off or on
    link_cut         off, either (a link is cut if one end says so) or both
    redistribution   uniform (the tokens of the dead go to survivors drawn evenly) or local (to the nearest living)

    python3 research/nogame/design.py           lists the worlds
    python3 research/nogame/design.py --write   writes book/experiments/E81.json
"""
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
from gol_config import SimConfig          # noqa: E402

ITERATIONS = 500
#: Added on 4 December 2026, after the first worlds had begun: a world may take this many hours of playing. Where
#: no link dies unused, worlds grew to 60 and to 230 links an agent, and one alone needed about 15 hours more.
BUDGET_HOURS = 2
FIRST_SEED = 8101
SETTINGS = {"prune_after": ("never", "reproduction"), "allow_gifting": (False, True),
            "link_cut": ("off", "either", "both"), "redistribution": ("uniform", "local")}
WORDS = {("prune_after", "never"): "no link dies unused", ("prune_after", "reproduction"): "unused links die",
         ("allow_gifting", False): "no gifts", ("allow_gifting", True): "gifts",
         ("link_cut", "off"): "nobody cuts", ("link_cut", "either"): "either end cuts",
         ("link_cut", "both"): "both ends cut",
         ("redistribution", "uniform"): "the dead leave to anyone", ("redistribution", "local"): "the dead leave to the nearest"}


def worlds():
    out = []
    for values in itertools.product(*SETTINGS.values()):
        world = {"game": False, **dict(zip(SETTINGS, values))}
        SimConfig.for_new_run(**world).validate()
        out.append(world)
    return out


def name_of(world):
    return "no game: " + ", ".join(WORDS[(key, world[key])] for key in SETTINGS)


def plan():
    with open(os.path.join(ROOT, "book", "experiments", "B1.json"), encoding="utf-8") as f:
        b1 = json.load(f)["settings"]
    # A plan names only what differs from its baseline.
    conditions = [{"name": name_of(world), "set": {k: v for k, v in world.items() if b1[k] != v},
                   "seeds": str(FIRST_SEED + k)} for k, world in enumerate(worlds())]
    # The two worlds with the game are B1 as it is, with the seeds the plan itself names.
    conditions.append({"name": "B1 with the game, for comparison"})
    last = FIRST_SEED + len(conditions) - 1
    return {
        "id": "E81",
        "title": "A world without the game: is staying connected enough of a pressure, and do gifts decide who "
                 "grows old?",
        "thesis": {
            "claim": "In a world without the game whose unused links die, gifts decide how long an agent lives. "
                     "Without gifts an agent stays in the world only while it makes new links, so nobody grows "
                     "old; with gifts agents keep their links and grow older.",
            "why": "It is the author's own conjecture, said when they asked for this world on 4 December 2026: if "
                   "links are killed for being unused, gifting will be an important feature, because otherwise no "
                   "link can be active during reproduction. That follows from the rules. Without the game a token "
                   "crosses a link only as a gift. A link counts as used in the phase it is made, and is judged "
                   "from the next iteration on. So without gifts every link is gone one iteration after it was "
                   "made, and an agent is part of the largest piece only through the links of that iteration: its "
                   "newborn children's, and its own if it was just born. Whoever has no child is cut off and "
                   "culled. With gifts a link lives as long as one of its ends sends a token across it every "
                   "iteration. It may be otherwise. A brain has to gift, and the first brains are random; gifts "
                   "move tokens to others, and nothing here rewards holding or giving them; a cut by choice or a "
                   "local estate may matter more than gifts; and a world of either kind may die out or grow too "
                   "slow to play before anything can be read.",
            "confirm": f"24 worlds of B1 at 10,000 tokens without the game, one for every combination of four "
                       f"settings: unused links never die or die after reproduction; gifts off or on; no agent can "
                       f"cut a link, either end can, or both ends must; the tokens of the dead go to survivors "
                       f"drawn evenly or to the nearest living. Each world has a seed of its own and plays "
                       f"{ITERATIONS} iterations. Twelve of them have unused links that die; they are six pairs "
                       f"that differ in gifts alone. An agent's age is the number of iterations it has lived; a "
                       f"world's age is the median age of its agents, averaged over the frames after reproduction "
                       f"of its last 200 iterations (the last 200 it had, if it died out or was stopped as too "
                       f"slow). The thesis holds if in at least five of the six pairs the world with gifts is the "
                       f"older one.",
            "refute": "In two or more of the six pairs the world without gifts is as old or older. Reported "
                      "beside it, with no line drawn: for all 24 worlds whether they lived, died out (20 agents or "
                      "fewer) or were stopped as too slow; agents, agents to a token, links to an agent, births "
                      "and culled agents to an agent and iteration, links cut by choice and links that died "
                      "unused, the richest agent's share and the dimension, over the last 200 iterations; each "
                      "setting's two or three values against each other; and two worlds of B1 with the game.",
        },
        "runs": {
            "baseline": "B1",
            "world": {"total_tokens": 10000},
            "seeds": f"{last}..{last + 1}",
            "iterations": ITERATIONS,
            "budget_hours": BUDGET_HOURS,
            "record": {"heavy_every": 25, "checkpoint_every": 50, "archive_every": 250},
            "workers": 4,
            "conditions": conditions,
        },
    }


if __name__ == "__main__":
    for k, world in enumerate(worlds()):
        print(FIRST_SEED + k, name_of(world))
    if "--write" in sys.argv:
        with open(os.path.join(ROOT, "book", "experiments", "E81.json"), "w", encoding="utf-8") as f:
            json.dump(plan(), f, indent=1, ensure_ascii=False)
            f.write("\n")
        print("book/experiments/E81.json written")

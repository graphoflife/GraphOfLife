# Computational complexity: what a world costs to run

> [!question] Questions of this page
> - How does the work of one [iteration](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") grow with the size of a world?
> - What keeps a world from growing until no computer can run it?
> - Where could the cost grow faster than the world?

## In short

The work of one iteration grows in proportion to the size of the world:
twice the [agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") and links, twice the time. In the language of computer
science the cost is linear, O(n). Two rules make this so, and both come from
physics:

- **Locality.** An agent looks only at itself and its [neighbours](the-world.md#the-network "An agent joined to another by a connection.").
- **Conservation.** Every agent needs a [token](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes."), and a link lasts only while tokens cross it.

So a world's size is capped by its tokens, and each step costs what the
world holds. Measured over 570 recorded runs whose size changed at least
two-fold, the time per iteration grew with the agents to the power 0.96
([median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.")), and pooled over all runs to the power 1.01.

## What "linear" means

Computer scientists describe how the work of a program grows with the size
of its input, ignoring fixed factors. A program is:

- **O(n), linear**, if doubling the input doubles the work;
- **O(n²), quadratic**, if doubling the input quadruples it. That happens,
  for example, when every agent looks at every other agent.

The difference decides what can be run. A quadratic world of 10,000 agents
is ten thousand times as costly as one of 100. A linear one is only a hundred
times as costly. A program that is linear can be made large; one that is
quadratic cannot.

## The work of one iteration

Almost all the time of an iteration goes into the
[brains](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions."). In each phase every agent looks at itself and
at each neighbour. One look is one pass of a [candidate](one-iteration.md#phase-1-reproduction "An agent itself and each of its neighbours, the ones its brain looks at when it decides.")'s column through the
brain ([What a brain sees](rules-in-detail.md#what-a-brain-sees)). With n agents and E links, a phase makes
n + 2E looks: one at itself for each agent, and each link is looked across
from both ends. A look costs about as much as the brain has weights. So:

> time of a phase ≈ (n + 2E) × weights per brain

The rest of an iteration (moving tokens, cutting unused links, finding the
largest piece of the network for the cull, sharing out the tokens of the
dead) visits each agent and each link a few times. It adds work in
proportion to n + E too.

The cost is linear only if the links are, so the next question is what keeps
both n and E in proportion to something fixed.

## What keeps a world finite

**Agents are limited by tokens.** An agent with no token starves and is
removed in the [cleanup](one-iteration.md#cleanup "The end of every phase: only the largest connected piece of the network lives on, and the tokens of the dead are shared out."). So a world of T tokens never holds more than T
agents. In practice it holds far fewer: across the lab's runs, a settled
world holds about one agent for every six tokens (`agentsPerToken` = 0.165
in the lab's cost model, `GraphOfLifeRuns/.lab/costs.json`). The total
number of tokens is chosen when a world is made, and the rules never change
it ([Conservation](physical-inspiration.md#conservation)). So the number of tokens is the one setting
that fixes a world's scale.

**Links are limited by use, or by a cap or a price.** Three rules keep
links in proportion to agents, and every [baseline](b1-and-b2.md "The stated rules an experiment starts from: B1 or B2. Drawn worlds are stored as changes from B1, but judged against each other.") has at least one:

- **Unused links lapse** ([`prune_after`](settings.md#prune_after)). In the first baseline, a link that no
  token crossed in a [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") is cut at the end of it. Each token that is staked
  crosses at most one link, so after every game there are at most as many
  links as tokens.
- **A cap on links per agent** ([`valence`](settings.md#valence)). The second baseline's agents may
  choose at most 8 links. Then there are at most four links per agent.
- **A price for a link** ([`link_token`](settings.md#link_token)). Every link holds a token. Then there
  are at most as many links as tokens.

A world with none of these could grow links faster than agents, and its
cost would then follow the links.

## What was measured

Every run of the lab records, with each game's statistics, the wall time of
the iteration. `research/complexity/scaling.py` reads the last 2,000 rows of
every timed run (749 runs). It leaves out the rows with the heavy
statistics, which cost more because of the measuring, not because of the
world. Then it fits how the time grows with size.

| reading | result |
|---|---|
| runs whose size changed at least two-fold within the run | 570 |
| time against agents, within a run: the exponent | median 0.96 (quartiles 0.78 to 1.06) |
| runs with an exponent between 0.8 and 1.2 | 359 of 570 |
| runs with an exponent above 1.2 | 62 of 570 |
| time against agents and links together, within a run | median 0.94 (quartiles 0.74 to 1.04); 43 above 1.2 |
| pooled over 38,543 iterations, per 10,000 brain weights | exponent 1.01 |

An exponent of 1 is linear and 2 is quadratic. The world's cost is linear.
The figure in [What a simulation costs](runs-and-records.md#what-a-simulation-costs) shows the same: seconds per
iteration lie along a straight line through the agents alive.

## Where the cost could grow faster

- **Links that never lapse.** The runs that grew faster than their agents
  are mostly ones where unused links are never cut
  ([`prune_after`](settings.md#prune_after) = `never`, and worlds without the game). There links pile
  up faster than agents. Counted by agents and links together, fewer runs
  grow faster than linearly (43 instead of 62). The cost follows the links,
  as the formula above says.
- **[Hubs](measuring-networks.md#stars-and-hubs "An agent joined to far more agents than most; a star is a world held together by a single hub.").** A star world has one agent with a great many links; the largest
  recorded had 24,112. That agent's look costs as much as thousands of
  ordinary ones. But each of those links is also a neighbour's link, so the
  total is still n + 2E.
- **Measurements.** Some statistics, such as a network's [dimension](measuring-space.md#three-ways-to-measure-a-networks-dimension "How fast the number of agents within a distance grows with the distance: as its square in a plane, its cube in space.") or its
  [diameter](measuring-networks.md#radius-and-diameter "The longest of the shortest paths between two agents of a world."), cost more than linear time. They are measured only at every 50th
  game and never change the world.
- **Noise.** Runs share the computer with other work, so a run whose
  iterations take a fraction of a second can show a slope far from 1 by
  chance. Small worlds of 10,000 tokens are over-represented among the
  steep ones.

## Why it was built this way

Physics was the first source of the rules ([Physical inspiration](physical-inspiration.md#why-agents-and-links-are-limited)). In physics a
finite amount of energy limits how much matter there can be. And every piece
of matter is moved only by what is near it, so the work of the universe in
one moment is in proportion to what it holds. Graph of Life copies both:
tokens limit the agents and links, and locality makes each step's work
linear. The two together are what let a world of 50,000 tokens run on one
computer for thousands of iterations.

The same two limits are also a choice that shapes what can evolve: with
tokens conserved, one agent's gain is another's loss. [Designing for open-ended evolution](designing-for-open-ended-evolution.md)
asks what that choice costs.

## Where to go next

- [Physical inspiration](physical-inspiration.md): the ideas from physics behind the rules.
- [How runs are made, recorded and costed](runs-and-records.md#what-a-simulation-costs): the lab's cost model.
- [Every setting](settings.md): the rules that limit links.

## How this was made

`python3 research/complexity/scaling.py` (with `GOL_RUNS_DIR` set) reads the
timed runs through `gol_costs.samples` and writes
`research/complexity/scaling.json`, which holds every number of the table.
The share of agents per token is the lab's cost model
(`gol_lab.py costs`).

## How our view changed

- **12 December 2026.** Written at the author's request, with the
  measurement made for it.

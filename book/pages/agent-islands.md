# Agent islands: does one island take the world?

> [!question] Questions of this page
> - What happens when an [agent](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") is not one node but a whole island of nodes with one [brain](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.")?
> - Does one island come to hold the whole world, so that nothing can happen any more?
> - Which rule, if any, prevents it?

## In short

On 3 December 2026 the author proposed a new kind of agent. It does not
live on one node. It lives on an island: a set of nodes that are joined to
one another and share one brain. The [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") is played only where two islands
meet, and a node that is won joins the winner's island.

The author's fear came with the idea: it may not take long until the whole
world is one large island, and then nothing can happen any more. This page
asks whether that is so, and which rule prevents it. The [engine](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") can play
islands since 4 December 2026 ([`islands`](settings.md#islands)).
Experiment 80 is planned, and nothing of it is played yet.

## What an island is

- **One brain, many nodes.** The brain is asked once for every node of its
  island. It sees what a brain always sees, and more: whether a [neighbour](the-world.md#the-network "An agent joined to another by a connection.") is
  a node of its own island, how many [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") and nodes its island has, how
  many foreign islands and foreign nodes it touches, and the same four
  numbers of each neighbour's island.
- **The game at the border.** Inside an island tokens only move, at no
  risk. A node is contested only if another island stakes on it. The node
  joins the island that wins it.
- **A split.** An island that is cut in two falls into its parts. One part
  keeps the brain. Every other part becomes an island of its own with a
  copy of the brain.
- **The start.** A [founder](rules-in-detail.md#the-starting-ring "One of the agents a world starts with, each holding the same tokens, on a ring with a few shortcuts.") and those of its neighbours that are still free
  start as one island.

## The six switches

The author answered eight open questions about islands on 4 December 2026
and asked for most answers as switches, so that their combinations can be
played against each other. The [settings page](settings.md#islands) says
what each does. In a few words:

| switch | values | what it decides |
|---|---|---|
| `births` | joined, mutant, always | whether a child is a node of its parent's island or a new island |
| `stakes` | summed, alone | whether an island's stakes on one node count together |
| `tokens` | node, island | whether a node stakes what it holds, or the island stakes all its tokens as one pile |
| `keeps` | nodes, tokens | which part of a split island keeps the brain |
| `split` | changed, chance | whether a part that leaves takes a changed brain for certain |
| `mutation` | island, node, births, split | when brains change; under `node` a node whose copy changed leaves its island |

Of the 192 combinations the engine plays 176. The other 16 are refused,
because births that are `joined` change no brain, so `mutation` = births
would be the same world as `mutation` = split.

## Which combinations are played

<!-- experiment E80 -->

176 worlds are too many to play each for long enough. Experiment 80 plays
48 of them, each for 1,000 [iterations](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game."). They are chosen so that the choice
is fair to every switch: every value of a switch is played about equally
often, and meets every value of every other switch about equally often.

| switch | how many of the 48 worlds have each value |
|---|---|
| `births` | joined 16, mutant 16, always 16 |
| `stakes` | summed 24, alone 24 |
| `tokens` | node 24, island 24 |
| `keeps` | nodes 24, tokens 24 |
| `split` | changed 24, chance 24 |
| `mutation` | island 12, node 12, births 11, split 13 |

Two values of different switches meet in 3 to 13 worlds. So the effect of
one switch can be read as the difference between the worlds that have one
value and the worlds that have the other, with the other switches averaged
out. No two worlds differ in one switch alone, and every world has a [seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.")
of its own, so a difference between two single worlds says little. Two
worlds without islands are played beside them for comparison.

Why 1,000 iterations: where stakes were pooled by family, one family held
98 agents in 100 within the first 1,000 iterations
([Stakes pooled by family](stakes-pooled-by-family.md)).

<!-- thesis E80 -->
> [!quote] The thesis of Experiment 80, written down before any of its runs existed
> **The claim.** In a world of agent islands one island comes to hold most of the nodes within 1,000 iterations, whatever the other rules are, with one exception: where every node's copy of its island's brain may change after a game and a changed node leaves its island, no island grows large.
>
> **Why it would be so.** It is the author's fear, said when they proposed islands on 3 December 2026: it does not take long until the whole world is one large island, after which nothing can happen any more. It is what happened where stakes were pooled by family: within 1,000 iterations one family held 98 agents in 100 (Experiment 46). An island is a pool too. Its nodes do not fight one another, so what it holds is never lost inside it, and what it wins it keeps. Nodes that leave are the one rule here that takes nodes from an island in proportion to its size: at B1's chance of mutation one node in five of every island leaves after every game. It may be otherwise. No world of islands has been played. Stakes counted alone may be enough to stop a large island, because many small stakes then win nothing together. An island that stakes all its tokens as one pile may take the world faster, or end it. A part that splits off with a changed brain may be enough of a rival. And a world where nodes leave may be no world of islands at all, only single nodes.
>
> **It holds if:** 48 worlds of B1 at 10,000 tokens with islands, each with another combination of the six switches of islands, chosen by research/islands/design.py so that every value of a switch meets every value of every other about equally often. Each world has a seed of its own and plays 1,000 iterations. A world is taken if the island with the most nodes holds more than half of all nodes, averaged over the world's last 200 iterations (the last 200 before it died out, if it does: 20 agents or fewer). The thesis holds if at least three quarters of the 36 worlds where nodes do not leave are taken (27 or more), and at most one quarter of the 12 worlds where nodes leave (3 or fewer).
>
> **It fails if:** Fewer than 27 of the 36 worlds where nodes do not leave are taken, or more than 3 of the 12 where they leave. Reported beside it, with no line drawn: for every value of every switch, the share of its worlds that are taken, the size of the largest island and the number of islands over the last 200 iterations; the iteration at which the largest island first held half the nodes; how many worlds died out; and, against the two worlds without islands, each world's agents, links to an agent and the share of all tokens its richest agent holds.
<!-- /thesis -->

*Planned; the result follows here when the runs are played.*

<!-- runs E80 -->
> [!info]- The runs behind this page
> **50 runs.** Every condition below is run once for each of its seeds, for 1,000 iterations — or until its world dies out. Every setting is that of the baseline **B1** (the algorithm exactly as a new run is offered it) unless the condition changes it ([At a glance](settings.md#at-a-glance)).
>
> - **islands: a changed child is an island, stakes alone, the richest part keeps the brain** — changes `islands` = births = mutant, keeps = tokens, stakes = alone; 10,000 tokens; seeds 8001. Run `B1-10000-a8e19e-s8001`.
> - **islands: one pile, the richest part keeps the brain, a part changes by chance, brains change at splits only** — changes `islands` = keeps = tokens, mutation = split, split = chance, tokens = island; 10,000 tokens; seeds 8002. Run `B1-10000-ca4231-s8002`.
> - **islands: every child is an island, a part changes by chance, brains change at births only** — changes `islands` = births = always, mutation = births, split = chance; 10,000 tokens; seeds 8003. Run `B1-10000-41301c-s8003`.
> - **islands: stakes alone, one pile, nodes leave** — changes `islands` = mutation = node, stakes = alone, tokens = island; 10,000 tokens; seeds 8004. Run `B1-10000-b05135-s8004`.
> - **islands: every child is an island, the richest part keeps the brain, nodes leave** — changes `islands` = births = always, keeps = tokens, mutation = node; 10,000 tokens; seeds 8005. Run `B1-10000-48d16f-s8005`.
> - **islands: every child is an island, stakes alone, one pile, a part changes by chance** — changes `islands` = births = always, split = chance, stakes = alone, tokens = island; 10,000 tokens; seeds 8006. Run `B1-10000-3ce34d-s8006`.
> - **islands: a changed child is an island, one pile, brains change at births only** — changes `islands` = births = mutant, mutation = births, tokens = island; 10,000 tokens; seeds 8007. Run `B1-10000-5311dd-s8007`.
> - **islands: a changed child is an island, stakes alone, the richest part keeps the brain, a part changes by chance, brains change at splits only** — changes `islands` = births = mutant, keeps = tokens, mutation = split, split = chance, stakes = alone; 10,000 tokens; seeds 8008. Run `B1-10000-9803ab-s8008`.
> - **islands: brains change at splits only** — changes `islands` = mutation = split; 10,000 tokens; seeds 8009. Run `B1-10000-4abb64-s8009`.
> - **islands: every child is an island, stakes alone, one pile, the richest part keeps the brain, brains change at births only** — changes `islands` = births = always, keeps = tokens, mutation = births, stakes = alone, tokens = island; 10,000 tokens; seeds 8010. Run `B1-10000-bb2435-s8010`.
> - **islands: a changed child is an island, one pile, the richest part keeps the brain, a part changes by chance, nodes leave** — changes `islands` = births = mutant, keeps = tokens, mutation = node, split = chance, tokens = island; 10,000 tokens; seeds 8011. Run `B1-10000-3c9500-s8011`.
> - **islands: stakes alone, a part changes by chance, nodes leave** — changes `islands` = mutation = node, split = chance, stakes = alone; 10,000 tokens; seeds 8012. Run `B1-10000-dd6cb8-s8012`.
> - **islands: one pile, the richest part keeps the brain, a part changes by chance** — changes `islands` = keeps = tokens, split = chance, tokens = island; 10,000 tokens; seeds 8013. Run `B1-10000-255276-s8013`.
> - **islands: a changed child is an island** — changes `islands` = births = mutant; 10,000 tokens; seeds 8014. Run `B1-10000-6ac6d6-s8014`.
> - **islands: every child is an island, stakes alone, one pile, brains change at splits only** — changes `islands` = births = always, mutation = split, stakes = alone, tokens = island; 10,000 tokens; seeds 8015. Run `B1-10000-b45164-s8015`.
> - **islands: a changed child is an island, stakes alone, the richest part keeps the brain, a part changes by chance, brains change at births only** — changes `islands` = births = mutant, keeps = tokens, mutation = births, split = chance, stakes = alone; 10,000 tokens; seeds 8016. Run `B1-10000-270a0e-s8016`.
> - **islands: stakes alone, the richest part keeps the brain** — changes `islands` = keeps = tokens, stakes = alone; 10,000 tokens; seeds 8017. Run `B1-10000-087f43-s8017`.
> - **islands: every child is an island, a part changes by chance, nodes leave** — changes `islands` = births = always, mutation = node, split = chance; 10,000 tokens; seeds 8018. Run `B1-10000-00cd5c-s8018`.
> - **islands: a changed child is an island, stakes alone, one pile, a part changes by chance, brains change at splits only** — changes `islands` = births = mutant, mutation = split, split = chance, stakes = alone, tokens = island; 10,000 tokens; seeds 8019. Run `B1-10000-1e903c-s8019`.
> - **islands: every child is an island, one pile, the richest part keeps the brain, brains change at births only** — changes `islands` = births = always, keeps = tokens, mutation = births, tokens = island; 10,000 tokens; seeds 8020. Run `B1-10000-15e6e3-s8020`.
> - **islands: stakes alone, one pile, the richest part keeps the brain, nodes leave** — changes `islands` = keeps = tokens, mutation = node, stakes = alone, tokens = island; 10,000 tokens; seeds 8021. Run `B1-10000-1885aa-s8021`.
> - **islands: every child is an island, the richest part keeps the brain, a part changes by chance, brains change at splits only** — changes `islands` = births = always, keeps = tokens, mutation = split, split = chance; 10,000 tokens; seeds 8022. Run `B1-10000-6725ac-s8022`.
> - **islands: a changed child is an island, one pile** — changes `islands` = births = mutant, tokens = island; 10,000 tokens; seeds 8023. Run `B1-10000-942b65-s8023`.
> - **islands: stakes alone, a part changes by chance** — changes `islands` = split = chance, stakes = alone; 10,000 tokens; seeds 8024. Run `B1-10000-80cfa9-s8024`.
> - **islands: a changed child is an island, stakes alone, brains change at births only** — changes `islands` = births = mutant, mutation = births, stakes = alone; 10,000 tokens; seeds 8025. Run `B1-10000-a8e7d2-s8025`.
> - **islands: every child is an island, stakes alone, one pile, the richest part keeps the brain, a part changes by chance, brains change at births only** — changes `islands` = births = always, keeps = tokens, mutation = births, split = chance, stakes = alone, tokens = island; 10,000 tokens; seeds 8026. Run `B1-10000-4f5a1f-s8026`.
> - **islands: the richest part keeps the brain, brains change at splits only** — changes `islands` = keeps = tokens, mutation = split; 10,000 tokens; seeds 8027. Run `B1-10000-a2ec68-s8027`.
> - **islands: a changed child is an island, one pile, a part changes by chance, nodes leave** — changes `islands` = births = mutant, mutation = node, split = chance, tokens = island; 10,000 tokens; seeds 8028. Run `B1-10000-d3e797-s8028`.
> - **islands: every child is an island, stakes alone, the richest part keeps the brain, nodes leave** — changes `islands` = births = always, keeps = tokens, mutation = node, stakes = alone; 10,000 tokens; seeds 8029. Run `B1-10000-8302af-s8029`.
> - **islands: one pile, a part changes by chance** — changes `islands` = split = chance, tokens = island; 10,000 tokens; seeds 8030. Run `B1-10000-9b59e7-s8030`.
> - **islands: a changed child is an island, stakes alone, one pile, the richest part keeps the brain, brains change at splits only** — changes `islands` = births = mutant, keeps = tokens, mutation = split, stakes = alone, tokens = island; 10,000 tokens; seeds 8031. Run `B1-10000-c3d601-s8031`.
> - **islands: every child is an island, brains change at splits only** — changes `islands` = births = always, mutation = split; 10,000 tokens; seeds 8032. Run `B1-10000-763ef9-s8032`.
> - **islands: a changed child is an island, the richest part keeps the brain, a part changes by chance, brains change at births only** — changes `islands` = births = mutant, keeps = tokens, mutation = births, split = chance; 10,000 tokens; seeds 8033. Run `B1-10000-c4b15a-s8033`.
> - **islands: stakes alone, one pile, a part changes by chance, nodes leave** — changes `islands` = mutation = node, split = chance, stakes = alone, tokens = island; 10,000 tokens; seeds 8034. Run `B1-10000-34330b-s8034`.
> - **islands: every child is an island, one pile, the richest part keeps the brain, a part changes by chance** — changes `islands` = births = always, keeps = tokens, split = chance, tokens = island; 10,000 tokens; seeds 8035. Run `B1-10000-fa5dc4-s8035`.
> - **islands: every child is an island, stakes alone, a part changes by chance, brains change at births only** — changes `islands` = births = always, mutation = births, split = chance, stakes = alone; 10,000 tokens; seeds 8036. Run `B1-10000-462ec3-s8036`.
> - **islands: the richest part keeps the brain, nodes leave** — changes `islands` = keeps = tokens, mutation = node; 10,000 tokens; seeds 8037. Run `B1-10000-63437e-s8037`.
> - **islands: a changed child is an island, stakes alone, one pile, brains change at splits only** — changes `islands` = births = mutant, mutation = split, stakes = alone, tokens = island; 10,000 tokens; seeds 8038. Run `B1-10000-a90410-s8038`.
> - **islands: a changed child is an island, stakes alone, the richest part keeps the brain, a part changes by chance** — changes `islands` = births = mutant, keeps = tokens, split = chance, stakes = alone; 10,000 tokens; seeds 8039. Run `B1-10000-e46849-s8039`.
> - **islands: every child is an island, one pile, brains change at births only** — changes `islands` = births = always, mutation = births, tokens = island; 10,000 tokens; seeds 8040. Run `B1-10000-20c7c7-s8040`.
> - **islands: a part changes by chance, brains change at splits only** — changes `islands` = mutation = split, split = chance; 10,000 tokens; seeds 8041. Run `B1-10000-4edeed-s8041`.
> - **islands: stakes alone, one pile, the richest part keeps the brain** — changes `islands` = keeps = tokens, stakes = alone, tokens = island; 10,000 tokens; seeds 8042. Run `B1-10000-a91c3c-s8042`.
> - **islands: a changed child is an island, nodes leave** — changes `islands` = births = mutant, mutation = node; 10,000 tokens; seeds 8043. Run `B1-10000-e4695f-s8043`.
> - **islands: every child is an island, stakes alone, one pile, the richest part keeps the brain, a part changes by chance, nodes leave** — changes `islands` = births = always, keeps = tokens, mutation = node, split = chance, stakes = alone, tokens = island; 10,000 tokens; seeds 8044. Run `B1-10000-20187e-s8044`.
> - **islands: every child is an island, stakes alone** — changes `islands` = births = always, stakes = alone; 10,000 tokens; seeds 8045. Run `B1-10000-061c2b-s8045`.
> - **islands: a changed child is an island, one pile, the richest part keeps the brain, a part changes by chance, brains change at births only** — changes `islands` = births = mutant, keeps = tokens, mutation = births, split = chance, tokens = island; 10,000 tokens; seeds 8046. Run `B1-10000-70a61f-s8046`.
> - **islands: stakes alone, a part changes by chance, brains change at splits only** — changes `islands` = mutation = split, split = chance, stakes = alone; 10,000 tokens; seeds 8047. Run `B1-10000-f0af9c-s8047`.
> - **islands: one pile, the richest part keeps the brain, brains change at splits only** — changes `islands` = keeps = tokens, mutation = split, tokens = island; 10,000 tokens; seeds 8048. Run `B1-10000-afff21-s8048`.
> - **no islands, for comparison** — changes nothing: B1 as it is; 10,000 tokens; seeds 8049 to 8050. Runs `B1-10000-s8049` … `B1-10000-s8050`.
>
> To make these runs again: `python3 gol_lab.py run E80`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each run writes its settings, seed and engine version beside its frames, in `GraphOfLifeRuns/<run>/meta.json` and `provenance.json`.
<!-- /runs -->

## How it will be read

- **Taken or not.** For every world: the share of all nodes in its largest
  island, averaged over its last 200 iterations. Above one half, the world
  is taken. The thesis is judged by counting taken worlds.
- **Each switch.** For every value of every switch: how many of its worlds
  are taken, how large the largest island is and how many islands there
  are. This is reported with no line drawn.
- **When.** The iteration at which the largest island first held half the
  nodes.
- **Whether it is still a world.** How many worlds died out, and each
  world's agents, links and richest agent beside the two worlds without
  islands.

In the Viewer a world of islands can be looked at directly: a node coloured
by its island, a histogram of the tokens or the nodes of every island, and
the number of islands and the size of the largest one over time.

## Where to go next

- [Stakes pooled by family](stakes-pooled-by-family.md): the worlds in
  which one family took everything, and what life in them was like.
- [The settings](settings.md#islands): every rule of islands, switch by
  switch.
- [Where the search stands](where-the-search-stands.md): what the notebook
  has found so far, and what is asked next.

## How this was made

The plan is `book/experiments/E80.json`. It is written by
`research/islands/design.py`, which chooses the 48 combinations and counts
how often the values meet. The count of 176 playable combinations is that
script's too.

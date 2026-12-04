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

Experiment 80 played 48 worlds of islands for 1,000 [iterations](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") each, and
was read on 4 December 2026.

- **The thesis fails by its own line.** It said one island takes the world
  under nearly every rule. One island took 16 of the 36 worlds where nodes
  do not leave their island; the thesis asked for 27.
- **Its exception held.** Where a node whose copy of the brain changed
  leaves its island, no island grew: 0 of 12 worlds were taken. But those
  are hardly worlds of islands. Their islands hold one or two nodes.
- **How stakes are counted decides it.** Where an island's stakes on a node
  count together, 14 of 18 worlds were taken. Where each stake counts
  alone, 2 of 18.
- **The fear came true in three ways.** Some worlds stopped: nobody was
  born any more. Some became one island with one brain that never changed
  again. And three became one island and then died in a single iteration.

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
48 of them, each for 1,000 iterations. They are chosen so that the choice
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

## What happened

A world is taken if its largest island holds more than half of all nodes,
averaged over its last 200 iterations.

| worlds | taken | the thesis asked for |
|---|---|---|
| the 36 where nodes do not leave their island | 16 | 27 or more |
| the 12 where nodes leave (`mutation` = node) | 0 | 3 or fewer |

**The thesis fails by its own line**, in its first half. Its second half
held.

**Where nodes leave, there are no islands to speak of.** In those 12
worlds the largest island held between 0.4% and 0.9% of the nodes, which
is 8 to 10 nodes. The middle world of the twelve has 1.2 nodes to an
island. The thesis had named this as a way it could be wrong: "a world
where nodes leave may be no world of islands at all, only single nodes."
So the one rule that stopped a large island did it by ending islands.

### Stakes decide it

Among the 36 worlds where nodes do not leave:

| `stakes` | taken | largest island, on average | islands, on average |
|---|---|---|---|
| summed: an island's stakes on a node count together | 14 of 18 | 73% of nodes | 56 |
| alone: each stake counts for itself | 2 of 18 | 16% of nodes | 716 |

Taken worlds for every pair of `stakes` and `mutation`, all 48 worlds:

| `stakes` | `mutation` = island | births | split | node |
|---|---|---|---|---|
| summed | 5 of 5 | 3 of 6 | 6 of 7 | 0 of 6 |
| alone | 0 of 7 | 0 of 5 | 2 of 6 | 0 of 6 |

- **Summed stakes: taken, or stopped.** The four worlds with summed stakes
  that were not taken are all worlds that stopped (see below). Their
  largest islands held 14% to 29% of the nodes.
- **Stakes alone: small islands.** Fourteen of those 18 worlds lived and
  were not taken. In none of them did the largest island hold more than
  5.9% of the nodes. The two that were taken both change brains only at
  splits. The other two died out.

The other switches made much less difference among the 36 worlds:

| switch | taken, value by value |
|---|---|
| `births` | joined 6 of 11, mutant 6 of 13, always 4 of 12 |
| `tokens` | node 8 of 18, island 8 of 18 |
| `keeps` | nodes 7 of 18, tokens 9 of 18 |
| `split` | changed 6 of 18, chance 10 of 18 |
| `mutation` | island 5 of 12, births 3 of 11, split 8 of 13 |

An island that stakes all its tokens as one pile (`tokens` = island) was
taken no more often. But such worlds hold more agents: 2,660 on average
against 1,350.

### When

In 12 of the 16 taken worlds the largest island first held half the nodes
within the first 41 iterations. In the other four it was at iterations
106, 210, 316 and 850. So a world that is not taken after 1,000 iterations
may still be taken later.

### Three ways in which nothing happens any more

The author's fear was that nothing can happen once one island holds the
world. Three things were seen. They are not the same thing.

**1. The world stops.** Of the 44 worlds that lived, 10 had fewer than one
birth an iteration over their last 200 iterations, and 4 of them had none
at all. Five of the ten are taken.
The other five are not: their largest islands hold 6% to 29% of the nodes.
So a world can stop without one island taking it. All ten change brains
only at births or only at splits (`mutation` = births or split). No world
whose brains change after a game stopped. Why they stop is not read here.

**2. One island, one brain, for good.** Three worlds were one island with
one brain at every one of their last 200 iterations (seeds 8002, 8008 and
8027). Their largest island first held half the nodes at iterations 21, 8
and 7. All three change brains only at splits, and an island that holds
everything has nobody to split it. These worlds do not stand still: they
have 1,600 to 2,200 births an iteration. But there is one brain, and the
rules give it no way to change.

**3. The world ends at once.** Under `mutation` = island, an island's brain
changes for all its nodes at once. Three such worlds became one island
with one brain and then died in a single iteration:

| seed | agents before | agents one iteration later |
|---|---|---|
| 8013 | 7,633 | 2 |
| 8017 | 4,465 | 24 |
| 8030 | 6,545 | 1 |

What the brain did in that iteration is not read here. That one change of
one brain can end a world of one island follows from the rule; that it was
such a change is my reading, not a measurement. A fourth world died too
(seed 8045), but it never began: it had 25 agents after its first
iteration and 17 after its second.

> [!note] A note on the line, 4 December 2026
> The world of seed 8017 was one island when it died, but it is not counted
> as taken. It lived 32 iterations, and over those its largest island held
> 46% of the nodes on average. The line was fixed before the runs, so the
> count stays at 16. With that world it would be 17, and the thesis would
> fail all the same.

### Beside worlds without islands

The middle world of each kind ([medians](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") over the last 200 iterations):

| kind of world | worlds | agents | links to an agent | richest agent's share of tokens | nodes to an island |
|---|---|---|---|---|---|
| taken | 16 | 2,283 | 3.0 | 0.8% | 176 |
| not taken, nodes do not leave | 20 | 1,161 | 2.8 | 4.5% | 1.6 |
| nodes leave | 12 | 1,175 | 3.4 | 5.9% | 1.2 |
| no islands (two worlds) | 2 | 925 and 1,220 | 2.5 and 3.2 | 6.1% and 9.6% | |

A world that is not taken looks like a world without islands: about as
many agents, about as many links, and islands of one or two nodes. The
middle taken world holds about twice as many agents, and its richest agent
holds a much smaller share. That is the middle world only: in one taken
world the richest agent holds 20% of all tokens.

### What this does not show

- **One world for each combination.** No two worlds differ in one switch
  alone, and every world has its own seed. The difference between summed
  stakes and stakes alone (14 against 2) is large. The differences of the
  other switches are a few worlds, and this experiment cannot tell them
  from chance.
- **Only 1,000 iterations.** One world was taken as late as iteration 850.
- **Why worlds stop**, and what the one brain did when a world of one
  island died.
- **Whether any of these worlds evolves.** Nothing here measures whether
  brains get better.
- **A world of several large islands that lasts.** No combination gave
  one for certain. The nearest is the world of seed 8014 (a changed child
  is an island, everything else as it comes): its largest island holds 61%
  of the nodes, it has 163 islands, and it still has 297 births an
  iteration.

### What could be asked next

These are proposals, not plans.

- **Nodes that leave more rarely.** Nodes that leave are the one rule that
  takes from an island in proportion to its size, and at [B1](b1-and-b2.md "The first baseline: the algorithm exactly as a new run is offered it.")'s chance of
  [mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.") it leaves no islands at all. The chance of mutation is one of
  the few numbers a world may set. A smaller chance may give islands that
  are neither single nodes nor the whole world.
- **Stakes alone, played longer.** Two of 18 such worlds were taken, both
  where brains change only at splits. Whether the others are taken later
  is not known.
- **Look at the world of seed 8014** in the Viewer, to see whether its 163
  islands are rivals or leftovers.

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

## How it was read

- **Taken or not.** For every world: the share of all nodes in its largest
  island, averaged over its last 200 iterations (the last 200 before it
  died out, if it did). Above one half, the world is taken. The thesis is
  judged by counting taken worlds.
- **Each switch.** For every value of every switch: how many of its worlds
  are taken, how large the largest island is and how many islands there
  are. No line was drawn for these.
- **When.** The iteration at which the largest island first held half the
  nodes.
- **Whether it is still a world.** How many worlds died out, how many
  births a world still has and how many different brains, and each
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
script's too. The result is read by `python3 research/islands/e80.py`,
which reads the runs' statistics and writes `e80.json` beside it. Every
number of the result is in that file.

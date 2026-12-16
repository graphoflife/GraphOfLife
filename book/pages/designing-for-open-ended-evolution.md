# Designing for open-ended evolution

> [!question] Questions of this page
> - What do others say a world needs for [open-ended evolution](measuring-evolution.md#what-would-count-as-open-ended-evolution "Evolution that keeps producing new things without end, not only up to a plateau."), and which of it does this [engine](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") lack?
> - Which new rules could supply what is missing, and in what order should they be tried?

## In short

On 11 December 2026 the author set the notebook a new goal: design
mechanisms until a world evolves open-endedly. Until then the notebook mostly
asked whether the existing rules could do it
([Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md)).
This page sets the notebook's findings beside the conditions that others have
proposed, finds the conditions this engine misses, and ranks mechanisms that
could supply them. The first, [locks and keys](locks-and-keys.md), is built
and played as Experiment 87.

## What others say a world needs

Four lists are used most. Each was read in its source; the links go there.

- **Soros and Stanley (2014)**, from the world Chromaria
  ([a restatement](https://www.diva-portal.org/smash/get/diva2:1557913/FULLTEXT01.pdf)):
  1. an individual must meet a minimal criterion before it may reproduce,
     and the criterion must not be trivial;
  2. new individuals must create new ways of meeting it;
  3. individuals decide how and where they interact;
  4. what an individual can be has no bound in principle.
- **Taylor (2015)** ([paper](https://arxiv.org/abs/1507.07403)): robust
  reproduction; a medium that allows practically unlimited kinds of
  individuals and interactions; offspring that can be more complex than their
  parents; mutational paths from one viable individual to another; and a drive
  to go on evolving, a selection that keeps changing, most often because
  individuals interact.
- **Packard and others (2019)** ([overview](https://arxiv.org/abs/1909.04430)):
  open-ended evolution is the ongoing making of new kinds of entities and
  interactions, of evolvability, of major transitions, and of meaning.
- **MODES (Dolson and others, 2019)** ([paper](https://par.nsf.gov/servlets/purl/10104628))
  measures, among the [lineages](measuring-evolution.md#families "A line of descent: the agents whose genotypes go back to one ancestor.") that last: *change* (kinds not there before),
  *novelty* (kinds never seen before), *complexity* and *ecology* (how many
  kinds live side by side).

## Which of it this engine lacks

| condition | what the notebook found | met? |
|---|---|---|
| a selection that tells [brains](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") apart (Soros 1, Taylor's drive) | Under the lottery every stake is a fair bet, so no way of staking gains on average ([the proof](can-open-ended-evolution-happen-here.md)). Under the largest stake the richest takes whatever it stakes on. A line's success is mostly its place ([Where the search stands](where-the-search-stands.md)). But a rule that wins clearly is held: the raider, planted as a brain that mutates, kept about two thirds of what [mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.") alone would have changed over 1,000 [iterations](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") ([Experiment 89](can-evolution-keep-a-good-rule.md#what-experiment-89-found)). | weakly for ordinary brains; strongly for a rule that wins clearly |
| new individuals open new ways to win (Soros 2, Taylor 5) | Rules written by hand converge on one way of playing: one rule takes most worlds (Experiments 84, 85). Brains stop improving early in most worlds, slowly in [B2](b1-and-b2.md "The second baseline: B1 with the rules that keep its network from breaking and its agents from staking or breeding themselves to death.")'s ([Experiment 83](do-brains-gain-early-everywhere.md)). | no |
| individuals decide where they interact (Soros 3) | [Agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") choose their stakes, links and children. | yes |
| no bound on what an individual can be (Soros 4, Taylor 2–3) | A brain has a fixed size, and the decisions it can make are fixed. | no |
| mutational paths between viable individuals (Taylor 4) | One mutation changes a third to two thirds of what a brain decides; very small mutations gave a still order ([A world of equals](a-world-of-equals.md)). | partly |
| kinds that live side by side (MODES ecology) | Worlds go to one rule or one family, or churn with no kind lasting. | no |

The [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") itself is the main gap. Two literatures name it:

- **Host and parasite models.** Agrawal and Lively (2002)
  ([paper](https://lively.lab.indiana.edu/research/reprints/agrawal_2002_evol-ecol-res.pdf))
  compare two ways an attacker can succeed. In *gene-for-gene* models one
  attacker can beat every defender, and it takes over unless something costs
  it. In *matching-allele* models no attacker beats everyone, and diversity
  is kept by negative frequency-dependent selection: whatever is common is
  the easiest target. The engine's largest stake is the first kind with no
  cost, which is why the rich take the world.
- **Neutral theory.** A contest drawn in proportion to stakes is the
  ecologists' zero-sum lottery, in which kinds drift and are lost by chance
  ([Hubbell's neutral theory](https://research.wur.nl/en/publications/the-zero-sum-assumption-in-neutral-biodiversity-theory/)).
  That is what the notebook found under the lottery: the lines that last
  change at about the rate of chance.

Worlds that did show long arms races had a contest decided by *matching*:
Tierra, where code finds code by complementary templates and parasites,
immune hosts and hyper-parasites followed one another
([Ray 1991](https://tomray.me/pubs/alife2/Ray1991AnApproachToTheSynthesisOfLife.pdf)),
and Echo, where an attack succeeds by how well an offence tag matches a
defence tag ([Hraber, Jones and Forrest 1997](https://www.cs.unm.edu/~forrest/publications/echo-97.pdf)).

## Mechanisms, in the order they are tried

Each is a [setting](settings.md "One number or switch of a run's rules, fixed before it starts."), off by default, with no tuned number.

1. **Locks and keys** (built 12 December 2026). Every [genotype](measuring-evolution.md#genotypes-families-and-the-common-ancestor "The identity of a brain: a number that a copy keeps and a change replaces, and that remembers the genotype it came from.") carries a lock
   and a key, points on a circle, and a stake counts on another's node only
   where the key opens the lock; every key opens half of all locks. It is the
   matching-allele rule, so the common lock becomes a target. *For:* a
   selection that keeps changing, kinds side by side. Played as
   [Experiment 87](locks-and-keys.md): refuted the same day, the lasting
   lines changed less than chance with locks (0.918 to 0.945), as much as
   without them, and locks lowered the number of genotypes. The keys caught
   up with the locks (about a fifth of a turn ahead) and the locks did not
   run away: a lock only shelters, a key takes, so the chase ran one way.
2. **Places that differ.** Several kinds of [token](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") or of node, each rewarding
   another way of staking, so that one world holds several niches (Avida's
   limited resources, [Lenski and others 2003](https://www.nature.com/articles/nature01568)).
   *For:* kinds side by side. The single source of
   [Experiment 82](a-source-and-a-sink.md) broke worlds into dust without the
   cull; a version with the cull comes first.
3. **A criterion others set.** A child is placed only if it passes a test its
   [neighbours](the-world.md#the-network "An agent joined to another by a connection.") set, as in minimal-criterion coevolution and POET
   ([Wang and others 2019](https://arxiv.org/abs/1901.01753)); neither too
   strict nor too loose ([Soros, Cheney and Stanley 2016](https://www.uvm.edu/neurobotics/pubs/pdf/2016_SorosCheneyStanley_HowTheStrictnessOfTheMinimalCriterionImpactsOpenEndedEvolution_ALIFE.pdf)).
   *For:* new individuals opening new ways to win.
4. **Births that replace a neighbour.** On graphs, whether selection or drift
   wins depends on the update rule
   ([Lieberman, Hauert and Nowak 2005](https://pubmed.ncbi.nlm.nih.gov/15662424/)).
   A child placed onto a neighbour's node, instead of a new node, may let
   brains count for more than places. *For:* a selection that tells brains apart.
5. **Brains that can grow.** Units added and removed by mutation, as in the
   [pilot](runs-and-records.md#pilot-worlds "A world made by hand to see whether an idea is worth an experiment, without a thesis or many seeds.") code's `grow`; together with locks, a key could become something a
   brain computes. *For:* no bound on what an individual can be.

## How a mechanism is judged

The same readings for every mechanism, read the same way in worlds with it
and in the same worlds and [seeds](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") without it:

- **change:** whether the lines that last change faster than chance gives
  them (`gol_settle.py`, [What the recorded worlds show](what-the-recorded-worlds-show.md));
  above 1 means changed genotypes win;
- **ecology:** how many kinds live side by side, and the largest one's share;
- **gain:** later brains against earlier ones, where the mechanism lets
  brains be played in another [era](measuring-evolution.md#eras-contests-and-invasions-does-a-world-keep-getting-better "Brains of a world at two moments, its eras, played against each other: do the later ones win?")'s world.

A mechanism that moves none of them is set aside; one that moves them goes
into the next random round, drawn like every other setting.

## Where to go next

- [Locks and keys](locks-and-keys.md): the first mechanism and its experiment.
- [Where the search stands](where-the-search-stands.md): everything tried before.

## How our view changed

- **12 December 2026.** Written, with the literature read for it, after the
  author's goal of 11 December. Locks and keys built.

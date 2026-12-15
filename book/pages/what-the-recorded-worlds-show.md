# What the recorded worlds show

> [!question] Questions of this page
> - Read the same way, with no thesis, what do all the worlds the [lab](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") ever
>   recorded have in common?
> - How long does what a world's [brains](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") are like last?
> - Do the lines of descent that last change more or less often than chance?
> - Which worlds sit at the ends of each reading, and are any of them worth a
>   second look?

## In short

On 10 December 2026 the author asked for more observations of the worlds
already played, not only tests of one thesis at a time. So every run the lab
ever recorded is read here the same way: 790 runs from Experiment 1 on, 689
with statistics worth reading, 453 with three kept worlds or more, and
404 that kept every [frame](runs-and-records.md#what-a-run-records "A whole world as a run records it after one phase: every agent, its tokens and connections.") as well. Nothing is played; the readings are
continuous, and no world passes or fails.

Three things hold almost everywhere. **What a world's brains are like
does not last**: the average brain is half replaced within 500 to 1,000
[iterations](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") in the [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") run of every group of experiments but one. The
exception is the worlds of equals of Experiments 49 to 78, where a change
alters only a few numbers of a brain. **Old bodies keep their brains
longer**: the older a world's [agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions."), the more of its average brain lasts.
And **the lines of descent that last change at about the rate of chance,
or a little less**: 0.96 of it in the median run, with 320 of 404 runs
within a tenth of 1 and only two above 1.1, the highest at 1.14. No world
favours changed brains.

Six of the evolution tests, run on every world they apply to, agree:
**selection is there, but it holds still**. Changes that alter behaviour
are kept slightly less often than chance makes them; the room for a better
reply does not shrink; brains end up making
more of [messages](rules-in-detail.md#messages "Numbers an agent writes to itself and to each neighbour every phase, which their brains read.") than of noise and help their kin a little, but neither
grows over a run; and [hubs](measuring-networks.md#stars-and-hubs "An agent joined to far more agents than most; a star is a world held together by a single hub.") carry the same brains as leaves.

## How the worlds were read

Each run gets up to three cards, joined into one table
(`research/atlas/outliers.py`):

- **The statistics** (`research/atlas/scorecard.py`), from the line the run
  wrote after every phase: how many agents, links, kinds of brain, births and
  culls, how unevenly [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") are held, the network's [dimension](measuring-space.md#three-ways-to-measure-a-networks-dimension "How fast the number of agents within a distance grows with the distance: as its square in a plane, its cube in space."), and how each
  of these moved in the second half of the run.
- **The kept worlds** (`research/atlas/keptcard.py`), the whole worlds a run
  kept every so many iterations: how alike the average brain stays from one
  to the next, how alike two agents of one world are, and how old the agents
  are.
- **The lines of descent** (`research/atlas/linecard.py`), one pass over
  every frame: how often each living agent's line was copied and changed
  between two kept worlds, against chance.

The experiments fall into five groups by what they played: the first
experiments (1 to 39), round 3's random worlds (40 to 42), the long runs (43
to 48), the worlds of equals and head counts (49 to 78), and those since (79
on).

## The mean brain does not last

Average the brains of every agent alive in a kept world, weight by weight,
and compare the average of the first kept world with that of the last.

<!-- figure recorded/held -->
![How much of the mean brain lasts](../figures/recorded/held.svg)

**How much of the mean brain lasts.** Each dot is a run with three kept worlds or more after the first, in the group of experiments it was played in; the bar is the group's median. Up is how alike the average brain of the run's last kept world is to that of its first: 1, the same weights; 0, nothing in common. The runs are of different lengths, so the next figure reads the same thing in a way that does not depend on that.

> [!example]- How to make this figure
> **Runs.** every run of the lab that played past iteration 100 (the statistics), that kept three worlds or more after the first (the kept worlds), or that kept every frame as well (the lines); for the evolution tests, every run with a kept world after the first, or with every frame
>
> **Data.** From `research/atlas/outliers.json`, which joins three cards a run: `scorecard.json` (`research/atlas/scorecard.py`, each run's `stats.jsonl`), `keptcard.json` (`keptcard.py`, the run's kept worlds in `archive/`) and `linecard.json` (`linecard.py`, every frame), and the cards of the evolution tests, `expressed.json`, `messages.json`, `kinds.json`, `roles.json` and `kin.json` (each by the script of its name).
>
> 1. Average the brains of every agent alive in each kept world, weight by weight.
> 2. The cosine between the average of the first kept world after iteration 0 and that of the last.
>
> **To make it again:** `python3 book_figures.py recorded`.
<!-- /figure -->

In the median run of the first experiments, 0.20 of the average brain
lasts from the first kept world to the last; in round 3, 0.03; in the long
runs, 0.01; and in the runs since Experiment 79, 0.04. The worlds of equals
are the exception, at 0.97. Their changes alter a set number of a brain's
numbers (`mutation_numbers`), so a change is small.

The runs are of different lengths, so the next figure reads how soon the
average brain is half replaced.

<!-- figure recorded/halflife -->
![How soon the mean brain is half replaced](../figures/recorded/halflife.svg)

**How soon the mean brain is half replaced.** Each dot is a run whose average brain, between two of its kept worlds, fell below one half alike (cosine) at some lag; up is the shortest such lag, in iterations. Runs whose mean brain never fell below half are left out; the page counts them.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *How much of the mean brain lasts* above.
>
> 1. For every pair of kept worlds, the cosine between their average brains.
> 2. Averaged over the pairs of each lag; the half-life is the first lag whose average is below 0.5.
>
> **To make it again:** `python3 book_figures.py recorded`.
<!-- /figure -->

The median half-life is 800 iterations in the first experiments, 500 in
round 3, 875 in the long runs, and 1,000 in the worlds of equals and since.
In 47 of the 55 worlds of equals the average brain never fell below half
alike; in the other groups that is rare (39 of 268, 10 of 87, 4 of 26, and
none of 17).

## Two agents of one world

<!-- figure recorded/alike -->
![How alike two agents of one world are](../figures/recorded/alike.svg)

**How alike two agents of one world are.** Each dot is a run: the mean likeness (cosine) of two agents' brains within one kept world, the median over the run's kept worlds.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *How much of the mean brain lasts* above.
>
> 1. In each kept world, the cosine between the brains of pairs of living agents, averaged.
> 2. The median over the run's kept worlds.
>
> **To make it again:** `python3 book_figures.py recorded`.
<!-- /figure -->

How alike two living agents' brains are, within one kept world: 0.30 in the
median run of the first experiments, 0.66 in round 3, 0.79 in the long runs,
0.99 in the worlds of equals, 0.58 since. A world of equals is nearly one
brain, which drifts slowly; the other worlds hold several, which are replaced
quickly.

## Old bodies, young brains

An agent's age is its node's. A node taken in the [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") keeps its id and its
age but gets the winner's brain, so a world can have old bodies and young
brains.

<!-- figure recorded/bodies -->
![Old bodies, young brains](../figures/recorded/bodies.svg)

**Old bodies, young brains.** Each dot is a run with three kept worlds or more. Across, the median age of the agents alive in its kept worlds (the median over the kept worlds). An agent's age is its node's: a node taken in a game keeps its id and its age but gets the winner's brain, so a world can have old bodies and young brains. Up, as in the first figure, how much of the average brain lasts from the first kept world to the last.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *How much of the mean brain lasts* above.
>
> 1. Read each run's median age and likeness from `keptcard.json`.
>
> **To make it again:** `python3 book_figures.py recorded`.
<!-- /figure -->

Over the 453 runs with kept worlds, the older a world's agents, the more of
its average brain lasts ([rank correlation](statistics.md#rank-correlation "How alike two orders are: the correlation of the ranks, 1 when the orders agree and 0 when one says nothing of the other.") 0.54). The worlds whose agents live
longest, the head-count worlds of Experiments 67 to 73 with median ages of
6,000 to 14,000 iterations, are also among those whose brains last.

## The lines that last change at about the rate of chance

Between two kept worlds, every living agent's line of descent was copied so
many times (births and nodes won) and changed so many times. Chance is what
those copies would bring if no change were kept or lost for what it does:
the line's births times the share of all the world's births that were
changed in the same stretch, plus its nodes won times the same share of all
nodes won. A ratio near 1 says a line's brain does not matter for
whether it lasts; below 1, changes cost; above 1, changed brains are
favoured ([Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md#a-line-its-brain-does-not-help-changes-at-the-rate-of-mutation)).

<!-- figure recorded/lines -->
![Are the lines that last changed more or less than chance?](../figures/recorded/lines.svg)

**Are the lines that last changed more or less than chance?** Each dot is a run that kept every frame and three worlds or more. Between two kept worlds, every living agent's line of descent went through so many copies (births and nodes won) and so many changes of brain. Chance is what those copies would bring if no change were kept or lost for what it does: the line's births times the share of all births in the world that were changed in the same stretch, plus its nodes won times the same share of all nodes won. Up is the line's changes over chance, averaged over the stretches after the first: below 1, the lines that last were changed less often than chance gives, so changes cost; near 1, changes neither help nor cost; above 1, changed brains were favoured.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *How much of the mean brain lasts* above.
>
> 1. One pass over the frames: every agent carries its line's copies and changes, and its ancestor's counts at the last kept world.
> 2. At each kept world, the difference averaged over the living, and the whole world's share of changed births and of changed nodes won in the same stretch.
> 3. The line's changes over its births and nodes won times those shares, averaged over the stretches.
>
> **To make it again:** `python3 book_figures.py recorded`.
<!-- /figure -->

- The median ratio is 0.96, and half the runs lie between 0.92 and 0.98.
  320 of the 404 are within a tenth of 1; 82 are below 0.9, where changes
  cost.
- Only two runs are above 1.1, one that mixes brains at birth (1.14, in
  round 3) and one that copies them (1.10). Where brains mix the median is
  0.96, where they are copied also 0.96.
- **Corrected on 11 December 2026.** The first reading of this page gave
  chance one rate for every copy. Where brains mix at birth, a birth is
  changed far more often than a node won, so a line that bred more than it
  conquered looked favoured: 24 runs above 1.1, 23 of them mixing, up to 2.1
  in Experiments 31 and 32. With births and nodes won each at their own rate
  (the engine counts them apart since then), that lead is gone.

## The evolution tests, read in every world

[Did evolution happen?](did-evolution-happen.md) lists fourteen tests for
evolution. Until 11 December 2026 five of them, which need no new world,
had been run on no world at all. Each now has a reader that reads every run
it applies to (`research/atlas/expressed.py`, `messages.py`, `kin.py`,
`kinds.py`, `roles.py`). Like the rest of this page, they are read without a
thesis.

### Are changes that alter behaviour kept or lost? (test 5)

<!-- figure recorded/test_expressed -->
![Do changes that spread alter behaviour as chance does? (test 5)](../figures/recorded/test_expressed.svg)

**Do changes that spread alter behaviour as chance does? (test 5).** Each dot is a run with kept worlds that does not mix at birth. In each kept world, a genotype alive beside the genotype it changed from, and carried by two agents or more, is a change that was copied and lasted. Up is how often it makes its brain decide differently from its parent's, over how often fresh changes of the same parent by the world's own mutation do: below 1, behaviour is held in place; near 1, it drifts; above 1, new behaviour is favoured.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *How much of the mean brain lasts* above.
>
> 1. In up to five kept worlds, up to 60 pairs of parent and child genotypes alive together.
> 2. Both shown 40 situations of that world; the share in which they decide differently (child's share, first stake).
> 3. The same for four fresh changes of each parent; the ratio over the pairs whose child is carried by two agents or more (`research/atlas/expressed.py`).
>
> **To make it again:** `python3 book_figures.py recorded`.
<!-- /figure -->

- Changes that were copied to two agents or more alter what their brain
  decides 0.96 times as often as fresh changes of the same parent do, in
  the median of 448 runs; 143 runs are below 0.9 and 51 above 1.1.
- Changes carried by one agent, most of them a game or two old and hardly
  seen by selection yet, read 0.99. So what selection does, it does
  weakly, and it holds behaviour in place rather than pushing it on. The
  long runs hold it most (0.86).
- A first reading put the worlds of equals at up to 24. It was wrong: those
  worlds began from another run's world, whose changes that run's larger
  [mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.") had made. Only a run's own changes are read now.

### Is there less room for a better reply as a run goes on? (test 7)

<!-- figure recorded/test_room -->
![Is there less room for a better reply as a run goes on? (test 7)](../figures/recorded/test_room.svg)

**Is there less room for a better reply as a run goes on? (test 7).** Each dot is one run of each condition whose game the check knows (all stakes at once, the largest stake wins, no pools, islands or guards). An agent's best reply to the others' stakes, from a handful tried, gains it so many nodes in one game; averaged over 60 agents and 4 draws of the others' random inputs, that is the era's exploitability. Up is the last kept world's over the first's: below 1, the population climbs towards a top; near 1, the room stays.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *How much of the mean brain lasts* above.
>
> 1. Three kept worlds a run: the first after the founders, the middle one, the last.
> 2. Each played on one iteration in memory; replies scored by the engine's own rule (`research/atlas/room.py`, `research/oee/checks/exploitability.py`).
>
> **To make it again:** `python3 book_figures.py recorded`.
<!-- /figure -->

- If evolution climbed towards a strategy nothing beats, a lone agent's best
  reply to the others would gain less and less. It does not: in the median
  run it gains 0.73 of a node a game at the first kept world and 0.76 at
  the last, and the last over the first is 1.02 in the median of 130 runs
  (46 below 0.9, 52 above 1.1).
- The room left stays as it was, as the notebook found in its two longest
  worlds, where a best reply gained about one node a game at every era
  ([Every era against three](every-era-against-three.md)). The worlds of
  equals even end with more room than they began with (1.26).
- The check knows only the plain game (all stakes at once, the largest
  stake wins), and it reads one run of each condition, 136 in all; the best
  reply is searched among a handful, so the room is at least this.

### Do the messages mean something? (test 8)

<!-- figure recorded/test_messages -->
![Do brains make more of messages than of noise? (test 8)](../figures/recorded/test_messages.svg)

**Do brains make more of messages than of noise? (test 8).** Each dot is a run with messages and noise inputs and a kept world at iteration 0. Up is, at the last kept world, how often a brain decides differently when what it hears is drawn afresh, over how often it does when its noise inputs are: 1, it treats messages as noise; above 1, it listens to messages and has learned to ignore the noise. The founders' random brains are near 1.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *How much of the mean brain lasts* above.
>
> 1. 30 brains and 30 situations of the kept world.
> 2. Every heard bit, then every noise bit, drawn with chance one half; the share of situations in which the decision changes (`research/atlas/messages.py`).
>
> **To make it again:** `python3 book_figures.py recorded`.
<!-- /figure -->

- At a run's last kept world the median brain changes its decision 1.12
  times as often when what it hears is redrawn as when its noise inputs
  are; for the [founders](rules-in-detail.md#the-starting-ring "One of the agents a world starts with, each holding the same tokens, on a ring with a few shortcuts.")' random brains the same ratio is 0.72. 227 of 431
  runs are above 1.1.
- But the brains do not listen more: they listen less, 0.81 of the
  founders, and ignore the noise even more. And over the eras of one run the
  listening rises in only half of the steps (0.50), so nothing grows.
- What a brain writes depends more on its situation than the founders'
  messages did: 1.8 times as many message bits differ between two
  situations.
- So the messages carry more than at the start, and brains ignore them less
  than they ignore noise, but no run shows a code that grows.

### Do agents help their kin? (test 9)

<!-- figure recorded/test_kin -->
![Do agents give to kin more than their place gives them? (test 9)](../figures/recorded/test_kin.svg)

**Do agents give to kin more than their place gives them? (test 9).** Each dot is a run that kept every frame. A stake on a neighbour's node that took nothing went to its holder: a gift. Up is the share of such tokens that went to an agent of the giver's own genotype, in the run's last 200 iterations, over the share its kin make up among its neighbours: above 1, kin are helped.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *How much of the mean brain lasts* above.
>
> 1. Every game of the last 200 iterations: each staker's stakes on neighbours, the winners, the genotypes before the game (`research/atlas/kin.py`).
>
> **To make it again:** `python3 book_figures.py recorded`.
<!-- /figure -->

- In the median run, kin get 1.14 times as much of the stakes that won
  nothing as their place among the [neighbours](the-world.md#the-network "An agent joined to another by a connection.") gives them; 319 of 594 runs
  are above 1.1. The stakes themselves go to kin at about their place (1.02).
- Kin are not spared: of the nodes taken, the median run takes 1.28 times
  as many from kin as their place gives.
- Late in a run kin are helped no more than early in it (0.99). Kin go
  together, but helping them does not grow.

### Does a world keep making new kinds of behaviour? (test 10)

<!-- figure recorded/test_kinds -->
![Does a world keep making new kinds of behaviour? (test 10)](../figures/recorded/test_kinds.svg)

**Does a world keep making new kinds of behaviour? (test 10).** Each dot is a run with two kept worlds or more after the founders. Every brain is shown one set of situations from all the kept worlds read; an era's novelty is how far its brains are from the nearest brain of any earlier era, over how far from the nearest other of their own. Up is the novelty of the second half of the eras. A world where nothing is selected is above 1 too, since contemporaries share recent ancestors: read it across worlds, not against 1.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *How much of the mean brain lasts* above.
>
> 1. 30 brains of distinct genotypes from up to eight kept worlds; eight situations from each.
> 2. Distances: the share of situations in which two brains decide differently (`research/atlas/kinds.py`).
>
> **To make it again:** `python3 book_figures.py recorded`.
<!-- /figure -->

- In the second half of the median run, an era's brains are 1.07 times as
  far from everything played before as from each other. A world where
  nothing is selected reads above 1 too, since brains of one era share
  recent ancestors, so this reading compares worlds; it says nothing
  against 1.
- The worlds of equals read highest (median 2.6), because their brains of
  one era hardly differ, which makes the distance to their own era small.
- Two brains of one era decide differently in 0.72 of the situations, and
  the last era's brains differ from the founders' in 0.87.

### Do hubs and leaves carry different brains? (test 11)

<!-- figure recorded/test_roles -->
![Do hubs and leaves carry different brains? (test 11)](../figures/recorded/test_roles.svg)

**Do hubs and leaves carry different brains? (test 11).** Each dot is a run with kept worlds. In each, 20 brains of the agents with the most links (the top quarter) and 20 of those with the fewest are shown the same situations; up is how far a hub's brain is from a leaf's, over how far two of one group are, divided by the same with the places shuffled. Above 1: roles.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *How much of the mean brain lasts* above.
>
> 1. Up to five kept worlds; 30 situations each; 200 shuffles (`research/atlas/roles.py`).
>
> **To make it again:** `python3 book_figures.py recorded`.
<!-- /figure -->

- No: in the median run a hub's brain is as far from a leaf's as two
  brains of one group are, 1.01 times what shuffling the places gives. 18
  of 536 runs reach 1.1, and the two highest, 1.35 and 1.32, are worlds of
  agent islands ([Experiment 80](agent-islands.md)).
- Where a brain sits in the network has nothing to do with what kind of
  brain it is. No roles have formed.

### Do lines outlast luck, and does that keep going? (tests 3 and 6)

Test 3 was first run on round 3 alone, against one shadow. Since 15
December 2026 `research/atlas/bedau.py` reads every world whose frames were
all kept from its first: 728 worlds. Each is set against two shadows, 100
of each:

- **luck:** the same copies at the same moments, every copy's parent drawn
  evenly among the living;
- **shuffled:** each phase's parents keep how many copies they made, but
  who made them is drawn anew in every phase. A world can beat this shadow
  only where success runs in lines. Where some agents breed far more than
  others at one moment but nothing of it is passed on, the luck shadow is
  fooled and this one is not (tested on made-up worlds in
  `tests/test_judge.py`).

The reading is Bedau's: the share of all activity (a line's agents summed
over the iterations) held by lines more active than 99 in 100 of the
shadow's, in the real world less in the shadow, averaged over the
[eras](measuring-evolution.md#eras-contests-and-invasions-does-a-world-keep-getting-better).
Late is the same over the second half of the eras.

| worlds | number | against luck | against shuffled | late, against shuffled |
|---|---|---|---|---|
| [B1](b1-and-b2.md "The first baseline: the algorithm exactly as a new run is offered it."), largest stake | 396 | 0.33 | 0.25 | 0.19 |
| [B2](b1-and-b2.md "The second baseline: B1 with the rules that keep its network from breaking and its agents from staking or breeding themselves to death."), largest stake | 225 | 0.27 | 0.28 | 0.26 |
| B1, lottery | 83 | 0.13 | 0.11 | 0.06 |
| B1, no game (Experiment 81) | 24 | 0.55 | 0.61 | 0.38 |

- **Lines outlast both shadows in nearly every world**: in 350 of 396,
  215 of 225, 77 of 83 and 24 of 24 against the shuffled shadow. The luck
  shadow that round 3 was read against was fooled only a little, in B1
  under the largest stake.
- **A few lines take the world.** The living meet their one ancestor sooner
  than in the shuffled shadow: in the median world after 1,476 iterations
  against 4,426 in B2, 263 against 837 under the lottery, and 453 against
  612 in B1 under the largest stake. Fewer lines last an era than in the
  shadow (MODES's count of lasting lines, median z of −8.9, −5.0 and −2.3).
  MODES's change, novelty and ecology say the same, since a genotype seldom
  lasts an era: they add nothing here.
- **It does not keep going.** In worlds with three eras or more, how much
  the lines outlast the shadow falls over the run. Its rank [correlation](statistics.md#two-numbers-together-correlation-a-fitted-line-and-logarithmic-axes "Whether two quantities go up and down together, from −1 to 1.")
  with time is 0.5 or more in 1 of 115 B1 worlds under the largest stake,
  18 of 215 B2 worlds and 1 of 74 lottery worlds; eras in random order would
  give 12.7, 12.3 and 4.6. In Bedau's classes these worlds are class 2,
  activity that is bounded; none is class 3 beyond chance. (B2's 18 is a
  little above chance, 6.5% to get as many, and 4 of the 18 are from the 10
  worlds of Experiment 19: worth a look, not a finding.)
- **The game is not needed for it.** The worlds with no game read highest
  of all. Without the game no line can gain a token
  ([the first rung](can-open-ended-evolution-happen-here.md)). But
  activity counts agents, not tokens. A brain that breeds more splits its
  line's tokens into more agents, and since the brain is copied, that runs
  in the line. So what this test sees is that breeding runs in lines, not
  that the game rewards a way of playing.
- **It does not go with the other readings of evolution.** Across worlds,
  how far lines outlast the shadow has nothing to do with how fast the
  lasting lines change against chance (rank correlations of −0.13, 0.12 and
  −0.27 over 115, 215 and 74 worlds). In B2 it goes against later brains
  beating earlier ones (−0.55 over 19 worlds).

So test 3 holds almost everywhere, but it reads something the game does not
make. To speak of what the [proof rungs](can-open-ended-evolution-happen-here.md)
speak of, the activity would have to count a line's tokens, not its agents;
that reader is not built yet.

## The ends of each reading

The three worlds at each end of every reading, for a second look.

<!-- table recorded/ends -->
| reading | end | world | value |
|---|---|---|---|
| kinds of brain an agent | highest | [E40: world 77](run:B1-30000-d6eabf-s3077) | 0.9914036492199132 |
| kinds of brain an agent | highest | [E40: world 44](run:B1-30000-63827e-s3044) | 0.9849747887765565 |
| kinds of brain an agent | highest | [E40: world 18](run:B1-30000-af1e28-s3018) | 0.9829635939175974 |
| kinds of brain an agent | lowest | [E80: islands: one pile, the richest part keeps the brain, a part changes by chance, brains change at splits only](run:B1-10000-ca4231-s8002) | 0.00013663068980297103 |
| kinds of brain an agent | lowest | [E80: islands: one pile, the richest part keeps the brain, a part changes by chance](run:B1-10000-255276-s8013) | 0.00039070144303849253 |
| kinds of brain an agent | lowest | [E80: islands: a changed child is an island, stakes alone, the richest part keeps the brain, a part changes by chance, brains change at splits only](run:B1-10000-9803ab-s8008) | 0.00041823534072886297 |
| births an agent | highest | [E07: brains never change](run:B1-10000-a8525d-s012) | 0.9998930122520254 |
| births an agent | highest | [E07: brains never change](run:B1-10000-a8525d-s027) | 0.9955840643992009 |
| births an agent | highest | [E40: world 76](run:B1-30000-66c764-s3076) | 0.9914970271489362 |
| births an agent | lowest | [E80: islands: brains change at splits only](run:B1-10000-4abb64-s8009) | 0.0 |
| births an agent | lowest | [E07: brains never change](run:B1-10000-a8525d-s002) | 0.0 |
| births an agent | lowest | [E07: brains never change](run:B1-10000-a8525d-s004) | 0.0 |
| agents culled an iteration | highest | [E07: brains never change](run:B1-10000-a8525d-s012) | 0.5000115330142824 |
| agents culled an iteration | highest | [E07: brains never change](run:B1-10000-a8525d-s025) | 0.4714723383741823 |
| agents culled an iteration | highest | [E07: brains never change](run:B1-10000-a8525d-s029) | 0.45560081252143114 |
| agents culled an iteration | lowest | [E80: islands: brains change at splits only](run:B1-10000-4abb64-s8009) | 0.0 |
| agents culled an iteration | lowest | [E07: brains never change](run:B1-10000-a8525d-s002) | 0.0 |
| agents culled an iteration | lowest | [E07: brains never change](run:B1-10000-a8525d-s004) | 0.0 |
| half-life of the mean brain | highest | [E19: mixed at birth, parents as mates](run:B2-10000-bcc1bc-s002) | 16500.0 |
| half-life of the mean brain | highest | [E19: mixed at birth, parents as mates](run:B2-10000-bcc1bc-s010) | 15500.0 |
| half-life of the mean brain | highest | [E19: mixed at birth, parents as mates](run:B2-10000-bcc1bc-s003) | 15000.0 |
| half-life of the mean brain | lowest | [E40: world 61](run:B1-30000-00e3c8-s3061) | 250.0 |
| half-life of the mean brain | lowest | [E41: world 4](run:B1-30000-17ac6e-s4004) | 250.0 |
| half-life of the mean brain | lowest | [E42: world 2](run:B1-30000-192733-s4002) | 250.0 |
| mean brain held, first to last | highest | [E38: world 3](run:B1-20000-63be3b-s1003) | 0.9998853206634521 |
| mean brain held, first to last | highest | [E61: 30 numbers, from the run of seed 6001](run:B1-40000-8020c3-s6101-on697699) | 0.9989117383956909 |
| mean brain held, first to last | highest | [E69: 30 numbers, by heads](run:B1-40000-142067-s6301-on210139) | 0.9953650832176208 |
| mean brain held, first to last | lowest | [E41: world 7](run:B1-30000-04d3eb-s4007) | -0.02608485519886017 |
| mean brain held, first to last | lowest | [E40: world 98](run:B1-30000-794ae8-s3098) | -0.01823425106704235 |
| mean brain held, first to last | lowest | [E48: s4003 strongest first](run:B1-10000-085a32-s4801) | -0.01554904505610466 |
| two agents alike | highest | [E56: 10 numbers at 10,000 tokens](run:B1-10000-01519c-s5603) | 0.99946129322052 |
| two agents alike | highest | [E50: 10 numbers](run:B1-40000-b7eb00-s5001-on45a3d3) | 0.9993463158607483 |
| two agents alike | highest | [E57: s4603, then 10 numbers](run:B1-10000-01519c-s5701-on6669d4) | 0.9990732669830322 |
| two agents alike | lowest | [E40: world 77](run:B1-30000-d6eabf-s3077) | 0.0004532883467618376 |
| two agents alike | lowest | [E38: world 22](run:B1-20000-c049bc-s1022) | 0.010784160811454058 |
| two agents alike | lowest | [E38: world 3](run:B1-20000-63be3b-s1003) | 0.014878875575959682 |
| median age | highest | [E73: 50 numbers, the world of seed 6303, played on](run:B1-40000-eee3e3-s7301-on1e1856) | 13633.0 |
| median age | highest | [E67: 30 numbers, again](run:B1-40000-8020c3-s6302-on0a0a78) | 8285.0 |
| median age | highest | [E71: 50 numbers, the world of seed 6303, by heads](run:B1-40000-eee3e3-s7101-on192fc3) | 6132.0 |
| median age | lowest | [E40: world 94](run:B1-30000-4ac946-s3094) | 1.0 |
| median age | lowest | [E40: world 67](run:B1-30000-4bee8e-s3067) | 1.0 |
| median age | lowest | [E40: world 7](run:B1-30000-8119cd-s3007) | 1.0 |
| line changes over chance | highest | [E40: world 1](run:B1-30000-68cda7-s3001) | 1.135523126363209 |
| line changes over chance | highest | [E14: no mending](run:B2-5000-d6b607-s006) | 1.10054339536466 |
| line changes over chance | highest | [E14: no mending](run:B2-5000-d6b607-s009) | 1.0909183609975834 |
| line changes over chance | lowest | [E42: world 5](run:B1-30000-6f6c09-s4005) | 0.11127218508931201 |
| line changes over chance | lowest | [E40: world 20](run:B1-30000-511930-s3020) | 0.11609779514334118 |
| line changes over chance | lowest | [E79: B1's brain, the highest bidder](run:B1-10000-7bfc52-s7903) | 0.13357507581235323 |
| agents, second half over first | highest | [E38: world 23](run:B1-20000-fae518-s1023) | 48.26039387308534 |
| agents, second half over first | highest | [E50: 100 numbers](run:B1-40000-766af3-s5002-on45a3d3) | 2.687206572769953 |
| agents, second half over first | highest | [E46: 4 times the tokens](run:B1-40000-bbbccd-s4602) | 2.0402558314522197 |
| agents, second half over first | lowest | [E07: brains never change](run:B1-10000-a8525d-s020) | -0.9709595959595959 |
| agents, second half over first | lowest | [E13: one hidden layer, change only when copied](run:B1-5000-4802b8-s010) | -0.9038179148311307 |
| agents, second half over first | lowest | [E70: 20 numbers, by heads](run:B1-40000-c0734c-s6301-on210139) | -0.8742104313300848 |
| kinds of brain, second half over first | highest | [E50: as it is](run:B1-40000-bbbccd-s5001-on45a3d3) | 0.7839853152047755 |
| kinds of brain, second half over first | highest | [E80: islands: a changed child is an island, stakes alone, the richest part keeps the brain, a part changes by chance, brains change at births only](run:B1-10000-270a0e-s8016) | 0.7434884962535793 |
| kinds of brain, second half over first | highest | [E80: islands: a changed child is an island](run:B1-10000-6ac6d6-s8014) | 0.515431431056067 |
| kinds of brain, second half over first | lowest | [E80: islands: a changed child is an island, one pile, the richest part keeps the brain, a part changes by chance, brains change at births only](run:B1-10000-70a61f-s8046) | -0.991501636045586 |
| kinds of brain, second half over first | lowest | [E53: the engine's mutation](run:B1-40000-bbbccd-s5301-one41f90) | -0.5699935236410449 |
| kinds of brain, second half over first | lowest | [E80: islands: a changed child is an island, one pile](run:B1-10000-942b65-s8023) | -0.5384395667861495 |
| spread changes over chance | highest | [E80: islands: a part changes by chance, brains change at splits only](run:B1-10000-4edeed-s8041) | 2.3007518796992485 |
| spread changes over chance | highest | [E69: 30 numbers, by heads](run:B1-40000-142067-s6301-on210139) | 1.5690598290598292 |
| spread changes over chance | highest | [E13: one hidden layer](run:B1-5000-f7c30b-s010) | 1.5602755999049656 |
| spread changes over chance | lowest | [E40: world 20](run:B1-30000-511930-s3020) | 0.21048676573267394 |
| spread changes over chance | lowest | [E81: no game: unused links die, no gifts, both ends cut, the dead leave to anyone](run:B1-10000-1677ef-s8117) | 0.41243321973971686 |
| spread changes over chance | lowest | [E81: no game: unused links die, no gifts, either end cuts, the dead leave to anyone](run:B1-10000-69b7f4-s8115) | 0.42445608123670164 |
| messages heeded over noise | highest | [E40: world 99](run:B1-30000-1ab8a0-s3099) | 5.051282051282051 |
| messages heeded over noise | highest | [E13: one hidden layer, change only when copied](run:B1-5000-4802b8-s005) | 4.44 |
| messages heeded over noise | highest | [E17: mixed at birth](run:B2-10000-4af4a3-s003) | 3.438461538461539 |
| messages heeded over noise | lowest | [E14: any unused link lapses](run:B2-5000-71fc89-s007) | 0.23101265822784817 |
| messages heeded over noise | lowest | [E14: any unused link lapses](run:B2-5000-71fc89-s003) | 0.37447405329593275 |
| messages heeded over noise | lowest | [E40: world 69](run:B1-30000-033fbf-s3069) | 0.40257648953301123 |
| late novelty | highest | [E63: 20 numbers](run:B1-40000-c8c9f2-s6301-on210139) | 12.310185185185183 |
| late novelty | highest | [E50: 10 numbers](run:B1-40000-b7eb00-s5002-on45a3d3) | 9.000000000000004 |
| late novelty | highest | [E63: 30 numbers](run:B1-40000-8020c3-s6302-on210139) | 7.902286902286901 |
| late novelty | lowest | [E80: islands: every child is an island, a part changes by chance, brains change at births only](run:B1-10000-41301c-s8003) | 0.0 |
| late novelty | lowest | [E80: islands: brains change at splits only](run:B1-10000-4abb64-s8009) | 0.0 |
| late novelty | lowest | [E80: islands: a part changes by chance, brains change at splits only](run:B1-10000-4edeed-s8041) | 0.0 |
| roles over chance | highest | [E80: islands: brains change at splits only](run:B1-10000-4abb64-s8009) | 1.3470001745118787 |
| roles over chance | highest | [E80: islands: every child is an island, brains change at splits only](run:B1-10000-763ef9-s8032) | 1.3199095329936936 |
| roles over chance | highest | [E70: 20 numbers, by heads](run:B1-40000-c0734c-s6303-on210139) | 1.3179648282591443 |
| roles over chance | lowest | [E60: 300 numbers](run:B1-40000-0c07af-s6001-on45a3d3) | 0.9800550013322955 |
| roles over chance | lowest | [E80: islands: every child is an island, stakes alone, one pile, brains change at splits only](run:B1-10000-b45164-s8015) | 0.983667246851901 |
| roles over chance | lowest | [E56: 10 numbers at 10,000 tokens](run:B1-10000-01519c-s5603) | 0.9838197457138197 |
| gifts to kin over chance | highest | [E38: world 35](run:B1-20000-63a28e-s1035) | 8.933923570219866 |
| gifts to kin over chance | highest | [E38: world 29](run:B1-20000-a6f392-s1029) | 5.3395120050326215 |
| gifts to kin over chance | highest | [E38: world 40](run:B1-20000-1e8af7-s1040) | 3.626231026036524 |
| gifts to kin over chance | lowest | [E40: world 20](run:B1-30000-511930-s3020) | 0.24010584469227594 |
| gifts to kin over chance | lowest | [E07: brains never change](run:B1-10000-a8525d-s007) | 0.27393139240730074 |
| gifts to kin over chance | lowest | [E38: world 43](run:B1-20000-a9101a-s1043) | 0.3094219554903708 |
| room for a better reply, last over first | highest | [E60: 30 numbers](run:B1-40000-8020c3-s6001-on45a3d3) | 12.333333333333334 |
| room for a better reply, last over first | highest | [E38: world 43](run:B1-20000-a9101a-s1043) | 11.397849462365592 |
| room for a better reply, last over first | highest | [E60: 300 numbers](run:B1-40000-0c07af-s6001-on45a3d3) | 9.8 |
| room for a better reply, last over first | lowest | [E50: 100 numbers](run:B1-40000-766af3-s5001-on45a3d3) | 0.0 |
| room for a better reply, last over first | lowest | [E61: 30 numbers, from the run of seed 6001](run:B1-40000-8020c3-s6101-on697699) | 0.0 |
| room for a better reply, last over first | lowest | [E61: 30 numbers, from the run of seed 6002](run:B1-40000-8020c3-s6101-onb1e06c) | 0.017543859649122806 |
<!-- /table -->

Some ends are what their rules make them. The worlds whose brains never
change (Experiment 7) and the islands of Experiment 80 sit at the ends of
births, culls and kinds of brain. The worlds of equals are the most alike.
Round 3 has both the youngest agents (a median age of 1 iteration in three
worlds) and the shortest half-lives.

## Where to go next

- [Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md):
  the ladder of statements the lines reading is one rung of.
- [Did evolution happen?](did-evolution-happen.md): the evolution tests,
  whose readings for every world are added here as they are run.
- [Where the search stands](where-the-search-stands.md): what the notebook
  has found so far, in one place.

## How this was made

Run `python3 research/atlas/scorecard.py`, `research/atlas/keptcard.py`,
`research/atlas/linecard.py` and the evolution tests' readers
`expressed.py`, `room.py --per-condition`, `messages.py`, `kin.py`, `kinds.py`,
`roles.py` and `bedau.py` (which also writes `research/atlas/bedau_reading.json`)
in the same folder (each caches one file a run in
`GraphOfLifeRuns/.pilots/atlas/`), then `research/atlas/outliers.py` to join
them into `research/atlas/outliers.json`, and `python3 book_figures.py
recorded` for the figures and numbers (`book_chapters/recorded.py`). Nothing
is played. Many runs live on the external drive and are read through their
links. One run (`B1-10000-4819e3-s4602`) has a truncated frame and has no
line card.

## How our view changed

- **15 December 2026.** Tests 3 and 6 added: Bedau's activity against two
  shadows and MODES, read in 728 worlds (`research/atlas/bedau.py`). The 63
  worlds that began from another run's world (Experiment 67's sequels) have
  no roots and are left out.
- **11 December 2026, later still.** The lines reading corrected: chance
  now counts births and nodes won each at their own rate. The 24 runs that
  seemed to favour changed brains, 23 of them mixing brains at birth, were
  that error; two runs remain above 1.1, none above 1.14.
- **11 December 2026, later.** The evolution tests 5, 7, 8, 9, 10 and 11 added
  (Track A 5), each read in every run it applies to.
- **11 December 2026.** Written (step 2 of the plan of 10 December, Track A
  1 to 3). Before, the lines reading stood on Experiment 48's three worlds.

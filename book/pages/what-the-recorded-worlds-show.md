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
403 that kept every [frame](runs-and-records.md#what-a-run-records "A whole world as a run records it after one phase: every agent, its tokens and connections.") as well. Nothing is played; the readings are
continuous, and no world passes or fails.

Three things hold almost everywhere. **What a world's brains are like
does not last**: the average brain is half replaced within 500 to 1,000
[iterations](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") in the [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") run of every group of experiments but one. The
exception is the worlds of equals of Experiments 49 to 78, where a change
alters only a few numbers of a brain. **Old bodies keep their brains
longer**: the older a world's [agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions."), the more of its average brain lasts.
And **the lines of descent that last change at about the rate of chance**:
0.97 of it in the median run, with 289 of 403 runs within a tenth of 1.
Changed brains are favoured, above 1.1, in 24 runs, and all but one of them
mix brains at birth, where a mix with a stranger counts as a change.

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
the copies times the share of all the world's copies that were changed in
the same stretch. A ratio near 1 says a line's brain does not matter for
whether it lasts; below 1, changes cost; above 1, changed brains are
favoured ([Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md#a-line-its-brain-does-not-help-changes-at-the-rate-of-mutation)).

<!-- figure recorded/lines -->
![Are the lines that last changed more or less than chance?](../figures/recorded/lines.svg)

**Are the lines that last changed more or less than chance?** Each dot is a run that kept every frame and three worlds or more. Between two kept worlds, every living agent's line of descent went through so many copies (births and nodes won) and so many changes of brain. Chance is what those copies would bring if no change were kept or lost for what it does: the copies times the share of all copies in the world that were changed in the same stretch. Up is the line's changes over chance, averaged over the stretches after the first: below 1, the lines that last were changed less often than chance gives, so changes cost; near 1, changes neither help nor cost; above 1, changed brains were favoured.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *How much of the mean brain lasts* above.
>
> 1. One pass over the frames: every agent carries its line's copies and changes, and its ancestor's counts at the last kept world.
> 2. At each kept world, the difference averaged over the living, and the whole world's share of changed copies in the same stretch.
> 3. The line's changes over its copies times that share, averaged over the stretches.
>
> **To make it again:** `python3 book_figures.py recorded`.
<!-- /figure -->

- The median ratio is 0.97, and half the runs lie between 0.92 and 0.99.
  289 of the 403 are within a tenth of 1; 90 are below 0.9.
- By group, the median is 0.97 in the first experiments, 0.88 in round 3,
  0.78 in the long runs and 0.95 since Experiment 79 (only four worlds of
  equals kept every frame).
- **24 runs are above 1.1, and 23 of them mix brains at birth.** Of the 308
  runs that only copy brains, one reaches 1.1, and their median is 0.96.
  Where brains mix, a birth whose mate is of another [genotype](measuring-evolution.md#genotypes-families-and-the-common-ancestor "The identity of a brain: a number that a copy keeps and a change replaces, and that remembers the genotype it came from.") counts as a
  change, so a line that lasts because it mixes with strangers looks like one
  that lasts because its changes help.
- The highest ratios, 1.4 to 2.1, are all in Experiments 31 and 32, whose
  dead agents' tokens go to the parents or the newborns. They are worth a
  second look; nothing here says yet why.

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
| line changes over chance | highest | [E32: estate to the parents, a child as rich as its neighbours](run:B2-10000-86df9e-s001) | 2.0700972742496693 |
| line changes over chance | highest | [E31: estate to the parents](run:B2-10000-b8e9fc-s001) | 1.9404434930598282 |
| line changes over chance | highest | [E31: estate to the parents](run:B2-10000-b8e9fc-s002) | 1.9113325361086664 |
| line changes over chance | lowest | [E42: world 5](run:B1-30000-6f6c09-s4005) | 0.1112640483748905 |
| line changes over chance | lowest | [E40: world 20](run:B1-30000-511930-s3020) | 0.11609784078786668 |
| line changes over chance | lowest | [E79: B1's brain, the highest bidder](run:B1-10000-7bfc52-s7903) | 0.13348001784456945 |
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

Run `python3 research/atlas/scorecard.py`, `research/atlas/keptcard.py` and
`research/atlas/linecard.py` (each caches one file a run in
`GraphOfLifeRuns/.pilots/atlas/`), then `research/atlas/outliers.py` to join
them into `research/atlas/outliers.json`, and `python3 book_figures.py
recorded` for the figures and numbers (`book_chapters/recorded.py`). Nothing
is played. Many runs live on the external drive and are read through their
links. One run (`B1-10000-4819e3-s4602`) has a truncated frame and has no
line card.

## How our view changed

- **11 December 2026.** Written (step 2 of the plan of 10 December, Track A
  1 to 3). Before, the lines reading stood on Experiment 48's three worlds.

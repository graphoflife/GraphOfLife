# Does mutation hold the residents back?

> [!question] Questions of this page
> - With no [brain](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") mutating, the residents of Experiment 90 pushed a frozen raider back, and their world grew larger than it had been. Does a world grow when its brains stop mutating, with no raider in it?
> - Does the frozen raider do better the more often the residents' brains mutate?
> - Is [mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.") here a load: a steady supply of worse players that selection has to keep removing?

## In short

In Experiment 90 ([Why does a frozen rule lose ground?](why-does-a-frozen-rule-lose-ground.md))
the raider, a rule written by hand and planted frozen in a twentieth of a [B2](b1-and-b2.md "The second baseline: B1 with the rules that keep its network from breaking and its agents from staking or breeding themselves to death.")
world, was pushed back to almost nothing once no brain mutated: a [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.")
0.003 of the world's [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") at [iteration](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") 1,000, where with B2's mutation
(Experiment 89) it still held 0.32. The residents did it with the brains they
had. In world 2 the world around the raider also grew larger and more even
than it had been in the 1,000 iterations before, while its brains mutated.

One explanation fits both: mutation is a load. In B2 a brain is copied at
every birth and onto every [node](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") an agent takes, and each copy mutates with a
chance of 0.2. If most mutations make a brain play worse, every generation
carries some worse players, and the best brains keep being diluted by their
own worse copies. The raider's copies never mutate, so it carries no load.
Two experiments test this:

- **Experiment 91** plays worlds 2 and 3 on from iteration 2,000 with no
  raider, with and without mutation, ten [seeds](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") each. If mutation is a load on
  the world, the world grows when it stops.
- **Experiment 92** plants the frozen raider in the same 20 places again,
  where the residents' brains mutate half as often as in B2 (a chance of 0.1)
  and twice as often (0.4). If the load is what helps the raider, it does
  better step by step with the chance.

Each was planned, with its thesis and design card, before any of its trials
was played.

## Why ask

The map ([What open-ended evolution needs here](what-open-ended-evolution-needs-here.md))
lists "selection sees differences" among the conditions: what a brain does
must change how its line fares. A load works against this. If most mutations
are harmful, much of what selection does is remove them again, and a brain
that does well is soon diluted by its own worse copies. Experiment 89 asked
how well a line keeps a good rule it was given (its line still decided as
planted in 0.77 of situations after about 72 changes). The load asks the
other side: what the stream of changes costs the residents as a whole.

It bears on "something left to gain" too. The frozen raider looked like a
rule that a changing world catches up with. Experiment 90 showed that the
residents caught it best when they did not change at all. If mutation is a
load, a rule that does not mutate has an edge simply because it does not
mutate, and part of the frozen raider's ground in Experiment 89 was the
residents' load rather than the rule's strength.

## What could make it so

Three things could explain why mutation helped the frozen raider in
Experiments 89 and 90, and they predict different things:

- **A load on every brain.** Most mutations make a brain play worse. In [B1](b1-and-b2.md "The first baseline: the algorithm exactly as a new run is offered it."),
  one mutation by the [engine](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") changes what a brain decides in a third to two
  thirds of real situations, and in one world a line whose brain had mutated
  had 0.41 to 0.69 times the copies of an unchanged line after three to six
  iterations; in another world no mutation cost anything that could be
  measured ([Are mutants as fit as their parents?](are-mutants-as-fit-as-their-parents.md)).
  If every mutation made a brain worse, the residents would be worth, once
  mutation and selection balance, about 1 − p of what they would be worth
  without mutation, where p is the chance that a copy mutates, whatever each
  mutation costs (Haldane 1937): 0.9 at a chance of 0.1, 0.8 at 0.2, 0.6 at
  0.4. This predicts that a world grows when mutation stops, raider or not
  (Experiment 91), and that the raider gains step by step with the chance
  (Experiment 92).
- **Something any mutation breaks.** [Neighbours](the-world.md#the-network "An agent joined to another by a connection.") with the same brain send
  each other the same [messages](rules-in-detail.md#messages "Numbers an agent writes to itself and to each neighbour every phase, which their brains read.") and answer them the same way, and a mutant
  child is a stranger among them. If groups of one brain are what holds the
  residents together against a raider, a little mutation may break them as
  well as much mutation does. This predicts that the raider gains as much at
  0.1 as at 0.2 (Experiment 92).
- **The fight with the raider.** The residents that pushed the raider back
  in Experiment 90 may be a kind that makes a larger world, raised by the
  fight rather than freed from a load. This predicts that a world with no
  raider does not grow when mutation stops (Experiment 91).

Neither experiment alone tells these apart; together they go some way. If
both theses hold, the load fits and the other two do not. If Experiment 91
fails, the growth needed the raider. If Experiment 92 fails because the
raider does as well at 0.1 as at 0.2, something any mutation breaks fits
better than a load.

## Experiment 91: how it is played

<!-- experiment E91 -->

Worlds 2 and 3 of [Experiment 16](strategies-written-by-hand.md) as each
kept itself at iteration 2,000, the worlds the raider was planted in. Each is
played on for 1,000 iterations with nothing planted, two ways: no brain
mutates (a chance of 0), and brains mutate as in B2 (0.2), each way with ten
seeds. The same world with the same seed played both ways makes a pair: 20
pairs. A world's size is its number of agents averaged over its last 500
iterations, which evens out how a world's size wanders from one iteration to
the next. The 40 trials take about eight to ten hours on one worker, beside
round 4.

The runs these worlds come from stopped at iteration 2,000, so there is no
record of how they went on with their brains mutating. The 20 trials with
B2's chance are that record, and each pair's other half.

<!-- thesis E91 -->
> [!quote] The thesis of Experiment 91, written down before any of its runs existed
> **The claim.** Mutation holds the world back. Played on from iteration 2,000 with no raider in it, worlds 2 and 3 of Experiment 16 grow larger where no brain mutates than where their brains mutate as in B2.
>
> **Why it would be so.** In Experiment 90, where no brain mutated, the residents grew back around the frozen raider, and the world ended larger and more even than in the 1,000 iterations before the planting, when its brains mutated: in world 2 the five places played to the end held 3,874 to 4,405 agents, against 3,000 to 3,751 before. That was read after the trials were seen, against the world at another time, and with a raider in it. In B2 a brain is copied at every birth and onto every node an agent takes, and each copy mutates with a chance of 0.2. If most mutations make a brain play worse, every generation carries some worse players, and the brains that selection raises keep being diluted: a mutation load (Haldane 1937; Muller 1950). With mutation off, selection works undiluted, the brains that leave the most copies take over, and the world should hold more agents, raider or not. Against this: the growth may need the raider. The residents that pushed it back may be a kind that makes a larger world, raised by the fight with the raider rather than freed from a load; with no raider, selection may raise other kinds, and the world stay as it was.
>
> **It holds if:** Worlds 2 and 3 of Experiment 16 (B2-10000-s002 and -s003) as their archives keep them at iteration 2,000, each played on for 1,000 iterations with nothing planted, two ways: no brain mutates (mutation_probability 0), and brains mutate as in B2 (its own chance, 0.2); ten seeds each (1 to 10). A world's size is its number of agents averaged over iterations 501 to 1,000 of the trial (a world that dies counts as none from then on). A pair is the same world with the same seed, played both ways: twenty pairs. The thesis holds if the world where no brain mutates is the larger in at least three quarters of the pairs (15 of the 20).
>
> **It fails if:** It fails if the world where no brain mutates is the larger in half of the pairs or fewer (10 of the 20): then stopping mutation does not by itself make the world larger, and the growth in Experiment 90 needed the raider. Anything between is not shown. Reported beside it, with no line drawn: each world's pairs on their own; each way's agents, links and richest holding every 50 iterations; the sizes at iteration 1,000; and the two worlds over the 1,000 iterations their runs played before iteration 2,000.
>
> **The condition it decides:** Selection sees differences: if most mutations make a brain worse, mutation dilutes what selection raises. Does it here, so much that a world held back by its own mutations grows when they stop? (What open-ended evolution needs here, question 10.)
>
> **The size expected:** If the growth around the raider was the load lifted, each world should grow as it did there: world 2 to near 4,000 agents by iteration 1,000, where with its brains mutating it held 3,000 to 3,751 in the 1,000 iterations before. I expect world 2 to be the larger without mutation in every pair, and world 3 in most, since in Experiment 90 only one of its four places played to the end grew past what it had held before (3,990, against at most 3,603).
>
> **Worlds needed:** Twenty pairs, ten seeds in each world. Over the 1,000 iterations before iteration 2,000, with brains mutating, a world's agents averaged over 250 iterations moved between 3,081 and 3,558 (world 2) and between 3,364 and 3,504 (world 3), while around the raider in Experiment 90 world 2 ended above 3,850 in every place played to the end (research/strategies/e91.py, from the runs' own records). If the load lifted is what grew it, the effect stands well clear of the world's own wandering. A fair coin gives 15 or more of 20 about twice in a hundred tries (research/method/stats.py).
>
> **Controls:** Positive: the same measure on Experiments 90 and 89, the frozen raider with no brain mutating and with B2's chance, where the world with no brain mutating grew around the raider. This experiment's reader (research/strategies/e91.py) was run on them first: in the places played to iteration 1,000 in both, it must find Experiment 90's world the larger in at least three quarters. Null: if mutation does not change the world's size, each pair goes either way with even chances (the sign test). The switch: a sequel with mutation off makes no new genotype, where the same sequel under the world's own chance makes some (tests/test_lab.py).
>
> **Standing claims it also reads:** The map's question 10: does mutation hold the residents back?; The map's condition 'selection sees differences': does mutation dilute what selection raises?.
>
> **What follows:** *Holds:* Mutation holds the world back: stopped, the world grows, with no raider needed. What a world becomes here is set partly by its own mutations, which make worse players that selection keeps removing. Read with Experiment 92: if the raider also gains with the residents' chance, the load explains both. Next: is the load in the brains (most mutations make worse players: count a mutant's copies beside its parent's in B2, as Experiment 49 did in B1) or in what a mutation breaks between neighbours? *Fails:* Stopping mutation does not by itself make the world larger: the growth in Experiment 90 came with pushing the raider back. Whatever mutation does for the raider (Experiment 92), it is not a load on the world as a whole. *Not shown:* Ten more seeds in each world (11 to 20), or the worlds read over a longer play.
<!-- /thesis -->

<!-- runs E91 -->
> [!info]- The trials behind this page
> **40 trials**, sequels: the world of one era played on with its own mutations and a seed of its own, and its agents, and those of one line of brains, counted after every iteration; each plays 1,000 iterations, from a world another run kept in its archive.
>
> - **no raider, no brain mutates** — 20 trials: worlds `B2-10000-s002`, `B2-10000-s003`; at iteration 2,000; with mutation_probability = 0; seeds 1 to 10, every 1.
> - **no raider, brains mutate as in B2** — 20 trials: worlds `B2-10000-s002`, `B2-10000-s003`; at iteration 2,000; seeds 1 to 10, every 1.
>
> To play these trials again: `python3 gol_lab.py run E91`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each writes its settings and engine beside its result, in `GraphOfLifeRuns/<trial>/meta.json` and `result.json`.
<!-- /runs -->

## Experiment 92: how it is played

<!-- experiment E92 -->

The same 20 plantings as the frozen raider of
[Experiment 89](can-evolution-keep-a-good-rule.md#experiment-89-how-it-is-played)
and [Experiment 90](why-does-a-frozen-rule-lose-ground.md#experiment-90-how-it-is-played):
worlds 2 and 3 of Experiment 16 at iteration 2,000, ten places each, a patch
of a twentieth of the world given the raider's weights, frozen. The one
change is the chance that a copied brain mutates: 0.1 in one set and 0.4 in
the other, against 0.2 in Experiment 89 and none in Experiment 90. The
raider's own brains never mutate, so only the residents' chance differs. Each
place starts from the same world, the same patch and the same seed as in the
two experiments before, and plays 1,000 iterations. The 40 trials take at
most about ten hours on one worker, about a quarter of an hour each as in
Experiments 89 and 90, and less where a raider dies out and its trial ends
early. (The lab's first estimate is about twice that, since it has not yet
timed a trial at these chances.)

<!-- thesis E92 -->
> [!quote] The thesis of Experiment 92, written down before any of its runs existed
> **The claim.** The frozen raider gains with the residents' chance of a mutation. Planted in the same 20 places as in Experiments 89 and 90, it ends with more of the world's tokens where the residents' brains mutate twice as often as in B2, and with less where they mutate half as often.
>
> **Why it would be so.** With no brain mutating (Experiment 90), the frozen raider held a median 0.003 of the world's tokens at iteration 1,000 in the places where it lived at iteration 500; with B2's chance of 0.2 (Experiment 89), 0.32. The raider's own brains never change, so only the residents' mutation differed. If most mutations make a brain play worse, the residents carry a load of worse players that the raider, all exact copies, does not: the mutation load (Haldane 1937; Muller 1950). If every mutation made a brain worse, the residents would be worth, once mutation and selection balance, about 1 − p of what they would be worth without mutation, where p is the chance that a copy mutates, whatever each mutation costs (Haldane 1937): 0.9 at 0.1, 0.8 at 0.2, 0.6 at 0.4. So the raider should gain step by step with the chance. Against this: what mutation does for the raider may not grow with the chance. A little mutation may already be enough to keep the residents from settling on the few brains that beat it, so that 0.1 does what 0.2 does; and more mutation also gives selection more to choose from, so that at 0.4 the residents may find answers they do not find at 0.2.
>
> **It holds if:** The raider frozen (raider-weights) planted in a patch of a twentieth of worlds 2 and 3 of Experiment 16 (B2-10000-s002 and -s003) as their archives keep them at iteration 2,000, in the same ten places each as Experiments 89 and 90 (the same world, patch and seed), with one change: a copied brain mutates with a chance of 0.1 (half B2's) in one set and 0.4 (twice B2's) in the other. Each plays 1,000 iterations. A place's share is the raider's share of the world's tokens at iteration 1,000 (a raider gone by then holds none). The thesis holds if the share at 0.4 is above Experiment 89's in the same place in at least three quarters of the places where the two differ, and the share at 0.1 below Experiment 89's in at least three quarters of the places where those two differ.
>
> **It fails if:** It fails if the share at 0.4 is below Experiment 89's in three quarters or more of the places where the two differ, or the share at 0.1 above it in three quarters or more: then the raider does not gain step by step with the residents' chance of a mutation. Anything between is not shown. Reported beside it, with no line drawn: the four chances side by side in each place (none from Experiment 90, 0.1, 0.2 from Experiment 89, 0.4); the shares of the tokens and of the agents every 50 iterations; the fall from iteration 500 to 1,000 at each chance; where and when the raider died out; and the world around it (its agents, the residents', its links and its richest holding).
>
> **The condition it decides:** Something left to gain: is a rule that does not mutate ahead only because the others carry a load of worse mutants, and does its lead grow with their chance of a mutation? (What open-ended evolution needs here, question 10.)
>
> **The size expected:** If the load is what helps the raider, at 0.4 it should end above Experiment 89's share in most places, and at 0.1 between Experiments 90 and 89. By the rough size above, going from 0.2 to 0.4 costs the residents about as much as going from none to 0.2 did (from 0.8 to 0.6, against from 1 to 0.8), and going down to 0.1 half as much, so I expect the gain at 0.4 to be clear, and the loss at 0.1 to be smaller and less sure.
>
> **Worlds needed:** Twenty places at each chance, each paired with the same place of Experiment 89: the same world, the same patch and the same seed. In Experiment 89 the raider was still alive at iteration 1,000 in 18 of the 20 places, so nearly every pair can differ. A fair coin puts three quarters of 20 places one way about twice in a hundred tries (research/method/stats.py), so each line is a sign test at about 2%; both hold together by chance about four times in 10,000.
>
> **Controls:** Positive: Experiments 90 and 89, the same plantings with no brain mutating and with B2's chance, already played. This experiment's reader (research/strategies/e92.py) was run on them first and finds, place by place, the shares at iteration 1,000 that their reader found (research/strategies/e90.json). Null: if the chance does not matter once brains mutate at all, each place ends as likely above Experiment 89's share as below it (the sign test). The switch is Experiment 90's: the chance is a rule of the trial (tests/test_lab.py).
>
> **Standing claims it also reads:** The map's question 10: does mutation hold the residents back?; The map's condition 'something left to gain': is a rule that does not mutate ahead only because the others carry a load?.
>
> **What follows:** *Holds:* Mutation is a load here, and it grows with the chance: the residents' own mutations hold them back, and a rule that does not mutate escapes this. Much of why the frozen raider held ground in Experiment 89 is then the residents' load, not the rule. Read with Experiment 91: if the world also grows with mutation off, the load is on the world as a whole. Next: is the load in the brains (most mutations make worse players: count a mutant's copies beside its parent's in B2, as Experiment 49 did in B1) or in what a mutation breaks between neighbours? *Fails:* The raider does not gain step by step with the residents' chance. If 0.4 helps it less than 0.2, more mutation also gives the residents answers, and some chance between helps it most; if 0.1 helps it as much as 0.2, a little mutation does it all, which points at what any mutation breaks (groups of one brain, or the messages the residents share) rather than at a load. Next: plant the raider among residents that all have one brain, at B2's chance. *Not shown:* Plant in ten more places of each world (places 11 to 20) at the chance whose line is not shown.
<!-- /thesis -->

<!-- runs E92 -->
> [!info]- The trials behind this page
> **40 trials**, invasions: a patch of the world of one era given a strategy written by hand, and its agents counted after every iteration; each plays 1,000 iterations, from a world another run kept in its archive.
>
> - **the raider, frozen, where brains mutate half as often as in B2** — 20 trials: worlds `B2-10000-s002`, `B2-10000-s003`; at iteration 2,000; strategies raider-weights; patches of 5% of the world; places 1 to 10, every 1; with mutation_probability = 0.1.
> - **the raider, frozen, where brains mutate twice as often as in B2** — 20 trials: worlds `B2-10000-s002`, `B2-10000-s003`; at iteration 2,000; strategies raider-weights; patches of 5% of the world; places 1 to 10, every 1; with mutation_probability = 0.4.
>
> To play these trials again: `python3 gol_lab.py run E92`.
<!-- /runs -->

## How it will be read

Both readers were written before any trial was played, and run first on
experiments already played, their positive controls.

`research/strategies/e91.py` reads each world's size, its agents averaged
over iterations 501 to 1,000, and counts the pairs where the world with no
brain mutating is the larger. If mutation does not change the size, each pair
goes either way with even chances (the sign test). Run first on Experiments
90 and 89, the frozen raider with no brain mutating and with B2's chance, it
finds the growth Experiment 90 showed: in the nine places played to iteration
1,000 in both, the world with no brain mutating is the larger in all nine, by
a median 694 agents. A fair coin gives nine of nine about twice in 1,000
tries. Beside the reading, with no line drawn: each world's pairs on their
own; the worlds' agents, links and richest holding every 50 iterations; and
the two worlds over the 1,000 iterations before iteration 2,000, while their
brains mutated, when their agents averaged over 250 iterations ran from 3,081
to 3,558 in world 2 and from 3,364 to 3,504 in world 3.

`research/strategies/e92.py` compares each place's share of the tokens at
iteration 1,000 with Experiment 89's in the same place, at each of the two
chances. If the chance does not matter once brains mutate at all, each place
is as likely to end above Experiment 89 as below it. Run first on
Experiments 89 and 90, it finds, place by place, the shares their reader
found. Beside the reading, with no line drawn: the four chances side by side
in each place, and in how many places the share rises at every step of the
chance; the shares every 50 iterations; the fall after iteration 500 at each
chance; and the world around the raider.

## Where to go next

- [Why does a frozen rule lose ground?](why-does-a-frozen-rule-lose-ground.md):
  Experiment 90, where the residents pushed the frozen raider back with no
  brain mutating.
- [Can evolution keep a good rule?](can-evolution-keep-a-good-rule.md):
  Experiment 89, the frozen raider with B2's chance.
- [Are mutants as fit as their parents?](are-mutants-as-fit-as-their-parents.md):
  Experiment 49, what one mutation does to a brain in B1.
- [What open-ended evolution needs here](what-open-ended-evolution-needs-here.md#what-is-asked-next):
  question 10, which these answer.

## How this was made

Experiment 91's trial is `sequel` in `gol_trial.py`: a kept world played on
with a seed of its own, under the run's rules or with some changed for the
trial (`rules`). Experiment 92's is `invasion`, as in Experiment 90. Both
change how often brains mutate through the trial's rules
(`gol_strategies.TRIAL_PARAMETERS`). Tests check that a small world played
on, or planted, with mutation off makes no new [genotype](measuring-evolution.md#genotypes-families-and-the-common-ancestor "The identity of a brain: a number that a copy keeps and a change replaces, and that remembers the genotype it came from."), where the same world
under its own chance makes some (`tests/test_lab.py`). The plans are
`book/experiments/E91.json` and `book/experiments/E92.json`. The readers are
`python3 research/strategies/e91.py` and `python3
research/strategies/e92.py`, which write `research/strategies/e91.json` and
`research/strategies/e92.json`. Both read the frozen raider's trials with
Experiment 90's reader (`research/strategies/e90.py`).

## How our view changed

- **18 December 2026.** Question 10 of the map planned as two experiments,
  each with its thesis and design card, before any trial was played. Both
  readers were written first and checked on Experiments 89 and 90.

## References

- Haldane, J. B. S. (1937). The effect of variation on fitness. *The
  American Naturalist* 71, 337–349.
- Muller, H. J. (1950). Our load of mutations. *American Journal of Human
  Genetics* 2, 111–176.

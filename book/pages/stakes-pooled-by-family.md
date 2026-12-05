# Stakes pooled by family

> [!question] Questions of this page
> - What are the worlds whose stakes are pooled by family?
> - Why did they live where the same rules without pools died out?
> - Do their [brains](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") get better?

## In short

In Experiment 46 the rules of one world of round 3 were played at 10,000
[tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes."). All three control runs died out. The three runs whose stakes are
pooled by family all lived to [iteration](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") 20,000
([Why does evolution level off?](why-does-evolution-level-off.md)). In the
[game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") as it is, nothing rewards a body of several [agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions."), and pooled stakes
are the one rule under which a team gains. So these three worlds were the
strongest lead the notebook had not followed.

This page reads what those worlds are, from their recorded [frames](runs-and-records.md#what-a-run-records "A whole world as a run records it after one phase: every agent, its tokens and connections."). Within
the first 1,000 iterations one family comes to hold 98 agents in 100 or
more, and it keeps them. A node's own agent keeps it whenever its family's
stakes on it are the largest. With one family they always are. So the game
almost stops moving nodes: under 2.5% of them get another brain in a game
from iteration 2,000 on, where the control runs move 38% to 70%.

The worlds lived because they are at peace, not because bodies of agents
compete in them. Their agents grow old, hundreds to thousands of
iterations, and nearly every child is gone again in the phase it is born
in.

Experiment 78 asked whether the brains of such a world still get better,
and its thesis said they do not. Played on 4 and 5 December 2026, the
thesis holds by its line: over the three worlds the brains of iteration
20,000 end with 0.598 of the agents against those of 10,000, and the band
(0.460 to 0.736) includes a half. But the three worlds do not agree. In
one the later brains won all eight coins, in one the two sides stayed
even, and in one the later brains lost five of eight. So "no better" is
the middle of three different stories, not what happened in each.

## What the worlds with pools are

Read on 3 December 2026 from the frames and kept worlds of Experiment 46;
nothing was played. Each reading is taken over 20 iterations from the
iteration named.

Under `pool` = family every brain carries a family tag. A copy keeps its
tag, and one [mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.") in twenty starts a family of its own. The stakes on
a node count as one offer a family, and the node's own agent keeps it when
its family's offer is the largest.

### One family holds the world

| from iteration | largest family's share of the agents, [seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") 4601 | seed 4602 | seed 4603 | nodes with another brain after the game, seed 4601 | seed 4602 | seed 4603 |
|---|---|---|---|---|---|---|
| 100 | 37.7% | 76.4% | 98.9% | 8.6% | 4.7% | 12.9% |
| 300 | 99.7% | 51.9% | 99.8% | 7.8% | 13.0% | 6.6% |
| 500 | 99.8% | 59.2% | 99.1% | 6.6% | 9.9% | 3.5% |
| 1,000 | 99.7% | 98.3% | 99.7% | 5.5% | 1.0% | 1.1% |
| 2,000 | 99.9% | 100.0% | 100.0% | 2.4% | 0.4% | 0.4% |
| 5,000 | 99.9% | 100.0% | 100.0% | 1.9% | 0.1% | 2.2% |
| 10,000 | 100.0% | 100.0% | 99.9% | 2.2% | 0.2% | 0.2% |
| 13,000 | 100.0% | 100.0% | 100.0% | 0.2% | 0.2% | 0.5% |
| 15,000 | 100.0% | no frames | 100.0% | 0.1% | no frames | 0.3% |
| 19,900 | 100.0% | no frames | 100.0% | 0.1% | no frames | 0.0% |

- **Several families fight for a few hundred iterations, and then one has
  the world.** At iteration 100 the worlds hold about 8 to 17 families. From
  iteration 1,000 on the largest holds 98.3% of the agents or more in every
  reading, and from 2,000 on 99.9% or more.
- **With one family the game moves almost no node.** In the control runs a
  game gives 38% to 70% of the nodes another brain, in every reading. With
  pools it is 3.5% to 13.0% in the first 500 iterations, under 2.5% from
  iteration 2,000 on, and under 0.6% from 13,000 on.
- **New families do not take hold.** One mutation in twenty starts one, and
  a reading still finds a second or a third family in the world now and
  then. None of them had grown large in any reading.

The frames of seed 4602 end at iteration 13,384. The rest were lost when
the run was moved to another drive, as the page of Experiment 46 says. Its
kept worlds and statistics are whole.

### The agents grow old, and nearly every child is gone at once

| from iteration | children still there when their phase ends, seed 4601 | seed 4602 | seed 4603 | [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") age in iterations, seed 4601 | seed 4602 | seed 4603 |
|---|---|---|---|---|---|---|
| 100 | 14.6% | 22.8% | 20.7% | 15 | 24 | 9 |
| 500 | 20.2% | 29.2% | 7.4% | 14 | 20 | 24 |
| 1,000 | 11.3% | 5.6% | 6.7% | 26 | 27 | 32 |
| 2,000 | 7.1% | 0.9% | 5.1% | 91 | 127 | 340 |
| 5,000 | 8.1% | 1.1% | 13.9% | 50 | 140 | 41 |
| 10,000 | 1.3% | 0.2% | 0.6% | 227 | 420 | 276 |
| 13,000 | 1.0% | 0.2% | 12.8% | 194 | 1,550 | 24 |
| 15,000 | 0.8% | no frames | 16.7% | 726 | no frames | 90 |
| 19,900 | 0.9% | no frames | 0.1% | 840 | no frames | 3,839 |

- **Many children are born, and few are there a phase later.** In every
  iteration 0.10 to 0.91 children are born for each agent. From iteration
  2,000 on, 83 in 100 or more of them are gone again when the reproduction
  phase ends, and in the calm stretches 99 in 100. In the control runs 16%
  to 78% of the children are still there.
- **So the agents that stand are old.** In 11 of the 16 readings from
  iteration 2,000 on the median agent is more than 100 iterations old, and
  at the end of the run of seed 4603 it is 3,839. In the control runs the
  median agent is 4 to 38 iterations old.
- **The brains still turn over, slowly.** In the two runs without pools
  that lived long enough, no brain of one kept world is left 5,000
  iterations later. With pools, 43%
  to 61% of the agents of seed 4602 carry a brain that was already in the
  world 5,000 iterations before, and 49% of its agents of iteration 20,000
  one that was there at 10,000. In the other two worlds about half the
  agents of 20,000 carry a brain of 15,000, and none one of 10,000.

**What this shows.** In these three worlds pooling ended the fight. Once
one family holds the world, every node's stakes are that family's and the
owner keeps the node. The page of Experiment 46 suggested that a stake
defends kin; here it is counted. That page also counted that these worlds
cut 0.04 links per agent and game against the control's 0.24, and had
almost no culls. A world at peace fits that, but the step from the one to
the other is not tested. The worlds are not bodies of agents that
compete. They are one body, with nothing to compete against.

**What it corrects.** The page of Experiment 46 called these "worlds of
many poor agents with short lives", from 0.49 deaths per agent and
iteration. Those deaths are nearly all children. At iteration 10,000 of
seed 4602, 0.80 children are born for each agent in an iteration, 0.2% of
them are still there when the phase ends, and 0.80 agents starve for each
agent. The agents that stand live for hundreds of iterations.

**What it does not show.** Why the children are gone so fast is not read.
In the few births looked at, a child was given as many tokens as it made
links, and in these worlds a link costs its maker a token; that was not
counted over the runs. It is also not read what the brains do with their
stakes in a world where a stake on a [neighbour](the-world.md#the-network "An agent joined to another by a connection.")'s node goes to that
neighbour. And three runs of one set of rules are all there is: in the
[pilot](runs-and-records.md#pilot-worlds "A world made by hand to see whether an idea is worth an experiment, without a thesis or many seeds.") worlds of [Another game](another-game.md), built on other rules,
a large family broke up again.

## Do the brains get better?

<!-- experiment E78 -->

If the game moves almost no node, a better brain has little to win by it.
Experiment 78 plays the brains of a later moment of each of the three
worlds against those of an earlier one. In such a contest the two [eras](measuring-evolution.md#eras-contests-and-invasions-does-a-world-keep-getting-better "Brains of a world at two moments, its eras, played against each other: do the later ones win?")
are two families, so it is a fight of a kind these worlds have not had
since their first thousand iterations.

<!-- thesis E78 -->
> [!quote] The thesis of Experiment 78, written down before any of its runs existed
> **The claim.** In the worlds whose stakes are pooled by family the brains do not get better once one family holds the world: the brains of iteration 20,000 do not beat those of iteration 10,000.
>
> **Why it would be so.** Read from the three runs of Experiment 46 before this plan was written: within the first 1,000 iterations one family comes to hold 98 agents in 100 or more. From then on a game moves few nodes to another brain: under 2.5% of the nodes in every window read from iteration 2,000 on and under 0.6% from 13,000 on, where the control runs move 38% to 70% in every game. A node's own agent keeps it whenever its family's stakes on it are the largest, and with one family they always are. So the game, which is where one brain takes the place of another, has almost stopped. What is left is slow. In 11 of the 16 windows from 2,000 on the median agent is more than 100 iterations old, and in one world half the agents of iteration 20,000 still carry a brain that was there at 10,000. A brain can then gain only by its children, and of the children born 83 in 100 or more are gone again when the phase they were born in ends. With so little selection through the game there is nothing that should make the later brains better at it. It may be otherwise. The brains do turn over: in two of the three worlds no brain of 10,000 is left at 20,000, so something replaced them, and it may have been better. And a contest sets the two eras against each other as two families, a war these worlds have not had since their first thousand iterations; brains that lived in peace for 10,000 iterations longer may be worse at it, or better by something else they gained.
>
> **It holds if:** A contest plays 100 iterations in the kept world of one of the two eras, under that run's rules, with the brains of the two eras dealt to its agents by coin, every mutation off; the families of the two eras are kept apart, so that one era never pools its stakes with the other. A coin is two contests with one deal, the two sides in swapped places; a score is the mean of its coins and its band two standard errors either side. In each of the three runs of Experiment 46 with stakes pooled by family (seeds 4601, 4602 and 4603, 10,000 tokens) the brains of 20,000 play those of 10,000 in eight coins, four in each era's world. The thesis holds if the share of the agents of the brains of 20,000, over the 24 coins of the three worlds, has a band that includes 0.5 or lies wholly below it.
>
> **It fails if:** That band lies wholly above 0.5: the brains still got better after one family held the world. Reported beside it, with no line drawn: each world alone; 10,000 against 5,000, 5,000 against 500 and 20,000 against 500, eight coins a world each, played the same way, where iteration 500 is from the time when several families still fought in two of the three worlds; each pair in each of its two worlds; and the share of the tokens. Known before: in the world of seed 4602, 48.8% of the agents of 20,000 carry a brain that was already there at 10,000, so its two sides are in part the same brains; in the other two worlds none do.
<!-- /thesis -->

### What the contests say

The 96 coins were played on 4 and 5 December 2026. A score is the share of
the agents that the later era's brains hold after 100 iterations, averaged
over the coins. A half means that neither side gained.

**The thesis holds by its line.** Over the 24 coins of the three worlds,
the brains of iteration 20,000 score 0.598 against those of 10,000, with a
band of 0.460 to 0.736. The band includes a half, and that is what the
thesis asked for. By the share of the tokens it is the same: 0.613 (0.476
to 0.751).

**But the three worlds do not agree.** The band is wide because the worlds
differ, not because the coins of one world differ:

| world | 20,000 against 10,000 | coins above a half | each coin |
|---|---|---|---|
| seed 4601 | 0.965 (0.926 to 1.005) | 8 of 8 | 0.83 to 1.00 |
| seed 4602 | 0.488 (0.462 to 0.515) | 3 of 8 | 0.43 to 0.55 |
| seed 4603 | 0.341 (0.088 to 0.594) | 3 of 8 | 0.02 to 1.00 |

- In the world of **seed 4601** the later brains took nearly every agent,
  in all eight coins and in both eras' worlds.
- In the world of **seed 4602** nothing was won. It was known before that
  48.8% of its agents of 20,000 carry a brain that was already there at
  10,000, so the two sides are in part the same brains.
- In the world of **seed 4603** the later brains lost all four coins in
  the world of 10,000, where they ended with 2% to 6% of the agents. In
  their own world of 20,000 they held 41%, 55%, 59% and 100%.

### The other pairs: each world has a story of its own

Beside the thesis, with no line drawn, three more pairs of eras were
played the same way. The score is again the later era's.

| pair | all three worlds | seed 4601 | seed 4602 | seed 4603 |
|---|---|---|---|---|
| 5,000 against 500 | 0.668 (0.515 to 0.820) | 0.193 | 0.817 | 0.993 |
| 10,000 against 5,000 | 0.519 (0.396 to 0.642) | 0.859 | 0.437 | 0.260 |
| 20,000 against 10,000 | 0.598 (0.460 to 0.736) | 0.965 | 0.488 | 0.341 |
| 20,000 against 500 | 0.520 (0.389 to 0.652) | 0.782 | 0.624 | 0.154 |

Read along a column, each world tells its own story:

- **Seed 4601: worse first, then better.** The brains of 5,000 lost to
  those of 500 (no coin of eight above a half). After that every later era
  beat the one before it, in all eight coins each time, and the brains of
  20,000 also beat those of 500.
- **Seed 4602: better early, then nearly still.** The brains of 5,000 beat
  those of 500 in seven of eight coins. The brains of 10,000 then did a
  little worse than those of 5,000, in all eight coins (0.437), and those
  of 20,000 are level with those of 10,000.
- **Seed 4603: better early, then worse.** The brains of 5,000 took the
  whole world from those of 500 (0.993). Then each later era lost to the
  one before it, and the brains of 20,000 lost to those of 500: no coin of
  eight above a half, six below and two at exactly a half.

Only the first step, from 500 to 5,000, has a band over all three worlds
that lies above a half. In two of the three worlds, several families were
still fighting at iteration 500.

### What this shows, and what it does not

- **It shows** that once one family holds the world, the brains of these
  worlds do not keep getting better as a rule. Over the three worlds, no
  step after iteration 5,000 has a band that lies above a half.
- **It shows** that they still change, and that the change matters in a
  fight. In two of the three worlds the later brains are clearly better or
  clearly worse than the earlier ones, in nearly every coin. A world at
  peace does not hold its brains still. They went on changing, for the
  better in one world and for the worse in another.
- **It does not show** why. One reading is that with almost no game, a
  brain is no longer tested on fighting, so what it would do in a fight is
  left to chance. That fits the two directions, but it was not tested.
- **It does not show** more than three worlds of one set of rules, and a
  contest is a war between two families, which these worlds no longer
  have. A brain that loses such a war may still be the better one at
  living in peace.

This is where the notebook leaves stakes pooled by family for now. Pooled
stakes let these worlds live, but they did it by ending the game, and
after that the brains do not get better in any way that three worlds can
show.

<!-- runs E78 -->
> [!info]- The trials behind this page
> **192 trials**, contests: the world of one era, its agents given brains drawn by coin from two eras, every mutation off, and the later era's share of the agents counted at the end; each plays 100 iterations, from a world another run kept in its archive.
>
> - **seed 4601: 20,000 against 10,000** — 16 trials: worlds `B1-10000-4819e3-s4601`; eras 10,000, 20,000; coins 7,801 to 7,808, every 1.
> - **seed 4602: 20,000 against 10,000** — 16 trials: worlds `B1-10000-4819e3-s4602`; eras 10,000, 20,000; coins 7,809 to 7,816, every 1.
> - **seed 4603: 20,000 against 10,000** — 16 trials: worlds `B1-10000-4819e3-s4603`; eras 10,000, 20,000; coins 7,817 to 7,824, every 1.
> - **seed 4601: 10,000 against 5,000** — 16 trials: worlds `B1-10000-4819e3-s4601`; eras 5,000, 10,000; coins 7,825 to 7,832, every 1.
> - **seed 4602: 10,000 against 5,000** — 16 trials: worlds `B1-10000-4819e3-s4602`; eras 5,000, 10,000; coins 7,833 to 7,840, every 1.
> - **seed 4603: 10,000 against 5,000** — 16 trials: worlds `B1-10000-4819e3-s4603`; eras 5,000, 10,000; coins 7,841 to 7,848, every 1.
> - **seed 4601: 5,000 against 500** — 16 trials: worlds `B1-10000-4819e3-s4601`; eras 500, 5,000; coins 7,849 to 7,856, every 1.
> - **seed 4602: 5,000 against 500** — 16 trials: worlds `B1-10000-4819e3-s4602`; eras 500, 5,000; coins 7,857 to 7,864, every 1.
> - **seed 4603: 5,000 against 500** — 16 trials: worlds `B1-10000-4819e3-s4603`; eras 500, 5,000; coins 7,865 to 7,872, every 1.
> - **seed 4601: 20,000 against 500** — 16 trials: worlds `B1-10000-4819e3-s4601`; eras 500, 20,000; coins 7,873 to 7,880, every 1.
> - **seed 4602: 20,000 against 500** — 16 trials: worlds `B1-10000-4819e3-s4602`; eras 500, 20,000; coins 7,881 to 7,888, every 1.
> - **seed 4603: 20,000 against 500** — 16 trials: worlds `B1-10000-4819e3-s4603`; eras 500, 20,000; coins 7,889 to 7,896, every 1.
>
> To play these trials again: `python3 gol_lab.py run E78`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each writes its settings and engine beside its result, in `GraphOfLifeRuns/<trial>/meta.json` and `result.json`.
<!-- /runs -->

## Where to go next

- [Why does evolution level off?](why-does-evolution-level-off.md):
  Experiment 46, whose runs these are.
- [A world of equals](a-world-of-equals.md): another order of many agents
  that stands still, reached by small mutations.
- [Another game](another-game.md): the pilot worlds in which stakes were
  first pooled.

## How this was made

The reading of the three worlds is made by
`python3 research/efficient/pools/pools.py`, which reads the frames and
kept worlds of Experiment 46 and writes `pools.json` beside it. The plan
of Experiment 78 is `book/experiments/E78.json`; its contests are read by
`python3 research/efficient/pools/e78.py` (with `tokens` after it for the
share of the tokens).

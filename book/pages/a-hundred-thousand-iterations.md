# A hundred thousand iterations

> [!question] Questions of this page
> - Is time what is missing? What do round 3's best worlds do over a hundred
>   thousand [iterations](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game."), about 33 times as long as round 3 played them?
> - Do their [brains](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") keep getting better, or do they stop long before the
>   end, as round 3's did?
> - Does anything appear late that was not there early?

<!-- experiment E48 -->

## In short

Experiment 48 is played and judged: **its thesis fails.** It played the
rules of the three worlds the evolution rank puts first, s4003 of
Experiment 42 and s4002 and s4008 of Experiment 41, in fresh worlds of
10,000 [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") for 100,000 iterations each. All three lived to the end. Every
5,000 iterations each run's brains played their own past.

- **The brains did not keep getting better.** In the second half, the later
  brains scored 0.529 against the brains of 5,000 iterations before, with a
  band of 0.427 to 0.630 over 30 checks. The band includes a half. Against
  the brains of iteration 5,000 they scored 0.496 (0.387 to 0.604): the
  brains of iteration 100,000 are no better than those of iteration 5,000.
- **Nothing else changed.** Of each world's ten stretches of 10,000
  iterations, none differs from the mean of the ten by more than 9% in the
  number of [agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions."), or by more than 6% in links, [Gini](measuring-tokens.md#the-gini-coefficient-and-the-lorenz-curve "How unequally tokens are held: 0 if every agent holds as many, near 1 if one holds nearly all.") or [dimension](measuring-space.md#three-ways-to-measure-a-networks-dimension "How fast the number of agents within a distance grows with the distance: as its square in a plane, its cube in space."). In
  every world kept the [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") age is two to four iterations, and no agent
  is older than 53.
- **Nothing of a brain lasts.** Two kept worlds 20,000 iterations or more
  apart have brains with nothing in common, in all three worlds. In two of
  them little or nothing is left after 2,500 iterations. In s4003 one brain
  is held for 2,500 to 10,000 iterations, again and again, and then lost.
- **Each era plays in its own way.** Shown the same situations, brains of
  different eras decide nearly as differently as random brains do. Every
  era shares one habit, a yes to links. How a brain stakes differs from
  era to era, and the eras tie when they meet. All three worlds play the
  lottery, where no way of staking beats another.

So time is not what is missing. The rule by which a brain changes draws
some of its weights afresh, and selection does not hold a brain against
that for long. A world that does not keep what it has found cannot build on
it. The plan follows as it was written, and then
[what happened](#what-happened).

## Why a long run, and why these worlds

Round 3's brains got better early and then stopped. Pooled over 17 worlds,
the later eras beat the brains of iteration 250 in 71% of contests, those of
iteration 500 already in 76%, and the eras after 1,500 beat those of 1,500 in
exactly half
([Did the brains get better?](round-3-eras-against-each-other.md)). The
notebook's two longest worlds, of [B2](b1-and-b2.md "The second baseline: B1 with the rules that keep its network from breaking and its agents from staking or breeding themselves to death."), climbed for 20,000 to 25,000 iterations
and then only wandered
([Every era against three](every-era-against-three.md)). Open-ended
evolution would keep finding better brains for as long as it runs. Whether
time is what is missing needs a run long enough to tell.

The worlds are the first three of the evolution rank
([Candidates for open-ended evolution](candidates-for-open-ended-evolution.md)):
the worlds whose lines spread furthest beyond chance, whose children play
most like their parents, and whose selection on what the brains do is
clearest. All three play the lottery and have no revolutions.

| world | rank | generations in round 3's 3,000 iterations | copies made by conquest | seconds an iteration at 10,000 tokens | 100,000 iterations |
|---|---|---|---|---|---|
| s4003, strongest first (Experiment 42) | 1 | 3,317 | 58% | 6.0 | 167 worker-hours |
| s4002, weakest first (Experiment 41) | 2 | 4,014 | 67% | 6.4 | 177 worker-hours |
| s4008, weakest first (Experiment 41) | 3 | 4,014 | 64% | 4.6 | 128 worker-hours |

The seconds are the lab's cost model for each world's own kind of run
([What a simulation costs](runs-and-records.md#what-a-simulation-costs)).

- **Fresh worlds, not continued.** A world of round 3 played on would keep
  round 3's recording, 30,000 tokens and a whole world every 250 iterations:
  over 100 GB a world. Each run starts anew with seed 4801, at a third of
  round 3's size and with as many founders per token as round 3 gave it.
- **Can they live at 10,000 tokens?** Nobody knows: none of the three has
  been played at that size. s3058 lived at 30,000 tokens in round 3 and died
  at 10,000 in all three control runs of Experiment 46
  ([Why does evolution level off?](why-does-evolution-level-off.md)). So the
  plan names three reserves, the next worlds by the rank: s4007 weakest first
  (Experiment 41), s4003 weakest first (Experiment 41) and s4007 strongest
  first (Experiment 42). A world that dies out before iteration 10,000 is
  replaced by the next reserve, with the same seed.

## What is kept

- **Every frame.** The brain-copy tree, which the evolution rank reads for
  heredity, novelty and selection, is built from all of a run's frames in
  order. A run that keeps a frame only every few iterations (`frames_every`,
  [Runs and experiments](runs-and-records.md#runs-and-experiments)) could not
  be read that way. Every frame costs a world about 13 to 22 GB over 100,000
  iterations.
- **A whole world every 2,500 iterations**, brains included: 40 eras a run,
  for the readout's contests and for any played later.
- A checkpoint every 100 iterations, and the graph's costly statistics every
  25.

## The readout

At each check, every 5,000 iterations, the run stops and the world kept there
plays ([A readout](measuring-evolution.md#a-readout-contests-while-a-run-goes-on)):

- **the brains of 5,000 iterations before:** are they still getting better
  lately?
- **the brains of iterations 5,000 and 50,000:** how far have they come since
  the early gain, and since the middle of the run?

Each pairing has four coins, and each coin is played twice with the same
deal, once with the later brains in each place. Every coin has a deal of its
own. Odd coins play on the later
era's world, even ones on the earlier era's. A contest lasts 100 iterations,
or until one side has no agent left
([When one side is gone](measuring-evolution.md#when-one-side-is-gone)).
That is 376 contests a run, 1,128 in all. The lab plays a check's contests
before anything else, so a run waits at its check until they have started.
The lab's panel above draws each run's scores as they come in: a dot for each
check and earlier era, with two standard errors either side, and 0.5 dashed.

A score above 0.5 against the recent past could also come from brains that go
round in circles, each beating the one before it and losing to older ones.
The fixed eras tell the two apart: against brains that only circle, the
scores against iterations 5,000 and 50,000 stay near 0.5.

## How it is read

<!-- thesis E48 -->
> [!quote] The thesis of Experiment 48, written down before any of its runs existed
> **The claim.** Round 3's best brains keep getting better for 100,000 iterations. Played fresh at 10,000 tokens under the rules of the three worlds the evolution rank puts first, in the second half of each run the brains of every check beat the brains of 5,000 iterations before.
>
> **Why it would be so.** In round 3's 3,000 iterations the brains got better early and then stopped: pooled over 17 worlds, the later eras beat the brains of iteration 250 in 71% of contests, those of iteration 500 already in 76%, and the eras after 1,500 beat those of 1,500 in exactly half (Did the brains get better? Round 3's eras against each other). The notebook's two longest worlds, of B2, climbed for 20,000 to 25,000 iterations and then only wandered (Every era against three). Open-ended evolution would keep finding better brains for as long as it runs, so the direct test is a long run of the worlds with the most evolution by the rank: lines that spread far beyond chance, faithful copies and selection on what the brains do (Candidates for open-ended evolution). These three lived through 3,300 to 4,000 generations of brain copies in round 3's 3,000 iterations; 100,000 iterations give them about 33 times as long.
>
> **It holds if:** Pooled over the runs and the ten checks from 55,000 to 100,000, the later brains' mean score against the brains of 5,000 iterations before is above 0.5, and so is the whole of its band, two standard errors either side; each pairing (one check of one run, the mean of its four coins) is one value. A world that dies out before iteration 10,000 is replaced by the next world by the rank, with the same seed, in the order of the reserves; a world that dies out later counts with the checks it reached.
>
> **It fails if:** The band includes 0.5 or lies below it: in the second half the brains no longer beat their recent past, and evolution has levelled off, as in round 3. If fewer than two runs reach iteration 100,000, the thesis is undecided. The scores against the brains of iterations 5,000 and 50,000, which tell steady progress from brains that only go round in circles, are reported beside, as are the brain-copy tree's readings over the whole run; they do not decide.
<!-- /thesis -->

## What it costs

By the lab's cost model, the three runs take about 472 worker-hours, and the
contests at most about 180 more, fewer where they end early: about 650 in
all. That is about 13 and a half days on the lab's two workers, or about 9 on
three. The frames take about 50 GB, and each run's kept worlds up to 2 GB
more.

## What happened

The three runs were started on 22 November 2026, stopped on 23 November,
started again on 26 November and ended on 6 and 7 December. All three
worlds lived for 100,000 iterations, so no reserve was needed.

### The thesis fails

| the later brains against | checks | all three worlds | s4003 | s4002 | s4008 |
|---|---|---|---|---|---|
| **5,000 iterations before, checks 55,000 to 100,000 (the thesis)** | 30 | **0.529 (0.427 to 0.630)** | 0.491 (0.243 to 0.739) | 0.502 (0.352 to 0.652) | 0.594 (0.481 to 0.707) |
| 5,000 iterations before, checks 10,000 to 50,000 | 27 | 0.507 (0.399 to 0.615) | 0.475 (0.241 to 0.709) | 0.524 (0.362 to 0.687) | 0.522 (0.346 to 0.698) |
| iteration 5,000, checks 15,000 to 50,000 | 24 | 0.459 (0.362 to 0.556) | 0.500 (0.305 to 0.695) | 0.451 (0.291 to 0.610) | 0.427 (0.260 to 0.593) |
| iteration 5,000, checks 55,000 to 100,000 | 30 | 0.496 (0.387 to 0.604) | 0.615 (0.386 to 0.844) | 0.498 (0.340 to 0.657) | 0.374 (0.223 to 0.525) |
| iteration 50,000, checks 60,000 to 100,000 | 27 | 0.570 (0.454 to 0.685) | 0.726 (0.495 to 0.957) | 0.638 (0.492 to 0.784) | 0.345 (0.220 to 0.470) |

A score is the later brains' share of the agents at the end of a contest. A
check is one value, the mean of its four coins, and each band is two
standard errors either side of the mean of the checks.

- **The thesis's line.** Over the 30 checks of the second half the later
  brains scored 0.529 against the brains of 5,000 iterations before: 18
  checks above a half, 11 below, one at a half. The band, 0.427 to 0.630,
  includes a half. By its own words the thesis fails: in the second half
  the brains no longer beat their recent past.
- **Each world alone** says the same. No world's band lies above a half:
  0.491, 0.502 and 0.594.
- **The first half** is no different: 0.507 (0.399 to 0.615). The brains
  were level with their recent past from iteration 10,000 on.
- **The early gain is there.** By iteration 5,000 the brains beat the
  founders with 1.00, 0.87 and 1.00. Whatever these worlds learn, they
  learn before iteration 5,000, as round 3's worlds did
  ([Did the brains get better?](round-3-eras-against-each-other.md)).

<!-- figure hundredthousand/scores -->
![Every check of the three runs](../figures/hundredthousand/scores.svg)

**Every check of the three runs.** One panel for each world. Each dot is one check: the share of the agents the later brains held at the end, the mean of four coins. Blue, joined by a line: against the brains of 5,000 iterations before. Orange: against the brains of iteration 5,000. Violet: against the brains of iteration 50,000. The dashed line is a tie. The grey field holds the checks from 55,000 to 100,000; the thesis reads the blue dots in it.

> [!example]- How to make this figure
> **Runs.** The three runs of Experiment 48 (`python3 gol_lab.py run E48`), each 100,000 iterations at 10,000 tokens, and the 1,128 contests of their readout.
>
> **Data.** From `research/long/e48.json`, which `python3 research/long/e48.py` writes.
>
> 1. For each contest, the later era's share of the agents at its end; a coin is the mean of its two contests, which play one deal with the two sides in swapped places.
> 2. A check's score against one earlier era is the mean of its four coins.
> 3. Draw each run's scores against the iteration of the check, one colour for each kind of earlier era.
>
> **To make it again:** `python3 book_figures.py hundredthousand`.
<!-- /figure -->

### The brains of iteration 5,000 are as good as those of 100,000

The thesis could have failed in two ways. The brains could stand still. Or
they could go round in circles, each beating the one before it and losing
to older ones. The fixed eras tell these apart, and they show neither a
gain nor a circle.

- **Against iteration 5,000**, the later brains scored 0.459 (0.362 to
  0.556) in the first half and 0.496 (0.387 to 0.604) in the second. After
  95,000 more iterations a world's brains do not beat the ones it had at
  iteration 5,000.
- **Against iteration 50,000**, they scored 0.570 (0.454 to 0.685) taken
  together, and the worlds disagree. In s4003 and s4002 the later brains
  did better, 0.726 and 0.638, with bands that just include a half. In
  s4008 they did worse: 0.345, with a band of 0.220 to 0.470 that lies below
  a half. There the brains of iteration 50,000 beat most of what came
  after.
- **One band of the fifteen** that the table gives for single worlds
  misses a half. Where nothing differs at all, about one band in twenty
  misses by chance. So s4008's strong
  brains of iteration 50,000 may be luck. If they are real, they say that
  one era's brains can be better than another's, and that the world did not
  keep them.
- **A circle would look different.** Brains that go round in circles would
  beat the brains of 5,000 iterations before and tie with the fixed eras.
  Here they tie with both.

### What a contest can and cannot see

- **Most contests end with one side alone.** Of the 1,104 contests after
  the founders', 878 ended with one side holding 99 agents in 100 or more.
  So one contest says who won and little more, as in round 3.
- **No home advantage.** The later brains scored 0.514 on their own world
  and 0.513 on the earlier era's.
- **What the run could have seen.** With 30 checks the band is 0.10 wide on
  either side. An average score of about 0.6 or more would have counted as
  a gain. A smaller gain than that cannot be ruled out: the band reaches
  up to 0.630.

### Nothing changes in a hundred thousand iterations

| world | agents | fewest to most | links an agent | Gini | dimension | different brains | births an agent and iteration |
|---|---|---|---|---|---|---|---|
| s4003 | 2,967 to 3,374 | 205 to 6,750 | 4.43 to 4.84 | 0.363 to 0.382 | 2.41 to 2.46 | 1,067 to 1,282 | 0.63 to 0.67 |
| s4002 | 1,653 to 1,725 | 45 to 4,008 | 3.74 to 3.80 | 0.465 to 0.480 | 2.39 to 2.50 | 1,314 to 1,377 | 0.50 to 0.59 |
| s4008 | 1,633 to 1,856 | 146 to 4,061 | 3.88 to 4.01 | 0.493 to 0.534 | 2.68 to 2.94 | 839 to 950 | 0.62 to 0.68 |

Each cell but one gives the least and the greatest of ten averages, one for
each stretch of 10,000 iterations, read after the [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone."). "Fewest to most" is
the smallest and the largest number of agents the world ever had after its
start.

- **Every stretch is like every other.** The stretch furthest from the
  mean of the ten differs from it by 9%, 2% and 7% in the number of agents,
  by 6%, 1% and 2% in links an agent, by 3%, 2% and 4% in the Gini of the
  tokens, and by 1%, 3% and 5% in the dimension.
- **Inside each stretch the world booms and busts.** s4003 has between 205
  and 6,750 agents, around a mean of 3,100. s4002 fell to 45 agents at
  iteration 66,742 and came back. No stretch is without a bust, and no bust
  ended a world.
- **Lives are short from start to end.** Each run kept 39 worlds from
  iteration 5,000 on. In all of them the median age is two iterations in
  s4003, two or three in s4008, and two to four in s4002. The oldest agent
  in any kept world was 23 iterations old in s4003, 49 in s4002 and 53 in
  s4008. An agent has a child in about two iterations of three, in s4002
  in one of two.
- **Nothing appeared late that was not there early.** By every average
  read here, the last 10,000 iterations are like the first.

<!-- figure hundredthousand/course -->
![The number of agents, in ten stretches of 10,000 iterations](../figures/hundredthousand/course.svg)

**The number of agents, in ten stretches of 10,000 iterations.** Each dot is a world's mean number of agents after the game over 10,000 iterations. The pale band runs from the fewest to the most agents the world had in that stretch. Every stretch has its booms and its busts, and no stretch differs from the others.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *Every check of the three runs* above.
>
> 1. From each run's `stats.jsonl`, the rows after the game (phase 2): `nodes`, the number of agents.
> 2. Over each stretch of 10,000 iterations, the mean, the least and the most.
>
> **To make it again:** `python3 book_figures.py hundredthousand`.
<!-- /figure -->

### Nothing of a brain lasts

A world of each run was kept every 2,500 iterations, with every agent's
brain. A brain is a long row of numbers, its weights and biases, called
weights here: 9,459 of them in s4003, 12,835 in s4002 and 7,123 in s4008. How alike two brains are can be
read as the cosine between their rows: 1 for the same brain, 0 for two
brains with nothing in common. Two brains drawn at random give about 0.01,
one way or the other.

- **At one moment, a world is nearly one brain.** Two agents of the same
  kept world are alike by 0.76 in s4003, 0.71 in s4002 and 0.85 in s4008
  (the middle of the 39 kept worlds). The living are close copies of one
  another.
- **Across time, that brain is gone.** The table gives how alike the mean
  brains of two kept worlds are, by how far apart the two are. The mean
  brain is the average of every weight over a world's agents.

| iterations apart | s4003 | s4002 | s4008 |
|---|---|---|---|
| 2,500 | 0.214 | 0.001 | 0.047 |
| 5,000 | 0.066 | −0.002 | 0.003 |
| 10,000 | 0.008 | 0.002 | 0.001 |
| 20,000 | 0.000 | 0.001 | 0.001 |
| 40,000 | −0.005 | 0.001 | −0.007 |
| 80,000 | 0.010 | −0.003 | 0.007 |

- **After 20,000 iterations nothing is left**, in any of the three worlds.
  Over all pairs of kept worlds 20,000 iterations or more apart the mean is
  −0.001, 0.000 and 0.000. No single pair that far apart is above 0.05.
- **s4002 keeps nothing even for 2,500 iterations** (0.001), and s4008
  very little (0.047, never more than 0.126).
- **s4003 holds a brain for a while, and then loses it.** From one kept
  world to the next, between −0.015 and 0.765 of its mean brain is still
  there. In 14 of 38 steps it is more than a quarter. The longest such
  stretch runs from iteration 37,500 to 47,500: four steps in a row. Then
  the brain is replaced. The most that is left after 5,000 iterations is
  0.55, after 10,000 iterations 0.18, and after 20,000 iterations 0.02.
- **The brains do not travel; they are drawn again.** Two mean brains are
  as far apart after 2,500 iterations as after 80,000: 2.2 and 2.5 times
  the spread of the agents' own brains in s4003, 2.2 and 2.2 in s4002, 3.3
  and 3.4 in s4008. A brain that kept moving one way would get further and
  further from where it was. These do not.

<!-- figure hundredthousand/held -->
![How much of a brain lasts](../figures/hundredthousand/held.svg)

**How much of a brain lasts.** A world's mean brain is the average of every weight over its agents. How much of it is still there later is the cosine between the mean brains of two kept worlds: 1 for the same brain, 0 for two brains with nothing in common. Left: the mean over all pairs of kept worlds from iteration 5,000 on that lie so far apart; its scale ends at 0.3. Right: every kept world against the one 2,500 iterations before it. In s4003 one brain is held for a while, again and again, and then lost; in the other two little or nothing is left after 2,500 iterations.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *Every check of the three runs* above.
>
> 1. For each world kept (one every 2,500 iterations, from 5,000 on), write every agent's brain as one row of all its weights, and average the rows: the mean brain.
> 2. The cosine between two mean brains is their inner product over the product of their lengths.
> 3. Left: average the cosines of all pairs the same number of iterations apart (lags with fewer than four pairs are left out). Right: the cosine of each kept world with the one before.
>
> **To make it again:** `python3 book_figures.py hundredthousand`.
<!-- /figure -->

### Why nothing lasts: the mutation draws weights afresh

When a brain changes, two things happen
([What a change does](rules-in-detail.md#what-a-change-does)). A share of
its weights is nudged a little. And, with a chance, a share of a layer's
weights is thrown away and drawn afresh. Both shares and the chance are the
same [setting](settings.md "One number or switch of a run's rules, fixed before it starts."), `mutation_sparsity`: 0.3 in s4003, 0.1 in the other two. So
one mutation draws afresh 9% of a brain in s4003, on average, and 1% in
s4002 and s4008. A weight that is drawn afresh keeps nothing of what it
was. Only selection can hold a weight against this: the copies that keep
it must leave more copies than those that lose it.

How often a line of descent really changed was counted from the frames. A
frame says who was born to whom, who won which node, and which brain got a
new id. So every living agent can carry a count of the copies and the
changes its brain's line went through. The living share nearly all of
their ancestry, so the difference between two kept iterations is what the
line went through in between. The frames before the stop of 23 November
are gone, so the count starts at iteration 17,193 in s4003, 27,509 in
s4002 and 18,301 in s4008.

| in 2,500 iterations, on a line of descent | s4003 | s4002 | s4008 |
|---|---|---|---|
| copies | 2,118 | 3,342 | 3,283 |
| of them births | 746 | 1,125 | 975 |
| of them nodes won | 1,372 | 2,216 | 2,308 |
| changes of the brain | 121 (49 to 207) | 1,904 | 513 (459 to 550) |
| changes chance would give | 424 | 1,943 | 695 |
| the line's changes as a share of chance | 0.29 | 0.98 | 0.74 |
| of the mean brain still there, over the same steps | 0.221 | 0.000 | 0.044 |

What chance would give is the rate at which all brains of the world
change, counted in the same frames, times the copies of the line (in
s4008, where a brain may change after every game, times the games and the
births).

- **In s4003 mutants lose.** A line of descent changes on 6 copies in 100,
  where 20 in 100 of all copies change. The lines that last went through
  0.29 times the changes chance gives. That fits what Experiment 49 found
  in a kept world of s4003: a line changed by one mutation leaves 0.69
  times the copies of an unchanged one
  ([Are mutants as fit as their parents?](are-mutants-as-fit-as-their-parents.md)).
- **In s4003 the changes that last are the small ones.** About one change
  in four (0.24) draws none of the brain's four tables of weights afresh
  and only nudges numbers. The line went through 0.29 times the changes
  chance gives, 49 to 207 in every 2,500 iterations. Had they been average
  changes, 60 of them would leave 0.005 of the brain. In the step where
  most was held, 0.765 was left after 60. So nearly all the changes that
  got through only nudged.
- **Where the line changes less, more of the brain is held.** Over s4003's
  33 steps, the fewer changes a step has, the more of the mean brain is
  still there ([rank correlation](statistics.md#rank-correlation "How alike two orders are: the correlation of the ranks, 1 when the orders agree and 0 when one says nothing of the other.") −0.90). The steps that hold more than a
  quarter have 82 changes on average, the others 146. So s4003 holds a
  brain while selection stops the large changes, and loses it when one
  gets through.
- **In s4008 selection holds a little.** The line went through 0.74 times
  the changes chance gives. As many average changes would leave 0.006 of
  the brain; 0.044 is left.
- **In s4002 a mutant is as good as its parent.** The line changed as
  often as chance gives (0.98). Nothing works against a change there, and
  nothing of the mean brain is left after 2,500 iterations. Its mutation is
  the smallest of the three, and a child's brain is mixed from two brains
  as well.

### Do brains of different eras decide alike?

Two different rows of weights can decide alike. So the brains were also
compared by what they do. From the world kept every 5,000 iterations, 30
agents were drawn at random, and 30 founders with them, whose brains are
random. Every brain was shown the same 240 situations: what 60 living
agents read in each of the worlds kept at iterations 25,000, 50,000, 75,000
and 100,000. Nothing is played for this. How differently two brains decide
is a number from 0, the same in every situation, to 1
([How each pillar is read](candidates-for-open-ended-evolution.md#how-each-pillar-is-read)).

| how differently they decide | s4003 | s4002 | s4008 |
|---|---|---|---|
| a brain and itself, with other random inputs | 0.05 | 0.00 | 0.00 |
| two agents of one era | 0.27 | 0.29 | 0.28 |
| two agents of eras 5,000 iterations apart | 0.34 | 0.34 | 0.34 |
| two agents of eras 20,000 iterations apart | 0.34 | 0.34 | 0.33 |
| two agents of eras 80,000 iterations apart | 0.32 | 0.34 | 0.34 |
| an agent and a founder | 0.39 | 0.38 | 0.38 |
| two founders | 0.39 | 0.39 | 0.39 |

- **Each era has its own way of playing.** Two agents of different eras
  decide more differently (0.32 to 0.34) than two agents of one era (0.27
  to 0.29), and nearly as differently as two random brains (0.39).
- **How far apart the eras are makes no difference.** Eras 5,000 iterations
  apart differ as much as eras 80,000 apart. Nothing drifts further and
  further; an era is simply another draw.
- **Something is shared by all eras, and it is always the same amount.** On
  a scale from a founder (0) to an agent of the same era (1), an agent of
  another era stands at 0.4 to 0.5, at every lag. That part was there by
  iteration 5,000 and never grew.

What the eras share and what they do not shows in four decisions, each a
brain's average over the 240 situations:

| decision | world | founders | the 20 eras together | the lowest and the highest era |
|---|---|---|---|---|
| says yes to a link | s4003 | 0.46 | 0.80 | 0.57 to 0.94 |
| | s4002 | 0.54 | 0.85 | 0.75 to 0.94 |
| | s4008 | 0.51 | 0.86 | 0.71 to 0.96 |
| spreads its stake over several nodes | s4003 | 0.49 | 0.52 | 0.03 to 0.90 |
| | s4002 | 0.63 | 0.43 | 0.07 to 0.93 |
| | s4008 | 0.54 | 0.48 | 0.04 to 0.81 |
| share of its tokens staked at home | s4003 | 0.27 | 0.39 | 0.24 to 0.66 |
| | s4002 | 0.31 | 0.28 | 0.15 to 0.42 |
| | s4008 | 0.31 | 0.31 | 0.18 to 0.45 |
| share of its tokens given to a child | s4003 | 0.47 | 0.40 | 0.25 to 0.54 |
| | s4002 | 0.36 | 0.28 | 0.15 to 0.45 |
| | s4008 | 0.41 | 0.32 | 0.14 to 0.42 |

- **What every era shares is a yes to links.** The founders say yes to a
  link about half of the time. Every era of every world says yes more often
  than that, 0.80 to 0.86 on average.
- **How an era stakes is its own.** In one era nearly every brain puts its
  whole stake on one node (0.03); in another nearly every brain spreads it
  (0.93). The share kept at home runs from 0.15 to 0.66 between eras. And
  these eras tie when they meet.
- **That fits the lottery.** All three worlds play the lottery, and under
  the lottery every way of staking returns the tokens put in, on average
  (`research/efficient/RESULTS.md`, card D2). Selection has nothing to hold
  a way of staking by. So the staking wanders, and what is held is the
  little that pays: links.

### Are these worlds healthy?

Each of the three worlds was scored alone among the 82 living worlds of
round 3 by the notebook's six criteria of health: decentralised,
resilient, a space, diverse, uneven, and few tokens culled
([Round 3 of the screen](a-screen-of-random-worlds.md)). A score says how
many worlds a world does better than: 1 is the best, near 0 the worst. A
world's place says how many of round 3's 82 are healthier, plus one. In
brackets stands the world of round 3 whose rules it plays, which had
30,000 tokens and 3,000 iterations.

| world | place | health | decentralised | resilient | space | diverse | uneven | few culls |
|---|---|---|---|---|---|---|---|---|
| s4002 | 18 (3) | 0.508 (0.566) | 0.31 (0.58) | 0.61 (0.66) | 0.58 (0.67) | 0.70 (0.71) | 0.65 (0.62) | 0.35 (0.29) |
| s4008 | 19 (4) | 0.493 (0.555) | 0.23 (0.38) | 0.59 (0.60) | 0.69 (0.85) | 0.56 (0.60) | 0.78 (0.78) | 0.36 (0.33) |
| s4003 | 28 (26) | 0.473 (0.478) | 0.73 (0.91) | 0.50 (0.44) | 0.60 (0.68) | 0.51 (0.54) | 0.48 (0.48) | 0.20 (0.17) |

- **In the upper third, none near the top.** The three stand at places 18,
  19 and 28 of 83. Each is a little less healthy than its world of round
  3, which stands at 3, 4 and 26.
- **A world of 10,000 tokens is a small copy of the world of 30,000.** It
  has a third of the agents (1,664 against 5,258, 1,741 against 5,205,
  3,108 against 8,936) and the same links an agent (3.8 and 3.8, 3.9 and
  3.9, 4.6 and 4.6). Resilience, diversity and unevenness hardly differ.
- **What it loses is room.** The smaller world is less wide and scores
  lower as a space, and it is less decentralised. Its dimension is a little
  lower too: 2.46 against 2.58, 2.79 against 2.90, 2.44 against 2.52.
- **A hundred thousand iterations did not make a world healthier or
  sicker.** Health here is an average over the whole run, and the run's ten
  stretches do not differ.

One thing differs from how round 3 was scored. Some of health's readings
are made from frames, and the frames up to the stop of 23 November were
deleted. Those readings start where the frames start: 2,899, 3,267 and
3,312 of 4,000 frames were read. The statistics, which the other readings
use, are whole. The culls are those of both [cleanups](one-iteration.md#cleanup "The end of every phase: only the largest connected piece of the network lives on, and the tokens of the dead are shared out.") of an iteration, as
health counts them since 10 December (see How our view changed).

### What this means

- **Time is not what is missing.** That is the first question of this
  page. Thirty-three times round 3's length changed nothing: not the
  brains' strength, not the worlds' averages, not the length of a life.
  The first plan for this page, of 9 October, claimed as much for [B1](b1-and-b2.md "The first baseline: the algorithm exactly as a new run is offered it."): a
  world "goes on wandering, but within bounds it reaches in its first few
  thousand iterations, and nothing appears late that was not there early".
  That plan was never played. For round 3's three best worlds its claim
  holds.
- **These worlds keep very little of what they find.** No weight is kept
  for 20,000 iterations. Of what the brains do, one habit is kept by every
  era, a yes to links, and it was there by iteration 5,000. How a brain
  stakes is drawn anew in every era, and one draw is about as good as
  another: that is what the contests show. A world that keeps so little
  has little to build on.
- **Under the lottery there is little to find.** The three worlds the
  evolution rank puts first all play the lottery, where no way of staking
  beats another in tokens. A long run of such a world tests whether
  evolution goes on where the game gives it almost nothing to select.
- **The plateau is a balance, and it is reached early.** Selection finds a
  brain that can live within a few thousand iterations. From then on
  mutation takes away as fast as selection can hold. More time adds
  nothing to a balance.
- **The way out is known, and it is closed too.** A smaller mutation keeps
  the brain: where one change touches ten numbers, the worlds become an
  order of equal agents, and that order stands still
  ([A world of equals](a-world-of-equals.md)). A size of mutation that
  each brain inherits shrinks at once and stays small
  ([Experiment 58](a-world-of-equals.md#a-step-each-brain-inherits)). So
  these rules have two ends, a brain that cannot be kept and a brain that
  no longer moves, and neither evolves on.
- **The evolution rank did not pick out worlds that evolve on.** It reads
  lines that spread beyond chance, faithful copies and selection on what
  brains do, all inside 3,000 iterations. These three worlds have all of
  that, and here selection can be seen at work against mutants. It keeps;
  it does not build.

### What this does not show

- **Three worlds, one seed each**, at 10,000 tokens, a third of round 3's
  size. Other worlds of round 3 may differ; the fourteen worlds of old
  agents were never tested.
- **What the brains do was read in 240 situations of four kept worlds**,
  by six kinds of decision, for 30 agents an era. A habit that shows only
  in rare situations, or in what a brain writes to its [neighbours](the-world.md#the-network "An agent joined to another by a connection."), would
  not be seen.
- **Whether the largest stake would do better.** All three worlds play the
  lottery. Where the largest stake wins, a way of staking can pay, and a
  long run could look different. Round 3's world of that kind closest to
  the top of the rank was not played here.
- **Small gains.** A gain of less than about 0.1 in the score would not
  have been seen.
- **s4002's scores are pulled towards a half**, since a child there carries
  half a neighbour's brain, often of the other era. Its readout is the
  weakest of the three.
- **The brain-copy tree's own readings were not made.** The thesis said
  they would be reported beside: lines that spread beyond chance, novelty,
  selection on what brains do, heredity. The tree is built from every frame
  in order, and the frames up to the stop of 23 November were deleted on
  25 November to free the disk. What was counted instead, from the restart
  on, is the copies and changes along the lines that last.

### What could be asked next

None of these is chosen; they are for the author to pick from.

1. **A long run where the largest stake wins.** Here no way of staking
   beats another, and staking wanders. The same readout on a world of
   round 3 that lives long under `contest` = largest stake would ask
   whether a game with something to find is searched for longer. It plays
   new worlds, and under the one-day rule it would have to be far shorter:
   the brains here were level from iteration 10,000 on, so 20,000
   iterations with a check every 2,500 would already say much.
2. **A long run need not keep every frame.** These three kept 65 GB of
   frames, read once here for a count. A world every 2,500 iterations and the
   statistics were enough for everything on this page.
3. **A change that does not draw afresh.** The engine's mutation nudges and
   redraws at once. Whether the redrawing alone is what a world cannot
   keep up with could be asked with the nudge alone, in s4003's rules.
   It is a change of settings, and the notebook's course is now to change
   how a world is built
   ([Where the search stands](where-the-search-stands.md#what-is-asked-next)),
   so this stands last.

### What it cost

The three runs took 393 worker-hours (158, 130 and 105) and the 1,128
contests 94: 487 in all, against about 650 planned. The runs hold 65 GB.

### How it was read

`python3 research/long/e48.py` reads the readout's contests, the three
runs' statistics and their kept worlds, plays nothing, and writes
`research/long/e48.json`. The figures are drawn from that file by
`python3 book_figures.py hundredthousand`. `python3
research/long/e48_play.py` shows the kept brains the same situations and
writes `research/long/e48_play.json`. `python3 research/long/e48_line.py`
counts the copies and changes along the lines from the frames
(`e48_line.json`), and `python3 research/long/health48.py` scores the
three worlds' health (`health48.json`).

## The plan of 9 November 2026

Before Experiment 48, this page proposed three worlds of health's shortlist,
seeds 3080, 3008 and 3026, played on from iteration 3,000 to 100,000 under
their own settings and seeds: about 115 worker-hours and about 60 GB of disk,
with a draft thesis on health and on contests between iterations 50,000 and
100,000. It was never written as a plan. After the review of 11 November,
worlds are chosen by the evolution rank, not by health, and a long run starts
fresh, since a world played on keeps round 3's recording. The proposal and its
draft thesis are in the notebook's history (`git show
85be41c:book/pages/a-hundred-thousand-iterations.md`).

## Experiment 11, as planned on 9 October 2026

The first plan asked whether B1's agents fail to cooperate only because they
lack the time. One world of B1 at 204,800 tokens, seed 1, would be left for
100,000 iterations. It would advance in blocks of 500, with a sentinel that
stops it when something goes wrong and flags it when something stands out, and
keep frames only in short windows. It needed three things the lab could not do
on 9 October; of these, only kept checkpoints have been built since. Contests
then showed that B1's brains learn nothing after their first 50 to 100
iterations, and B1 is no longer measured against. So the plan is obsolete. Its plan file is `book/experiments/drafts/E11.json`. The
whole plan of 9 October, with its reasons, method, sentinel and costs, is in
the notebook's history: `git show
9ec755d:book/pages/a-hundred-thousand-iterations.md`. Its thesis stays here,
word for word.

> [!quote] The thesis of Experiment 11, written down before any of its runs existed
> **The claim.** Time is not what is missing. A world of 204,800 tokens left for 100,000 iterations, thirty times longer than any world of this book has lived, goes on wandering, but within bounds it reaches in its first few thousand iterations, and nothing appears late that was not there early. Its agents do not learn to cooperate: they stake on kin as they stake on strangers, the same two brains still rarely face each other twice, and the brains stay nearly blind.
>
> **Why it would be so.** Part III found what stands in the way of cooperation in the rules, not in a lack of time ([Chapter 40](what-the-baseline-world-is.md#what-the-measurements-say-about-open-ended-evolution)): a node's brain is replaced almost every game, so nobody meets anybody twice ([Chapter 38](cooperation-help-and-gliders.md#do-agents-cooperate-help-kin-and-partners)); brains cannot see who is kin; and nothing an agent does creates anything. [Chapter 19](what-the-brains-are-like.md) found the brains nearly blind, with a gain of 0.0015 and their first-layer weights already, by iteration 3,000, at the balance between the jitters of mutation and its resets, so that selection can only set constants, and it has set them alike in every world. A hundred thousand iterations are a great deal of evolution: some 27,000 agents, each brain changed with probability 0.2 after every game, try some 500 million changed brains, and the living come to descend from a single founder every few hundred iterations ([Chapter 18](b1-brains-lineages-and-messages.md#genotypes-and-lineages)), so one line takes the world over again and again, dozens of times at the least. What is one step away will be found; what needs the rules changed will not. Against this: evolution raised the gain 2.5 times in 3,000 iterations ([Chapter 19](what-the-brains-are-like.md)), and the [baseline](b1-and-b2.md "The stated rules an experiment starts from: B1 or B2. Drawn worlds are stored as changes from B1, but judged against each other.") worlds are still moving at the longest scale yet measured: a mean over 500 iterations keeps between a third and two thirds of the spread of single iterations (a Hurst exponent of 0.8 to 0.9, in the 26 worlds of Experiment 2), so no world has yet been seen at rest.
>
> **It holds if:** From iteration 2,000 on, over at least 50,000 iterations, all three hold. (1) The wander levels off: for at least seven of the eight statistics (agents; [connections](the-world.md#the-network "A link between two agents of the network: they are neighbours, and can stake on each other's nodes.") per agent; Gini; births per agent; the share of stakes placed at home; the share of nodes kept; genotypes per agent; families), the median difference between the means of 500-iteration blocks 20,000 to 50,000 iterations apart is at most twice the median difference between blocks 2,000 to 5,000 iterations apart. (2) In no three successive windows from iteration 5,000 on does the ratio of stakes on kin to stakes on others leave 0.85 to 1.15 (in the baseline worlds 0.89 to 1.10), or the share of connections whose two brains face each other again one game later rise above 10% (in the baseline worlds 3% to 9%). (3) At every kept checkpoint the median gain of the brains stays below 0.005 (in the baseline worlds 0.0011 to 0.0017).
>
> **It fails if:** Any one of: for two or more of the eight statistics, the difference at 20,000 to 50,000 iterations is more than twice that at 2,000 to 5,000, so the world goes on moving on scales the shorter runs could not see; or the kin ratio or the share of lasting partners crosses its line in three successive windows, so cooperation has appeared; or the median gain passes 0.005, so the brains have begun to see. A world that dies, or is stopped, before iteration 52,000 decides nothing.

*Written while the notebook still numbered its chapters: each number is a link to the page it meant that day.*

## Where to go next

- [Did the brains get better? Round 3's eras against each other](round-3-eras-against-each-other.md):
  Experiment 45, where round 3's brains stopped getting better.
- [Why does evolution level off?](why-does-evolution-level-off.md):
  Experiment 46, one world's rules at 10,000 tokens with one thing changed at
  a time, and why its worlds died.
- [Candidates for open-ended evolution](candidates-for-open-ended-evolution.md):
  the evolution rank that chose these worlds, and the brain-copy tree.
- [A readout: contests while a run goes on](measuring-evolution.md#a-readout-contests-while-a-run-goes-on):
  how the checks are played and scored.
- [Every era against three](every-era-against-three.md): the longest worlds
  of the notebook, and where their evolution stopped climbing.
- [Does evolution keep going?](how-to-tell-a-world-that-keeps-evolving.md):
  the yardstick, and why B1 stops learning within its first hundred
  iterations.

## How this was made

The plan is `book/experiments/E48.json`. `research/screen/evolution_plans.py`
wrote it on 22 November 2026 from the evolution rank,
`research/screen/evolution.json`, and its thesis was written into it by hand
before any run. Nothing was played before the plan was written. The obsolete
plan of 9 October is `book/experiments/drafts/E11.json`; its working numbers
are in `research/Plans.md`.

<!-- runs E48 -->
> [!info]- The runs behind this page
> **3 runs.** Every condition below is run once for every seed (4801), for 100,000 iterations — or until its world dies out. Every setting is that of the baseline **B1** (the algorithm exactly as a new run is offered it) unless the condition changes it ([At a glance](settings.md#at-a-glance)).
>
> - **s4003 strongest first** — the settings of world 3 of [Experiment 42](a-screen-of-random-worlds.md#the-worlds-of-round-3-a-token-at-a-time) (seed 4003), as drawn but with `n_nodes` = 200; 10,000 tokens. Run `B1-10000-085a32-s4801`.
> - **s4002 weakest first** — the settings of world 2 of [Experiment 41](a-screen-of-random-worlds.md#the-worlds-of-round-3-a-token-at-a-time) (seed 4002), as drawn but with `n_nodes` = 50; 10,000 tokens. Run `B1-10000-f511a5-s4801`.
> - **s4008 weakest first** — the settings of world 8 of [Experiment 41](a-screen-of-random-worlds.md#the-worlds-of-round-3-a-token-at-a-time) (seed 4008), as drawn; 10,000 tokens. Run `B1-10000-1cfaa4-s4801`.
>
> To make these runs again: `python3 gol_lab.py run E48`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each run writes its settings, seed and engine version beside its frames, in `GraphOfLifeRuns/<run>/meta.json` and `provenance.json`.
<!-- /runs -->

## How our view changed

- **10 December 2026, later still: culls of both phases.** Health's sixth
  criterion now counts the culls of both cleanups of an iteration, for
  round 3's worlds too. The three worlds moved from places 19, 27 and 29
  to 18, 19 and 28, and their worlds of round 3 from 5, 8 and 18 to 3, 4
  and 26.

- **10 December 2026, later: counted, and one reading corrected.** For a
  few hours this page gave how often a line of descent changed as read from
  the weights alone: "about three changes" in s4003's most held 2,500
  iterations, and "about 300" against 500 or more by chance in s4008. Those
  readings took every change for an average one. Counted from the frames,
  the line went through 49 to 207 changes in every 2,500 iterations in
  s4003 and 513 in s4008. What was right is that the lines that last change
  less often than chance (0.29 and 0.74 of it). What was wrong is how: in
  s4003 it is not that almost no change gets through, but that only small
  changes do. The page also said that health was not scored; it is now, with
  the frame readings started where the frames start.
- **10 December 2026: read.** The three runs ended on 6 and 7 December
  and the thesis is judged: it fails. Until this day the page said that
  Experiment 48 was being played. What it kept changed on the way: the page
  says every frame is kept, and the frames up to the stop of 23 November
  were deleted on 25 November, so the brain-copy tree over the whole run
  cannot be built ([What this does not show](#what-this-does-not-show)).
- **26 November 2026: played on.** The author started Experiment 48 again
  from the Research Notebook tab, and its three runs went on from where they
  had stopped. The frames up to the stop had been deleted on 25 November to
  free the disk; the kept worlds, the statistics and the checkpoints stayed.
  On 3 December 2026 the runs stood at 67,903, 90,000 and 80,000
  iterations. The readout so far, each check one unit and the band two
  standard errors either side: against the brains of 5,000 iterations
  before, 0.507 (0.399 to 0.615) over the 27 checks from 10,000 to 50,000
  and 0.504 (0.384 to 0.624) over the 16 checks from 55,000 on; against the
  brains of iteration 5,000, 0.459 (0.362 to 0.556) and 0.473 (0.313 to
  0.632); against those of 50,000, 0.553 (0.398 to 0.708) over 13 checks.
  The thesis is judged when the runs have ended. The reading is made by
  `python3 research/efficient/meta/e48_now.py`.
- **23 November 2026: stopped.** The author stopped Experiment 48 at 17,193
  (s4003), 27,509 (s4002) and 18,301 (s4008) iterations and ruled that no
  experiment may take longer than a day. Its thesis reads the checks from
  55,000 on, which no run reached, so it is not judged. What the readout
  said until then: all three worlds beat their founders by iteration 5,000
  (scores 1.0, 0.87 and 1.0). The eight later checks against the brains of
  5,000 iterations before gave 0.50, 0.25, 0.87, 0.51, 0.63, 0.50, 0.38 and
  0.64, a mean of 0.53, each with a band that includes 0.5. The runs and
  their kept worlds stay on the disk; shorter studies now play from them
  ([Are mutants as fit as their parents?](are-mutants-as-fit-as-their-parents.md)).
- **22 November 2026, before any run.** A reading of the contest code found
  three faults, mended before Experiment 48 started
  ([Measuring evolution](measuring-evolution.md#how-our-view-changed)): a
  contest whose world died out counted as a win, the coins of every check
  shared four deals, and the panel's band was too narrow. The brain-copy
  tree could not hold more than 16,383 iterations and now can. One limit
  stays: s4002 mixes two brains at every birth, so in its contests a child
  counts for its parent's era but carries half a neighbour's brain, often of
  the other era. That pulls its scores towards 0.5. Its readout is the
  weakest of the three, and it is reported beside the other two as well as
  pooled with them.
- **22 November 2026.** From 9 November this page proposed three worlds of
  health's shortlist, played on from iteration 3,000. Since the review of
  11 November, worlds are chosen by the evolution rank, and a long run starts
  fresh rather than continuing a world of round 3. So the page now carries
  Experiment 48, the long run that plan asked for, with a readout built for
  it. The proposal of 9 November is cut to a paragraph; with its draft thesis
  it is in the notebook's history. The plan of 9 October and its thesis are
  kept as they were written.
- **9 November 2026.** From 9 October this page planned the run on B1, and
  from 14 October said it would be planned on B2. Since the author's
  decision of 7 November that only random worlds and candidates' worlds are
  played, it proposes a long run of three of round 3's candidates instead
  ([The long run, planned again](#the-plan-of-9-november-2026)).
  The plan of 9 October and its thesis are kept as they were written.
- **14 October 2026.** From 9 October, this page planned the run on B1,
  then the notebook's only baseline. A note added on 14 October said that if
  the run is made, it would be planned on B2. Contests between eras had
  shown that B1's brains learn nothing after their first 50 to 100
  iterations
  ([Does evolution keep going?](how-to-tell-a-world-that-keeps-evolving.md)).
  And B2 had been built, a baseline whose brains see
  ([Building B2: a world that cannot break](building-b2-and-the-search-for-a-healthy-rich-world.md#building-b2-a-world-that-cannot-break)).
- **24 October 2026.** From 9 October, this page said that the longest any
  world of the notebook had lived was 3,000 iterations. Its questions called
  a hundred thousand "thirty times longer than any world". That held until
  15 October 2026. That night the first of B2's worlds played on from
  Experiment 16 reached 10,000 iterations, and two of B1 followed as pilots
  ([Every simulation](every-simulation.md#the-pilot-batches)). By 17 October
  two worlds of Experiment 18 had lived 50,000
  ([Five mixed worlds, fifty thousand iterations](building-b2-and-the-search-for-a-healthy-rich-world.md#five-mixed-worlds-fifty-thousand-iterations)).
  This rewrite corrected the page; the thesis keeps the words of its day.
- **24 October 2026.** From 9 October, this page said that no world had
  been seen at rest. It read the Hurst exponent of 0.8 to 0.9 as a wander
  "at every scale that 3,000 iterations can show". Its reason for "twice"
  added that differences growing as that wander does (*H* ≈ 0.85) would
  grow about seven times over a tenfold lag. Both went too far. The exponent
  was measured over blocks of 10 to 500 iterations only. Over longer
  stretches, the spectrum of the same worlds' number of agents levels off,
  from periods of 800 iterations on. A world is pulled back to its level,
  as a page of the day before had found
  ([Power laws, real and apparent](b1-the-network-size-and-scaling.md#the-rhythm-of-the-wander)).
  And by the measure this page uses, a random walk has *H* = 1, so 0.8 to
  0.9 is a wander around a level. Its differences level off: about 1.1 times
  over a tenfold lag, not seven. The threshold of twice still lies between a
  world at rest (1) and a random walk (3.2), and the thesis keeps its words.
  This rewrite found both slips.
- **11 November 2026.** The plan of 9 October for B1 is obsolete, so this page
  now leads with the plan of 9 November on round 3's candidates and keeps the
  first plan as its thesis, word for word, and one paragraph. Its reasons,
  method, sentinel, costs and what had to be built are in the notebook's
  history (git show 9ec755d:book/pages/a-hundred-thousand-iterations.md).
- **12 November 2026.** The section Why "twice"?, which explained the
  threshold of Experiment 11's first test, is cut: block means 2,000 to 5,000
  iterations apart are about 3,500 apart, and 20,000 to 50,000 apart about
  35,000. Over that tenfold lag the differences grow 1 time for a world at rest,
  √10 ≈ 3.2 times for a random walk, and about 1.1 times for a wander like
  B1's, so twice lies between. It is in the notebook's history (git show
  c09615c:book/pages/a-hundred-thousand-iterations.md). The section Results,
  which said that none of the runs had been played, is cut too.
- **12 November 2026.** The table gave health's ranks (product, sum, worst) of
  an earlier order: 4, 19, 4 for seed 3080; 7, 28, 8 for seed 3008; and 27,
  41, 13 for seed 3026. The order of 9 November reads 4, 10, 4; 10, 20, 10;
  and 23, 36, 17 ([Which worlds are healthy?](which-worlds-are-healthy.md)).
  The time on the lab's workers is now given in worker-hours. On 9 November
  the external drive the three runs live on had 408 GB free.

<!-- turns -->
---

← [Did the brains get better? Round 3's eras against each other](round-3-eras-against-each-other.md) · [Round 3 of the random screen](../README.md#round-3-of-the-random-screen)

**Also about:** [Does evolution keep going?](../README.md#does-evolution-keep-going).

> [!info]- Pages that link here (11)
> [What this notebook is about](what-this-notebook-is-about.md) · [Where the search stands](where-the-search-stands.md) · [Did the brains get better? Round 3's eras against each other](round-3-eras-against-each-other.md) · [Brains replaced by their average](brains-replaced-by-their-average.md) · [Every era against three](every-era-against-three.md) · [Why does evolution level off?](why-does-evolution-level-off.md) · [Are mutants as fit as their parents?](are-mutants-as-fit-as-their-parents.md) · [Every simulation: what was run, and what was measured](every-simulation.md) · [B1: the network, size and scaling](b1-the-network-size-and-scaling.md) · [Building B2, and the search for a healthy, rich world](building-b2-and-the-search-for-a-healthy-rich-world.md) · [Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md)
<!-- /turns -->

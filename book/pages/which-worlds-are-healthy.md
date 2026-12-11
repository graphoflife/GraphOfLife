# Which worlds are healthy? Three orders

> [!question] Questions of this page
> - What could "healthy" mean for a world we hope will keep evolving?
> - How can measures in different units be put together into one order, and in how many ways?
> - Which worlds of round 3 are the healthiest, and which the least?

## In short

The author asked for the worlds drawn at random in order, from the most healthy
to the least, by a definition of health they can check. Health here is read
from six criteria: the author's five (decentralised, resilient, almost
three-dimensional, diverse, not too even) and a sixth the author added, few
[tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") culled. No criterion says yes or no. Each measure of a world is scored
by how many of round 3's 82 living worlds it does better than, so every
difference counts, and the criteria are put together in three ways, each an
order of its own: multiplied, added, or the worst of them. Resilience counts,
besides the cuts, the [agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") on [loops](measuring-networks.md#loops "A path through the network that comes back to where it started without using a connection twice.") per link, which is low both for a tree
and for a world crowded with links. Seven worlds are among the first 13 of all
three orders: [seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") 3042, first by the product, seeds 3018, 3080 and 3087,
seed 4002 played weakest first, and seed 4008 played both ways. Seed 3077
shows how much the way of putting them together matters: it is the 24th by
the sum, the 32nd by the product and the 65th by its worst criterion, as it
is folded into a small world. The worlds
shortlisted for [open-ended evolution](measuring-evolution.md#what-would-count-as-open-ended-evolution "Evolution that keeps producing new things without end, not only up to a plateau.") are drawn from the first 13 of each order. Every name
in the orders opens its world in the viewer, for the author to check.

From 11 November 2026 this health is frozen at the version of 9 November,
with one change at the author's word on 10 December (the culls of both
[cleanups](one-iteration.md#cleanup "The end of every phase: only the largest connected piece of the network lives on, and the tokens of the dead are shared out.") of an [iteration](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") count), and only filters ([the health filter](measuring-health.md#from-11-november-2026-health-as-a-filter)); worlds are ranked by evolution,
against null models, and no longer by these orders. The orders stay as the
record of how round 3's shortlist was chosen.

## Why an order, and not a verdict

The [criteria](rounds-1-and-2-of-the-screen.md#what-makes-a-world-interesting) of the screen say yes or no.
A world meets a line or it does not, and it is healthy when it meets them all.
That is clear, but it throws away most of what we measured: a world with 79%
of its agents in its [2-core](measuring-networks.md#core-trees-and-leaves "What is left of a network when agents with one connection or none are peeled away again and again: the agents on loops or between them.") fails the line of 80% just as a world with 20%
does, and a world far past a line counts the same as one just past it.

So the author asked for something else (7 November 2026): an **order** of the
worlds, from the most healthy to the least, made by a definition of health
they can check. They look at worlds near the top and near the bottom, in the
viewer, and say where the order is wrong. Then we change the definition, not
the order by hand, and look again. The first definition read each line as the
share of what it asks, up to the line. The author found that the lines still
made it a yes or no past them (9 November 2026), and asked for something
else: "a continuous scoring ... always the bigger the better and always
positive", put together "by adding scores, multiplying scores, or just by the
worst score". This page is that definition.

The orders hold the hundred worlds of round 3 of
[A screen of random worlds](a-screen-of-random-worlds.md), and only those:
Experiment 40's 84, drawn from the [settings](settings.md "One number or switch of a run's rules, fixed before it starts.") the author chose on 24 October
2026, and the eight draws of Experiments 41 and 42, each played twice, a token
at a time. Round 1 drew from an older list of settings, round 2 was never
played, and neither is in the orders (the author, 8 November 2026). A world's
seed says which world it is: 3001 to 3100 for Experiment 40, 4001 to 4008 for
the draws played a token at a time. Drawn worlds are judged against each other,
not against a baseline
([What a baseline is](b1-and-b2.md#what-a-baseline-is)).

## What healthy could mean

We want worlds in which evolution could go on for a very long time. We would
call such a world healthy if, beyond living,

1. **no one rules it:** no agent holds a large share of the links, or of the
   tokens;
2. **it holds together:** losing one agent or one link does not cut off a
   large part of it;
3. **it has room:** it is spread out like a space of a few [dimensions](measuring-space.md#three-ways-to-measure-a-networks-dimension "How fast the number of agents within a distance grows with the distance: as its square in a plane, its cube in space."), and not
   folded into a small world where everyone is a few steps from everyone;
4. **its agents differ:** in their tokens, their links, their ages, and in
   what they do in the same situation;
5. **it is not too even:** its tokens are not shared out more evenly than
   chance would share them;
6. **it loses leaves, not branches:** when agents are cut off from the rest,
   they are few and poor, not whole branches with all they hold.

These are the author's own criteria: decentralised, resilient, almost
three-dimensional, diverse and not too even, and the sixth, which the author
added on 8 November 2026.

## Every measure, a score from 0 to 1

Each criterion is read from a few measures, each averaged over a world's run
from iteration 100 to its end:

<!-- table healthorder/measures -->
| criterion | measure | better |
|---|---|---|
| decentralised | links of the best-linked agent, as a share of the others | less |
| decentralised | tokens of the richest agent, as a share of all tokens | less |
| resilient | share of the agents in the 2-core | more |
| resilient | most of the world one agent's loss cuts off | less |
| resilient | most of the world one link's loss cuts off | less |
| resilient | agents on loops per link: the share of the agents in the 2-core, over half the links an agent holds (a ring scores 1, a tree 0, a world of 28 links an agent 0.07) | more |
| almost 3-D | typical distance, over the random twin's | more |
| almost 3-D | dimension, by how balls grow | nearer three |
| diverse | same-position share: of two agents in the same situation, how often they act measurably differently | more |
| diverse | share of the agents holding the most common number of tokens | less |
| diverse | share of the 2-core's agents with its most common number of links | less |
| diverse | share of the agents of the most common age | less |
| diverse | share of the agents making the more common choice, to have a child or not | less |
| not too even | Gini of the tokens, over the Gini of tokens dealt out at random at the same mean holding | more |
| few tokens culled | share of all tokens culled in an iteration (both cleanups), with the agents cut off from the largest piece | less |
<!-- /table -->

The measures are in different units: a share of the agents, a number of
dimensions, a ratio of distances. To put them together, each is read the same
way: **a world's score in a measure is the share of the round's living worlds
it does better than.** The world with the smallest [hub](measuring-networks.md#stars-and-hubs "An agent joined to far more agents than most; a star is a world held together by a single hub.") of all scores 1 in the
hub; a world whose hub is smaller than 70% of the others' scores 0.7; the world
with the largest hub scores 1/82, the least any world scores. Worlds that tie
share their place. So every score is positive, a bigger one is always better,
and every difference counts, not only one past a line.

A criterion is the average of its measures' scores, taken as a geometric mean:
the measures multiplied, and the root taken. One poor measure then pulls a
criterion down more than one good measure lifts it, as it should: a world
where one agent is linked to nearly everyone is not decentralised, however
evenly its tokens are spread.

For *almost three-dimensional*, a world's dimension is better the nearer it is
to three, and as far off at two as at four and a half. Its width is better the
wider: the longer the typical path between two agents, against a random network
of the same size and links, the more the world is a space and the less a small
world.

### Not a tree, and not crowded with links

How many links should an agent have? Fewer is not simply better: with too few,
the network becomes a tree, which a single loss can cut. More is not simply
better either. Four worlds of round 3 hold 10 to 28 links an agent, and when
two of them were played again, the author saw at once that they were not
healthy. A measure that is low at both ends, with no number in it, is **agents
on loops per link**: the share of the agents in the 2-core, divided by half
the links an agent holds.

- A ring, where every agent is on a loop with the fewest links possible, two,
  scores 1.
- A tree has no loops and scores 0. So does a star, whose agents hang off one
  hub: seed 3020 scores 0.002.
- A world of 28 links an agent, every agent on a loop, scores 2/28 = 0.07:
  seed 3094.
- The [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") world of round 3 scores 0.40.

It is a measure of the resilient criterion, beside the two cuts: a thin tree
loses on it and on the cuts, a world crowded with links on it alone. Each
heavy [frame](runs-and-records.md#what-a-run-records "A whole world as a run records it after one phase: every agent, its tokens and connections.")'s 2-core is set against the links of its own iteration
(`lean` in `research/screen/health.py`; the author, 9 November 2026: "fewer is
not exactly better, because at some point it becomes a tree").

**What is left out.** Four of the author's measures are not scored, each for
its reason:

<!-- table healthorder/dropped -->
| left out | why |
|---|---|
| links | links per agent asked for a range, 3 to 12, and neither more nor fewer is simply better: agents on loops per link (`lean`) reads it against the loops the links make |
| max_tokens | the largest holding is the richest agent's share of all tokens, counted the other way round, so the two would cancel; its line kept out a world of paupers, which no living world is |
| genotypes_alike | a genotype is renewed by every mutation, so how many agents share one says how seldom brains mutate, not how differently agents act; the same-position share measures that |
| gini | drawn at B2's most even world, a baseline the screen no longer compares with; the Gini over a random deal's at the same mean holding reads the same thing against chance |
<!-- /table -->

**The price.** A score says how a world stands among round 3's worlds, not
against a fixed mark. A world that loses 2% of its tokens in an iteration scores
well here because most worlds of round 3 lose more; in a round of better worlds
it would score less. For an order of round 3, that is what is wanted. To
compare rounds, they are scored together.

## Few tokens culled

The author, on 8 November 2026: "Some simulations have huge parts culled all
the time. If everywhere a little bit is culled, like leaves, I think it is not
bad. But if every few iterations a whole branch, maybe 40% of the network, it
is quite bad." On 9 November, how to measure it: "the average percentage of
tokens culled ... only in the [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") phase." And on 10 December, after a world
without the game showed what that leaves out: "Yes update the health's cull
criterion." Since then both cleanups of an iteration count.

**What culled means.** The culled are the agents a cleanup removes because
they are no longer joined to the largest piece of the network, whatever they
hold (Cleanup). There are two cleanups in an iteration: one after
reproduction, one after the game.

**Why tokens.** A leaf, an agent cut off alone at the edge, is mostly poor,
while a whole branch holds its share of the world's riches. So the share of
all tokens culled counts a leaf for little and a branch for what it held,
with no line for what makes a piece big. The starved hold nothing, so the
tokens a cleanup shares out were the culled agents', once the tokens that
join its pool for other reasons are taken out: in round 3 that is the upkeep
of links paid into the [estate](measuring-lives.md#the-estate-of-the-dead "The tokens a dead agent leaves, and who gets them.") (`upkeep_to` = estate), which each
reproduction frame lists. The measure is the share of all the world's tokens
culled in an iteration, both cleanups added, averaged over the iterations
from 100 on. As an average an iteration, it does not depend on how long a
stretch is looked at.

<!-- figure healthorder/culls -->
![Leaves or branches: what the worlds lose in their culls](../figures/healthorder/culls.svg)

**Leaves or branches: what the worlds lose in their culls.** Each dot is a living world, averaged over the iterations from 100 to the end of its run, both cleanups of an iteration (after reproduction and after the game) added together. Across, the share of its agents an iteration culls (cuts off from the largest piece of the network and removes); up, the share of all the world's tokens those agents held. On the dashed diagonal the culled hold as much as the average agent does. Below it they hold less: leaves, poor agents cut off at the edge. On it and above, they are whole branches, with all they held. Agents that starved are not counted: they hold nothing.

> [!example]- How to make this figure
> **Runs.** every world of round 3 of the screen of random worlds (Experiments 40, 41 and 42: 100 worlds of 30,000 tokens, played for 3,000 iterations)
>
> **Data.** From each run's own statistics, `GraphOfLifeRuns/<run>/stats.jsonl` (both cleanups of an iteration: `orphaned`, `redistributed`, `nodes`, `starved`), and, where links' upkeep is paid into the estate, the upkeep paid in each reproduction phase (`decisions.upkeep` of its frame), read by `research/screen/health.py` into `research/screen/health.json`.
>
> 1. For every cleanup: the agents culled over the agents just before it (those left, the starved and the culled), and the tokens it shared out, less the upkeep paid into the estate, over all the world's tokens (the starved hold none, so the rest was the culled agents').
> 2. Add the two cleanups of each iteration, and average over the iterations from 100 to the end of the run.
>
> **To make it again:** `python3 book_figures.py healthorder`.
<!-- /figure -->

**What the worlds lose.** The median world culls 14% of all its tokens in an
iteration, and 16% of its agents. Seed 3094 culls 0.25% of its tokens an
iteration, seed 3042 7.3%, seed 3026 14%, and seed 3014 35%. Where little is
culled it is mostly poor agents: in seed 3016 the culled agents hold about
0.37 of an average agent's tokens, in seed 3090 0.47. Where much is culled,
the culled hold their share or more: 1.15 times an average agent's in seed
3087, 1.17 in seed 3062. Whole branches, then, are what the worlds that cull
most lose.

**Children born alone.** In the median world 31% of the tokens culled in an
iteration are culled after reproduction, and in 20 of the 82 worlds more
than half. Most of those are children: a child born without a link is cut
off from the start, and the cleanup removes it with its endowment at once.
Around iteration 2,000, seed 4006 has about 5,400 births an iteration and
culls about 2,400 agents after reproduction; counted in the game alone it culled 0.5% of its tokens,
in a whole iteration 16%, and it fell from place 2 to place 14. Seed 3090
culls 14.5% of its agents in an average reproduction phase, all as leaves,
and only 0.6% in a game; it fell from place 48 to 58.

**Mending is what spares a world.** Of Experiment 40's living worlds, those that
mend their dead (the setting *mend_on_death*: a dying agent's [neighbours](the-world.md#the-network "An agent joined to another by a connection.") are
joined up again, so that no death cuts the network apart) cull a median of 6%
of their tokens in an iteration, those that do not, 21% (a [false discovery
rate](statistics.md#testing-many-settings-at-once "Among many tests at once, how often a result as strong as this one would be a false alarm (the rule of Benjamini and Hochberg).") of 0.005; How the drawn settings shape a world).

## Three ways to put the criteria together

A world has six criteria, each a score from 0 to 1. They can be put together in
three ways, and each makes an order of its own:

- **multiplied:** a strong criterion makes up for a weak one, but only in
  part. A world needs to be fair in all six;
- **added:** a strong criterion makes up for a weak one in full. A world
  excellent in five can be poor in the sixth;
- **the worst:** nothing makes up for a weak criterion. A world is as healthy
  as its weakest criterion, as a body is as healthy as its sickest organ.

So that the three can be read side by side, each is shown on the criteria's
own scale, from 0 to 1, without changing its order: the product as the six
criteria's geometric average (the sixth root of their product), the sum as
their average, and the worst as it is.

**An example.** The world of seed 3077 lived through its 3,000 iterations with
a median of about 8,000 agents. It holds together better than nearly every
world: no single agent's loss cuts off more than 0.13% of it, and 94% of its
agents sit in the 2-core. But it spends 8.2 links an agent on that, and its
agents on loops per link, 0.23, is among the lowest (resilient: 0.54). It culls less than most, 8.8% of its
tokens in an iteration (0.61). Its agents act differently, and no agent rules it
(diverse 0.69, decentralised 0.70). But it is folded: its typical distance is
only 1.07 times its [random twin](measuring-space.md#the-random-twin-is-a-world-a-space "A network with the same agents and as many links each, wired at random: what a world would be if it were no space at all.")'s, and its dimension, 5.2, is far from three.
Its width beats only 10% of the worlds, its dimension 6%, and its criterion
*almost three-dimensional* scores 0.08. Added up, its six criteria make it
the **24th** of the 82 worlds (an average of 0.54). Multiplied, its folding
costs it more: the **32nd** (0.45). By its worst criterion, it is the **65th**
(0.08).

The first 13 of each order:

<!-- table healthorder/first -->
| place | by the product | by the sum | by the worst criterion |
|---|---|---|---|
| 1 | [s3042](run:B1-30000-b82ad0-s3042) | [s3042](run:B1-30000-b82ad0-s3042) | [s3024](run:B1-30000-f05874-s3024) |
| 2 | [s3018](run:B1-30000-af1e28-s3018) | [s4002 w](run:B1-30000-5379e2-s4002) | [s3042](run:B1-30000-b82ad0-s3042) |
| 3 | [s4002 w](run:B1-30000-5379e2-s4002) | [s4008 w](run:B1-30000-1cfaa4-s4008) | [s3018](run:B1-30000-af1e28-s3018) |
| 4 | [s4008 w](run:B1-30000-1cfaa4-s4008) | [s3087](run:B1-30000-363694-s3087) | [s3023](run:B1-30000-b0f6e3-s3023) |
| 5 | [s3080](run:B1-30000-625bc7-s3080) | [s3018](run:B1-30000-af1e28-s3018) | [s3080](run:B1-30000-625bc7-s3080) |
| 6 | [s3087](run:B1-30000-363694-s3087) | [s3058](run:B1-30000-4108dd-s3058) | [s3057](run:B1-30000-38aee9-s3057) |
| 7 | [s4008 s](run:B1-30000-645972-s4008) | [s3080](run:B1-30000-625bc7-s3080) | [s4008 w](run:B1-30000-1cfaa4-s4008) |
| 8 | [s3057](run:B1-30000-38aee9-s3057) | [s4008 s](run:B1-30000-645972-s4008) | [s3022](run:B1-30000-298337-s3022) |
| 9 | [s3022](run:B1-30000-298337-s3022) | [s3064](run:B1-30000-a6a7ec-s3064) | [s3087](run:B1-30000-363694-s3087) |
| 10 | [s3023](run:B1-30000-b0f6e3-s3023) | [s3051](run:B1-30000-b5a76a-s3051) | [s3005](run:B1-30000-c18a1f-s3005) |
| 11 | [s3008](run:B1-30000-e19f2d-s3008) | [s3054](run:B1-30000-d9254e-s3054) | [s4002 w](run:B1-30000-5379e2-s4002) |
| 12 | [s3024](run:B1-30000-f05874-s3024) | [s4006 s](run:B1-30000-8526cf-s4006) | [s4008 s](run:B1-30000-645972-s4008) |
| 13 | [s3054](run:B1-30000-d9254e-s3054) | [s3016](run:B1-30000-b23381-s3016) | [s3093](run:B1-30000-26a341-s3093) |
<!-- /table -->

The three orders agree only in part. The order by the product and the order
by the sum have a [rank correlation](statistics.md#rank-correlation "How alike two orders are: the correlation of the ranks, 1 when the orders agree and 0 when one says nothing of the other.") of 0.89, the product and the worst 0.85,
the sum and the worst only 0.59. Seven worlds are among the first 13 of all
three: seeds 3042, 3018, 3080, 3087, 4002 played weakest first, and 4008
played both ways. The
worlds shortlisted for open-ended evolution are those among the first 13 of any
of the three orders that the funnel's rules do not rule out: 20 worlds
([The shortlist](candidates-for-open-ended-evolution.md#the-shortlist)).

## The orders

<!-- figure healthorder/order -->
![The living worlds, healthiest first](../figures/healthorder/order.svg)

**The living worlds, healthiest first.** Each of the 82 worlds that lived to the end of its run is a row, in the order of its health by the product of its six criteria; each criterion is a column, coloured by the world's score in it, from dark (worse than nearly every world) to bright yellow (better than every other). A world named "w" or "s" is one of the eight draws played a token at a time, weakest first or strongest first. The 18 worlds that died are not shown: they come last in every order.

> [!example]- How to make this figure
> **Runs.** As for the figure *Leaves or branches: what the worlds lose in their culls* above.
>
> **Data.** From the screen's readings of every world, `GraphOfLifeRuns/.pilots/screen/worlds/<run>.json` (research/screen/measures.py: every iteration's statistics, every 25th iteration's frame, every kept world), and each run's own statistics for its culls, scored by `research/screen/health.py` into `research/screen/health.json`.
>
> 1. Average every measure of a world over iterations 100 to the end of its run (the judge's averages, `research/screen/measures.py`).
> 2. Score each measure by the share of the living worlds the world does better than (`shares` in `health.py`): the best 1, the worst 1/82, ties sharing their place.
> 3. Each criterion: the geometric mean of its measures' scores. Health: the six criteria multiplied (as their geometric average), added (as their average), or the worst of them.
> 4. Rank the living worlds by the product, ties by their weakest criterion.
>
> **To make it again:** `python3 book_figures.py healthorder`.
<!-- /figure -->

In the heat map each row is a living world, the healthiest by the product at
the top, and each column a criterion, bright where the world does better than
most. The table gives each world's health in the three orders, sorted by the
product; click a column's head to sort it by the sum or the worst. In it, a
world named with a "w" or an "s" is one of the eight draws played a token at
a time, weakest first or strongest first. Each world's name opens it in the
viewer, on a computer that holds the runs.

<!-- table healthorder/order -->
| rank by the product | world | round | by the product | by the sum | by the worst | rank by the sum | rank by the worst | agents | weakest criterion |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [s3042](run:B1-30000-b82ad0-s3042) | round 3 | 0.618 | 0.636 | 0.427 | 1 | 2 | 11,458 | not too even (0.43) |
| 2 | [s3018](run:B1-30000-af1e28-s3018) | round 3 | 0.567 | 0.576 | 0.390 | 5 | 3 | 2,930 | not too even (0.39) |
| 3 | [s4002 w](run:B1-30000-5379e2-s4002) | round 3, weakest first | 0.566 | 0.588 | 0.293 | 2 | 11 | 5,258 | few tokens culled (0.29) |
| 4 | [s4008 w](run:B1-30000-1cfaa4-s4008) | round 3, weakest first | 0.555 | 0.588 | 0.329 | 3 | 7 | 5,205 | few tokens culled (0.33) |
| 5 | [s3080](run:B1-30000-625bc7-s3080) | round 3 | 0.554 | 0.573 | 0.376 | 7 | 5 | 2,002 | decentralised (0.38) |
| 6 | [s3087](run:B1-30000-363694-s3087) | round 3 | 0.545 | 0.584 | 0.305 | 4 | 9 | 10,456 | few tokens culled (0.30) |
| 7 | [s4008 s](run:B1-30000-645972-s4008) | round 3, strongest first | 0.545 | 0.572 | 0.280 | 8 | 12 | 5,380 | few tokens culled (0.28) |
| 8 | [s3057](run:B1-30000-38aee9-s3057) | round 3 | 0.541 | 0.560 | 0.366 | 16 | 6 | 5,038 | few tokens culled (0.37) |
| 9 | [s3022](run:B1-30000-298337-s3022) | round 3 | 0.537 | 0.559 | 0.310 | 17 | 8 | 5,443 | decentralised (0.31) |
| 10 | [s3023](run:B1-30000-b0f6e3-s3023) | round 3 | 0.536 | 0.553 | 0.376 | 19 | 4 | 1,609 | decentralised (0.38) |
| 11 | [s3008](run:B1-30000-e19f2d-s3008) | round 3 | 0.527 | 0.550 | 0.269 | 22 | 14 | 2,113 | decentralised (0.27) |
| 12 | [s3024](run:B1-30000-f05874-s3024) | round 3 | 0.527 | 0.529 | 0.456 | 31 | 1 | 4,580 | resilient (0.46) |
| 13 | [s3054](run:B1-30000-d9254e-s3054) | round 3 | 0.519 | 0.567 | 0.241 | 11 | 19 | 3,323 | decentralised (0.24) |
| 14 | [s4006 s](run:B1-30000-8526cf-s4006) | round 3, strongest first | 0.517 | 0.566 | 0.268 | 12 | 15 | 7,166 | not too even (0.27) |
| 15 | [s3064](run:B1-30000-a6a7ec-s3064) | round 3 | 0.516 | 0.568 | 0.174 | 9 | 32 | 5,346 | almost 3-D (0.17) |
| 16 | [s3051](run:B1-30000-b5a76a-s3051) | round 3 | 0.513 | 0.567 | 0.198 | 10 | 26 | 976 | decentralised (0.20) |
| 17 | [s3006](run:B1-30000-023c0a-s3006) | round 3 | 0.511 | 0.553 | 0.207 | 20 | 23 | 6,907 | not too even (0.21) |
| 18 | [s3026](run:B1-30000-d6955f-s3026) | round 3 | 0.495 | 0.529 | 0.243 | 32 | 18 | 1,957 | diverse (0.24) |
| 19 | [s4003 w](run:B1-30000-9efb1d-s4003) | round 3, weakest first | 0.490 | 0.551 | 0.183 | 21 | 30 | 10,306 | few tokens culled (0.18) |
| 20 | [s3005](run:B1-30000-c18a1f-s3005) | round 3 | 0.490 | 0.521 | 0.293 | 34 | 10 | 4,119 | resilient (0.29) |
| 21 | [s3004](run:B1-30000-7d5208-s3004) | round 3 | 0.488 | 0.543 | 0.234 | 25 | 20 | 1,612 | decentralised (0.23) |
| 22 | [s3019](run:B1-30000-b1209a-s3019) | round 3 | 0.485 | 0.520 | 0.258 | 35 | 16 | 3,040 | almost 3-D (0.26) |
| 23 | [s3058](run:B1-30000-4108dd-s3058) | round 3 | 0.484 | 0.574 | 0.109 | 6 | 53 | 1,197 | decentralised (0.11) |
| 24 | [s4002 s](run:B1-30000-192733-s4002) | round 3, strongest first | 0.484 | 0.540 | 0.146 | 26 | 40 | 5,624 | few tokens culled (0.15) |
| 25 | [s3047](run:B1-30000-10c9f1-s3047) | round 3 | 0.479 | 0.544 | 0.154 | 23 | 38 | 3,638 | decentralised (0.15) |
| 26 | [s4003 s](run:B1-30000-fffc7d-s4003) | round 3, strongest first | 0.478 | 0.535 | 0.171 | 27 | 34 | 8,936 | few tokens culled (0.17) |
| 27 | [s3045](run:B1-30000-f6d23f-s3045) | round 3 | 0.476 | 0.561 | 0.200 | 14 | 25 | 1,401 | almost 3-D (0.20) |
| 28 | [s3093](run:B1-30000-26a341-s3093) | round 3 | 0.461 | 0.501 | 0.271 | 40 | 13 | 3,432 | resilient (0.27) |
| 29 | [s3092](run:B1-30000-7fc03f-s3092) | round 3 | 0.456 | 0.523 | 0.179 | 33 | 31 | 6,314 | almost 3-D (0.18) |
| 30 | [s3049](run:B1-30000-c51eb8-s3049) | round 3 | 0.451 | 0.530 | 0.124 | 30 | 48 | 5,213 | almost 3-D (0.12) |
| 31 | [s3021](run:B1-30000-4aff7d-s3021) | round 3 | 0.449 | 0.516 | 0.137 | 36 | 45 | 1,648 | decentralised (0.14) |
| 32 | [s3077](run:B1-30000-d6eabf-s3077) | round 3 | 0.446 | 0.543 | 0.077 | 24 | 65 | 7,999 | almost 3-D (0.08) |
| 33 | [s3016](run:B1-30000-b23381-s3016) | round 3 | 0.437 | 0.564 | 0.094 | 13 | 56 | 1,192 | decentralised (0.09) |
| 34 | [s3067](run:B1-30000-4bee8e-s3067) | round 3 | 0.426 | 0.557 | 0.069 | 18 | 68 | 15,925 | diverse (0.07) |
| 35 | [s3013](run:B1-30000-7f7cd5-s3013) | round 3 | 0.420 | 0.464 | 0.232 | 49 | 21 | 11,011 | few tokens culled (0.23) |
| 36 | [s3062](run:B1-30000-def151-s3062) | round 3 | 0.420 | 0.505 | 0.146 | 39 | 42 | 2,364 | decentralised (0.15) |
| 37 | [s3032](run:B1-30000-22865f-s3032) | round 3 | 0.420 | 0.456 | 0.159 | 52 | 35 | 7,294 | not too even (0.16) |
| 38 | [s3055](run:B1-30000-cca771-s3055) | round 3 | 0.420 | 0.447 | 0.195 | 56 | 27 | 2,552 | few tokens culled (0.20) |
| 39 | [s3078](run:B1-30000-dd27b6-s3078) | round 3 | 0.412 | 0.471 | 0.151 | 46 | 39 | 1,646 | decentralised (0.15) |
| 40 | [s3070](run:B1-30000-a4d3a0-s3070) | round 3 | 0.412 | 0.450 | 0.190 | 55 | 28 | 8,160 | resilient (0.19) |
| 41 | [s3046](run:B1-30000-27bd64-s3046) | round 3 | 0.410 | 0.444 | 0.171 | 58 | 33 | 2,492 | not too even (0.17) |
| 42 | [s3056](run:B1-30000-43985b-s3056) | round 3 | 0.406 | 0.443 | 0.248 | 59 | 17 | 3,560 | diverse (0.25) |
| 43 | [s3065](run:B1-30000-ba3afe-s3065) | round 3 | 0.403 | 0.482 | 0.132 | 42 | 47 | 2,122 | almost 3-D (0.13) |
| 44 | [s3043](run:B1-30000-02ed17-s3043) | round 3 | 0.401 | 0.457 | 0.214 | 50 | 22 | 2,515 | almost 3-D (0.21) |
| 45 | [s3059](run:B1-30000-2ec87a-s3059) | round 3 | 0.401 | 0.480 | 0.122 | 43 | 50 | 4,240 | not too even (0.12) |
| 46 | [s3041](run:B1-30000-965f1e-s3041) | round 3 | 0.400 | 0.475 | 0.136 | 44 | 46 | 4,434 | resilient (0.14) |
| 47 | [s3082](run:B1-30000-1141ea-s3082) | round 3 | 0.400 | 0.430 | 0.157 | 63 | 37 | 3,294 | resilient (0.16) |
| 48 | [s3084](run:B1-30000-ad76aa-s3084) | round 3 | 0.396 | 0.560 | 0.085 | 15 | 61 | 1,424 | almost 3-D (0.09) |
| 49 | [s3001](run:B1-30000-68cda7-s3001) | round 3 | 0.392 | 0.484 | 0.146 | 41 | 41 | 17,728 | not too even (0.15) |
| 50 | [s3071](run:B1-30000-605c0d-s3071) | round 3 | 0.383 | 0.457 | 0.119 | 51 | 51 | 6,215 | decentralised (0.12) |
| 51 | [s3083](run:B1-30000-0d7e0c-s3083) | round 3 | 0.380 | 0.454 | 0.090 | 53 | 58 | 4,148 | resilient (0.09) |
| 52 | [s3012](run:B1-30000-02fa53-s3012) | round 3 | 0.378 | 0.435 | 0.186 | 62 | 29 | 2,522 | almost 3-D (0.19) |
| 53 | [s3061](run:B1-30000-00e3c8-s3061) | round 3 | 0.376 | 0.438 | 0.110 | 60 | 52 | 3,193 | few tokens culled (0.11) |
| 54 | [s3050](run:B1-30000-ebe08c-s3050) | round 3 | 0.373 | 0.466 | 0.065 | 47 | 69 | 2,980 | decentralised (0.06) |
| 55 | [s4005 s](run:B1-30000-6f6c09-s4005) | round 3, strongest first | 0.371 | 0.437 | 0.085 | 61 | 60 | 3,930 | not too even (0.09) |
| 56 | [s3030](run:B1-30000-90fc91-s3030) | round 3 | 0.358 | 0.515 | 0.042 | 37 | 74 | 20,395 | almost 3-D (0.04) |
| 57 | [s3098](run:B1-30000-794ae8-s3098) | round 3 | 0.358 | 0.412 | 0.123 | 65 | 49 | 4,796 | resilient (0.12) |
| 58 | [s3090](run:B1-30000-05ba40-s3090) | round 3 | 0.354 | 0.452 | 0.082 | 54 | 63 | 1,537 | almost 3-D (0.08) |
| 59 | [s3033](run:B1-30000-631e49-s3033) | round 3 | 0.353 | 0.534 | 0.042 | 28 | 75 | 1,792 | decentralised (0.04) |
| 60 | [s3007](run:B1-30000-8119cd-s3007) | round 3 | 0.351 | 0.420 | 0.143 | 64 | 43 | 2,768 | decentralised (0.14) |
| 61 | [s3095](run:B1-30000-3e5856-s3095) | round 3 | 0.343 | 0.531 | 0.073 | 29 | 66 | 3,517 | almost 3-D (0.07) |
| 62 | [s3091](run:B1-30000-42d88d-s3091) | round 3 | 0.341 | 0.400 | 0.085 | 67 | 59 | 2,288 | few tokens culled (0.09) |
| 63 | [s3063](run:B1-30000-924e70-s3063) | round 3 | 0.336 | 0.465 | 0.098 | 48 | 55 | 14,998 | not too even (0.10) |
| 64 | [s3052](run:B1-30000-0d058a-s3052) | round 3 | 0.334 | 0.364 | 0.158 | 69 | 36 | 7,558 | decentralised (0.16) |
| 65 | [s3014](run:B1-30000-7d129f-s3014) | round 3 | 0.331 | 0.446 | 0.073 | 57 | 67 | 11,026 | few tokens culled (0.07) |
| 66 | [s3099](run:B1-30000-1ab8a0-s3099) | round 3 | 0.328 | 0.403 | 0.138 | 66 | 44 | 21,743 | diverse (0.14) |
| 67 | [s3028](run:B1-30000-2eef58-s3028) | round 3 | 0.322 | 0.355 | 0.207 | 71 | 24 | 5,865 | few tokens culled (0.21) |
| 68 | [s3094](run:B1-30000-4ac946-s3094) | round 3 | 0.318 | 0.474 | 0.030 | 45 | 77 | 11,200 | almost 3-D (0.03) |
| 69 | [s3066](run:B1-30000-dfd51b-s3066) | round 3 | 0.316 | 0.508 | 0.017 | 38 | 79 | 10,027 | almost 3-D (0.02) |
| 70 | [s3072](run:B1-30000-f05562-s3072) | round 3 | 0.274 | 0.312 | 0.103 | 76 | 54 | 20,226 | diverse (0.10) |
| 71 | [s4004 w](run:B1-30000-17ac6e-s4004) | round 3, weakest first | 0.272 | 0.318 | 0.061 | 74 | 70 | 1,101 | few tokens culled (0.06) |
| 72 | [s4007 s](run:B1-30000-a8a2d2-s4007) | round 3, strongest first | 0.258 | 0.363 | 0.049 | 70 | 73 | 6,827 | not too even (0.05) |
| 73 | [s3037](run:B1-30000-845393-s3037) | round 3 | 0.242 | 0.343 | 0.080 | 72 | 64 | 10,156 | resilient (0.08) |
| 74 | [s3040](run:B1-30000-36d076-s3040) | round 3 | 0.241 | 0.281 | 0.084 | 80 | 62 | 4,090 | decentralised (0.08) |
| 75 | [s4007 w](run:B1-30000-04d3eb-s4007) | round 3, weakest first | 0.233 | 0.376 | 0.024 | 68 | 78 | 6,536 | not too even (0.02) |
| 76 | [s3038](run:B1-30000-1ad8a9-s3038) | round 3 | 0.218 | 0.308 | 0.093 | 77 | 57 | 6,400 | resilient (0.09) |
| 77 | [s3044](run:B1-30000-63827e-s3044) | round 3 | 0.203 | 0.342 | 0.037 | 73 | 76 | 3,543 | not too even (0.04) |
| 78 | [s4004 s](run:B1-30000-2bac4d-s4004) | round 3, strongest first | 0.200 | 0.300 | 0.012 | 78 | 80 | 1,244 | few tokens culled (0.01) |
| 79 | [s3085](run:B1-30000-801b34-s3085) | round 3 | 0.194 | 0.299 | 0.049 | 79 | 72 | 4,259 | few tokens culled (0.05) |
| 80 | [s3089](run:B1-30000-77ad6a-s3089) | round 3 | 0.129 | 0.155 | 0.061 | 82 | 71 | 5,620 | not too even (0.06) |
| 81 | [s3076](run:B1-30000-66c764-s3076) | round 3 | 0.121 | 0.278 | 0.012 | 81 | 82 | 4,636 | not too even (0.01) |
| 82 | [s3020](run:B1-30000-511930-s3020) | round 3 | 0.103 | 0.318 | 0.012 | 75 | 81 | 9,388 | decentralised (0.01) |
<!-- /table -->

The 18 worlds that died are listed, with when each died, in
[What round 3 found](a-screen-of-random-worlds.md#what-round-3-found).

## What the orders show

**The first by the product is seed 3042.** It is among the best in being
decentralised (0.90), holds together well (resilient 0.68), and is no worse
than middling in anything: its weakest criterion, *not too even*, scores
0.43. It mends its
dead, plays the lottery, searches for partners by jumps, mixes [brains](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") at birth,
allows gifts and keeps a link only while it is paid for or used.

**The worst criterion differs from world to world.** It is *decentralised*
in 20 worlds, *few tokens culled* in 17, *almost three-dimensional* in 15,
*not too even* in 15, *resilient* in 10, and *diverse* in 5.

**The shortlisted worlds mostly mend their dead.** Of the 20, 14 mend their
dead, against 44 of the 82 living worlds; 12 play the lottery, 12 allow gifts
and 10 put a token in every link.

**Seed 3092 meets every one of the author's lines, and stands near the middle.**
Its hub (2.7% of the others) and its richest agent (2.0% of the tokens) are
under the lines, but larger than in three worlds of four: decentralised 0.24.
Its width beats 22% of the worlds and its dimension, 4.3, only 15%: almost
three-dimensional 0.18. It is the 29th by the product, the 33rd by the sum and
the 31st by its worst criterion.

**At the bottom are the stars and the worlds too even.** The last by the
product is seed 3020, where one agent is linked to 99.5% of the others, and
before it seeds 3076, whose tokens are the most evenly spread of the round,
and 3089, where one agent is linked to 31%. Before them come seeds 3085, 4004
played strongest first, 3044, 3038 and 4007 played weakest first. Most of them
spread their tokens evenly too, and with seed 3076 they cull 27% to 38% of
all their tokens in every iteration, a whole branch at a time.

## Healthier or sicker with time?

<!-- figure healthorder/halves -->
![Healthier or sicker with time?](../figures/healthorder/halves.svg)

**Healthier or sicker with time?** Each dot is a living world: its health by the product, scored over the first half of its run (iterations 100 to the middle) and over the second (the middle to the end), every half against every half of every world. Above the dashed diagonal a world grew healthier; below it, sicker.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *The living worlds, healthiest first* above.
>
> 1. Average every measure of each half of every living world's run.
> 2. Score all the halves together, as the whole runs are scored.
>
> **To make it again:** `python3 book_figures.py healthorder`.
<!-- /figure -->

Health does not drift over a run. Scored by the product, every half of every
run against every other, 18 worlds grew healthier from the first half of their
run to the second by more than 0.02, 22 grew sicker, and 42 stayed as they
were; the median change is nil.

## Every measure against the worlds

<!-- figure healthorder/measures -->
![Every measure, against the living worlds](../figures/healthorder/measures.svg)

**Every measure, against the living worlds.** One chart a measure: each dot is a living world's average of it, from iteration 100 to the end of its run; the short bar is the median. The title says which criterion the measure belongs to and which way is better. A world's score in a measure is the share of the other worlds it does better than, so only the order of the dots counts. The dots are spread sideways only so that they do not hide each other.

> [!example]- How to make this figure
> **Runs and data.** As for the figure *The living worlds, healthiest first* above.
>
> 1. Read each living world's averages from `health.json`.
> 2. One dot per world and measure.
>
> **To make it again:** `python3 book_figures.py healthorder`.
<!-- /figure -->

## The half-cut exponent

On 24 October 2026 the author asked for two numbers of health and chose to see
them on every world of round 3 first
([Two numbers reported, not judged](measuring-health.md#two-numbers-reported-not-judged)).
The [same-position share](measuring-health.md#the-same-position-share),
for very different behaviours living side by side, is one of the measures of
*diverse*. The [half-cut exponent](measuring-health.md#the-half-cut-exponent),
for a world that on the largest scale looks like a space, is not one of the
measures of *almost three-dimensional*. Halving a body of *d* dimensions cuts
*N*^((*d* − 1)/*d*) of its links, so 1/2 is a plane's and 2/3 three
dimensions'. But a network as sparse as our worlds halves more cheaply than a
lattice, by how sparse it is as much as by its dimension. Random networks of
known shape show it, each of 4,000 agents put at random in a square or a cube
and joined to those nearest:

<!-- table healthorder/calibration -->
| random network in | links an agent | agents in its largest piece | links cut to halve it | half-cut exponent | a lattice's |
|---|---|---|---|---|---|
| a plane | 2.9 | 92 | 5 | 0.36 | 0.50 |
| a plane | 4.8 | 3,622 | 23 | 0.38 | 0.50 |
| a plane | 7.7 | 3,986 | 68 | 0.51 | 0.50 |
| a cube | 2.9 | 1,785 | 9 | 0.29 | 0.67 |
| a cube | 4.7 | 3,833 | 105 | 0.56 | 0.67 |
| a cube | 7.4 | 3,991 | 251 | 0.67 | 0.67 |
<!-- /table -->

At about five links an agent, a random network in a cube reads 0.56 and one in
a plane 0.38; only at about eight links do they reach a lattice's values. At
three links both nearly fall apart. Round 3's living worlds have a median of
3.6 links an agent, and their exponents follow their links (a [correlation](statistics.md#two-numbers-together-correlation-a-fitted-line-and-logarithmic-axes "Whether two quantities go up and down together, from −1 to 1.") of
0.67) and their dimension by balls (0.91). So the exponent would score a world
for being dense as much as for having room. The fair test compares each world
with a random network of its own size and density in a cube: a world as hard
to halve as that twin is three-dimensional on the largest scale. That is a step
for the author to approve
([For the author to check](#for-the-author-to-check)).

## For the author to check

The orders are a proposal, and the author corrects them. The quickest way:
1. Open the first worlds of each order and the living worlds at the bottom in
   the viewer (each name in the table opens its world), and look at them late
   in their run.
2. Note the worlds that are out of place: one you would call healthy that
   sits low, or a sick world that sits high.
3. The table says, for every world, how it scores in each criterion and which
   is its weakest. So a world out of place points at a measure to change, or
   at a criterion that counts for too much or too little.

Two questions the orders cannot answer by themselves:
- **Should a world be scored against round 3, or against fixed marks?** Here a
  score is the share of the round's worlds a world beats. Fixed marks would
  keep a world's score when other rounds are added, but they need a mark for
  every measure, which is what the lines were.
- **Should the half-cut exponent be read against a twin in space?** Each world
  would be compared with a random network of its own size and density in a
  cube. That takes a few minutes of computing a world, and needs no world
  played again.

## What we learned

- **Measures in different units can be put together** by scoring each as the
  share of the worlds a world beats; then every difference counts, and the
  criteria can be added, multiplied or compared.
- **How the criteria are put together matters as much as the criteria.**
  Added, multiplied and the worst make three orders that agree only in part:
  a world can be the 6th by the sum and the 53rd by its worst criterion
  (seed 3058).
- **Too many links is as unhealthy as too few.** Agents on loops per link is
  low for a tree and for a world crowded with links; counted in resilience, it
  sends the four worlds of 10 to 28 links an agent down the orders.
- **Seven worlds are among the first of all three orders,** seeds 3042,
  3018, 3080, 3087, 4002 played weakest first, and 4008 played both ways.
- **The share of tokens culled tells leaves from branches** without a line for
  what makes a piece big: the worlds that cull little lose poor agents, those
  that cull much lose their share of the riches.
- **Mending the dead spares a world its culls,** and 14 of the 20
  shortlisted worlds mend.
- **Health does not drift** over a run.

## Where to go next

- [How the drawn settings shape a world](how-the-drawn-settings-shape-a-world.md):
  which settings make a world healthy, and which kill it.
- [Candidates for open-ended evolution](candidates-for-open-ended-evolution.md):
  the same worlds read for what evolution needs: heredity, selection and
  change.
- [What makes a world interesting](rounds-1-and-2-of-the-screen.md#what-makes-a-world-interesting): the
  author's criteria and lines this order starts from.
- [A screen of random worlds](a-screen-of-random-worlds.md): how the worlds
  were drawn, and what became of them.

## How this was made

The worlds are the runs of Experiments 40, 41 and 42, listed with every
setting on the page [A screen of random worlds](a-screen-of-random-worlds.md).
Nothing is played again: every number is read from what the worlds recorded,
by the screen's judge (`research/screen/measures.py`), and kept, one file a
world, in `GraphOfLifeRuns/.pilots/screen/worlds/`; the culls come from each
run's own statistics. The averages run from iteration 100 to the end of each
run, 3,000 iterations.

`research/screen/health.py` turns the averages into the orders: `MEASURES`
holds each criterion's measures and which way is better, `DROPPED` the measures
left out with their reasons, `shares` scores a measure by the share of the
worlds a world beats, and `score` makes the criteria and the three orders.
`python3 research/screen/health.py E41 E42 E40` writes
`research/screen/health.json`; with `--read 3` it first makes, on three
processes, any reading a world still lacks. The figures and tables of this
page are drawn from that file by `python3 book_figures.py healthorder`.

An earlier version of the sixth criterion counted the pieces culled at once,
read again from every phase of every world's frames, and a piece was big past
a quarter of the network. It is in the notebook's history
(`research/screen/culls.py`, at commit a9621d7); the share of tokens culled
replaced it as simpler, read straight from what each run recorded.

## How our view changed

- **10 December 2026: culls of both phases.** At the author's word the
  sixth criterion counts the culls of both cleanups of an iteration, less
  the upkeep paid into the estate, where it counted the game's alone. Every
  world of round 3 was scored again. The order by the product barely moves
  (rank correlation 0.97); ten worlds move ten places or more, most of them
  worlds whose children are born without a link and culled at once, such as
  seed 4006 (place 2 to 14). The first ten are now seeds 3042, 3018, 4002,
  4008, 3080, 3087, 4008 again (played the other way), 3057, 3022 and 3023.
  Seven worlds, not five, are now among the first 13 of all three orders;
  seeds 4006 and 3057 left that set. The shortlist has 20 worlds, not 21
  (seeds 3006, 3019, 3045 and 4004 played weakest first left it; 4008
  played strongest first, 3016 and 3051 joined). The evolution rank, which
  uses health only as a filter, does not change.

- **9 November 2026, later.** Health came to count links again, as agents on
  loops per link in the resilient criterion, after two of the worlds the
  shortlist sent to Experiment 43 grew 10 to 32 links an agent (the author:
  "fewer is not exactly better, because at some point it becomes a tree"). The
  dense worlds fell down the order by the sum: seed 3094 from the 14th to the
  43rd, 3030 from the 13th to the 40th, 3095 from the 6th to the 34th, 3066
  from the 7th to the 39th, 3084 from the 2nd to the 14th. The orders changed
  little otherwise (rank correlations of 0.97, 0.93 and 0.98 with what they
  were), and agree more with each other. The shortlist went from 24 worlds to
  21.
- **11 November 2026.** Health is frozen at the version of 9 November, this
  page's, and used only as a filter from this day: worlds that are dead, a
  star, uniform or frozen are left out, and worlds are ranked by evolution. The
  orders are kept as they were.

<!-- turns -->
---

← [Round 4: an open round of random worlds](round-4-an-open-round.md) · [Round 3 of the random screen](../README.md#round-3-of-the-random-screen) · [How the drawn settings shape a world](how-the-drawn-settings-shape-a-world.md) →

**Also about:** [Methods and statistics](../README.md#methods-and-statistics).

> [!info]- Pages that link here (14)
> [A screen of random worlds](a-screen-of-random-worlds.md) · [How the drawn settings shape a world](how-the-drawn-settings-shape-a-world.md) · [Candidates for open-ended evolution](candidates-for-open-ended-evolution.md) · [Did evolution happen? Fourteen ways to find out](did-evolution-happen.md) · [A hundred thousand iterations](a-hundred-thousand-iterations.md) · [What keeps wealth spread?](what-keeps-wealth-spread.md) · [Particles: patterns that outlast what carries them](particles.md) · [Brains replaced by their average](brains-replaced-by-their-average.md) · [How big should a brain be?](how-big-should-a-brain-be.md) · [A source and a sink](a-source-and-a-sink.md) · [Measuring health: criteria, the health bar and diversity](measuring-health.md) · [Rounds 1 and 2 of the screen, and the criteria they were judged by](rounds-1-and-2-of-the-screen.md) · [Space at scale (side study)](space-at-scale.md) · [Measures, atlases and assembly (side studies)](measures-atlases-and-assembly.md)
<!-- /turns -->

# Do brains gain early, then stop, everywhere?

> [!question] Questions of this page
> - Do [brains](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") gain early and then stop in worlds of every kind, not only in the twenty worlds played so far?
> - In which kinds of world do they gain, and in which does a brain not matter at all?

## In short

Every world whose [eras](measuring-evolution.md#eras-contests-and-invasions-does-a-world-keep-getting-better "Brains of a world at two moments, its eras, played against each other: do the later ones win?") were played against each other so far gained early
and then stopped ([Where the search stands](where-the-search-stands.md)).
But those were about twenty worlds of a few kinds, chosen because they were
healthy, long or new. The page
[Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md)
guesses that the stop holds for every combination of [settings](settings.md "One number or switch of a run's rules, fixed before it starts."). Experiment 83
tests the claim in thirty worlds that no trial has used before, drawn by lot
from sixteen experiments: [B1](b1-and-b2.md "The first baseline: the algorithm exactly as a new run is offered it.") and [B2](b1-and-b2.md "The second baseline: B1 with the rules that keep its network from breaking and its agents from staking or breeding themselves to death.") worlds, round 3's random worlds, worlds
of equals, worlds of 10,000 to 50,000 [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") and of 1,000 to 20,000
[iterations](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game."). It is step 2 of the plan of 10 December 2026
(`research/plan-2026-12-10.md`, Track A 4).

## Experiment 83: how it is played

<!-- experiment E83 -->

A world could be drawn if it lived, held 10,000 tokens or more, played 1,000
iterations or more, kept three worlds or more after its start, and was never
used in a trial. At most two worlds were drawn from one experiment, so that
no kind fills the draw; the draw is by lot with a fixed [seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world."), and a world was
set aside, slowest first, if the whole would not fit in a day. Each world
gets three eras from its kept worlds: early (the first at a tenth of its run
or later), middle (the one nearest half its run) and last. Middle plays
early, and last plays middle, two coins each, one in each era's world. The
draw and the trials are made by `python3 research/atlas/e83_pick.py`.

<!-- thesis E83 -->
> [!quote] The thesis of Experiment 83, written down before any of its runs existed
> **The claim.** Brains gain early and then stop, in worlds of every kind the lab has recorded. In thirty worlds that no trial has used before, drawn by lot from many experiments, the brains of the middle of a run beat those of its first tenth, and the brains of its end do not beat those of its middle.
>
> **Why it would be so.** Every world whose eras were played against each other so far gained early and then stopped: round 3's worlds (Experiments 45 and 47), the worlds of equals (Experiment 54), the three worlds of a hundred thousand iterations (Experiment 48). But these are about twenty worlds of a few kinds, chosen because they were healthy, long or new. The page Can open-ended evolution happen here at all? guesses that the stop holds for every combination of settings. If the guess is right, worlds drawn without regard to how they looked should show it too. It may well be otherwise: many recorded worlds are small, short or odd (stars, still worlds, worlds of one brain), and in such worlds the early brains may not lose either, because nothing a brain does matters there; or a world never looked at may still be gaining at its end.
>
> **It holds if:** Each world is played in two pairs of eras, middle against early and last against middle, two coins a pair, one in each era's world. A contest plays 100 iterations under the run's own rules, with the two eras' brains dealt to its agents by coin; a coin is two contests with one deal, the sides in swapped places; its score is the later brains' share of the agents, the mean of its two contests. Pooled over the thirty worlds, each coin one value, a pair's score is the mean of its 60 coins and its band two standard errors either side. The thesis holds if middle against early has a band wholly above 0.5 and last against middle has a band that includes 0.5 or lies below it.
>
> **It fails if:** Middle against early has a band that includes 0.5 or lies below it (no early gain to speak of in these worlds), or last against middle has a band wholly above 0.5 (the brains were still gaining at the end). Reported beside it, with no line drawn: each world alone; the worlds by kind (B1, B2, round 3, the worlds of equals and head count, others); the share of the tokens; and whether a world's gain follows its readings on the scorecard (research/atlas), such as how much of its mean brain is held and how its lasting lines change against chance.
<!-- /thesis -->

<!-- runs E83 -->
> [!info]- The trials behind this page
> **240 trials**, contests: the world of one era, its agents given brains drawn by coin from two eras, every mutation off, and the later era's share of the agents counted at the end; each plays 100 iterations, from a world another run kept in its archive.
>
> - **B2-10000-bcc1bc-s006: middle against early (10,000 against 2,000)** — 4 trials: worlds `B2-10000-bcc1bc-s006`; eras 2,000, 10,000; coins 8,301, 8,302.
> - **B2-10000-bcc1bc-s006: last against middle (20,000 against 10,000)** — 4 trials: worlds `B2-10000-bcc1bc-s006`; eras 10,000, 20,000; coins 8,301, 8,302.
> - **B2-10000-4af4a3-s008: middle against early (5,000 against 1,000)** — 4 trials: worlds `B2-10000-4af4a3-s008`; eras 1,000, 5,000; coins 8,301, 8,302.
> - **B2-10000-4af4a3-s008: last against middle (10,000 against 5,000)** — 4 trials: worlds `B2-10000-4af4a3-s008`; eras 5,000, 10,000; coins 8,301, 8,302.
> - **B1-50000-8d0936-s4301: middle against early (1,750 against 500)** — 4 trials: worlds `B1-50000-8d0936-s4301`; eras 500, 1,750; coins 8,301, 8,302.
> - **B1-50000-8d0936-s4301: last against middle (3,250 against 1,750)** — 4 trials: worlds `B1-50000-8d0936-s4301`; eras 1,750, 3,250; coins 8,301, 8,302.
> - **B2-10000-86df9e-s002: middle against early (1,500 against 500)** — 4 trials: worlds `B2-10000-86df9e-s002`; eras 500, 1,500; coins 8,301, 8,302.
> - **B2-10000-86df9e-s002: last against middle (3,000 against 1,500)** — 4 trials: worlds `B2-10000-86df9e-s002`; eras 1,500, 3,000; coins 8,301, 8,302.
> - **B2-10000-bcc1bc-s009: middle against early (10,000 against 2,000)** — 4 trials: worlds `B2-10000-bcc1bc-s009`; eras 2,000, 10,000; coins 8,301, 8,302.
> - **B2-10000-bcc1bc-s009: last against middle (20,000 against 10,000)** — 4 trials: worlds `B2-10000-bcc1bc-s009`; eras 10,000, 20,000; coins 8,301, 8,302.
> - **B1-30000-0d7e0c-s3083: middle against early (1,500 against 500)** — 4 trials: worlds `B1-30000-0d7e0c-s3083`; eras 500, 1,500; coins 8,301, 8,302.
> - **B1-30000-0d7e0c-s3083: last against middle (3,000 against 1,500)** — 4 trials: worlds `B1-30000-0d7e0c-s3083`; eras 1,500, 3,000; coins 8,301, 8,302.
> - **B1-20000-f777c0-s1050: middle against early (1,000 against 500)** — 4 trials: worlds `B1-20000-f777c0-s1050`; eras 500, 1,000; coins 8,301, 8,302.
> - **B1-20000-f777c0-s1050: last against middle (2,000 against 1,000)** — 4 trials: worlds `B1-20000-f777c0-s1050`; eras 1,000, 2,000; coins 8,301, 8,302.
> - **B1-30000-7fc03f-s3092: middle against early (1,500 against 500)** — 4 trials: worlds `B1-30000-7fc03f-s3092`; eras 500, 1,500; coins 8,301, 8,302.
> - **B1-30000-7fc03f-s3092: last against middle (3,000 against 1,500)** — 4 trials: worlds `B1-30000-7fc03f-s3092`; eras 1,500, 3,000; coins 8,301, 8,302.
> - **B2-10000-054b50-s002: middle against early (500 against 100)** — 4 trials: worlds `B2-10000-054b50-s002`; eras 100, 500; coins 8,301, 8,302.
> - **B2-10000-054b50-s002: last against middle (1,000 against 500)** — 4 trials: worlds `B2-10000-054b50-s002`; eras 500, 1,000; coins 8,301, 8,302.
> - **B2-10000-3ec24f-s003: middle against early (500 against 100)** — 4 trials: worlds `B2-10000-3ec24f-s003`; eras 100, 500; coins 8,301, 8,302.
> - **B2-10000-3ec24f-s003: last against middle (1,000 against 500)** — 4 trials: worlds `B2-10000-3ec24f-s003`; eras 500, 1,000; coins 8,301, 8,302.
> - **B1-10000-60e522-s001: middle against early (1,500 against 500)** — 4 trials: worlds `B1-10000-60e522-s001`; eras 500, 1,500; coins 8,301, 8,302.
> - **B1-10000-60e522-s001: last against middle (3,000 against 1,500)** — 4 trials: worlds `B1-10000-60e522-s001`; eras 1,500, 3,000; coins 8,301, 8,302.
> - **B2-10000-bad270-s003: middle against early (1,000 against 200)** — 4 trials: worlds `B2-10000-bad270-s003`; eras 200, 1,000; coins 8,301, 8,302.
> - **B2-10000-bad270-s003: last against middle (2,000 against 1,000)** — 4 trials: worlds `B2-10000-bad270-s003`; eras 1,000, 2,000; coins 8,301, 8,302.
> - **B2-10000-e10e0d-s001: middle against early (5,000 against 1,000)** — 4 trials: worlds `B2-10000-e10e0d-s001`; eras 1,000, 5,000; coins 8,301, 8,302.
> - **B2-10000-e10e0d-s001: last against middle (10,000 against 5,000)** — 4 trials: worlds `B2-10000-e10e0d-s001`; eras 5,000, 10,000; coins 8,301, 8,302.
> - **B1-10000-7bfc52-s7903: middle against early (1,500 against 500)** — 4 trials: worlds `B1-10000-7bfc52-s7903`; eras 500, 1,500; coins 8,301, 8,302.
> - **B1-10000-7bfc52-s7903: last against middle (3,000 against 1,500)** — 4 trials: worlds `B1-10000-7bfc52-s7903`; eras 1,500, 3,000; coins 8,301, 8,302.
> - **B2-10000-fe3009-s001: middle against early (700 against 200)** — 4 trials: worlds `B2-10000-fe3009-s001`; eras 200, 700; coins 8,301, 8,302.
> - **B2-10000-fe3009-s001: last against middle (1,500 against 700)** — 4 trials: worlds `B2-10000-fe3009-s001`; eras 700, 1,500; coins 8,301, 8,302.
> - **B2-10000-fe3009-s005: middle against early (700 against 200)** — 4 trials: worlds `B2-10000-fe3009-s005`; eras 200, 700; coins 8,301, 8,302.
> - **B2-10000-fe3009-s005: last against middle (1,500 against 700)** — 4 trials: worlds `B2-10000-fe3009-s005`; eras 700, 1,500; coins 8,301, 8,302.
> - **B1-50000-4318af-s4301: middle against early (2,500 against 500)** — 4 trials: worlds `B1-50000-4318af-s4301`; eras 500, 2,500; coins 8,301, 8,302.
> - **B1-50000-4318af-s4301: last against middle (5,000 against 2,500)** — 4 trials: worlds `B1-50000-4318af-s4301`; eras 2,500, 5,000; coins 8,301, 8,302.
> - **B1-20000-26aeaf-s1034: middle against early (1,000 against 500)** — 4 trials: worlds `B1-20000-26aeaf-s1034`; eras 500, 1,000; coins 8,301, 8,302.
> - **B1-20000-26aeaf-s1034: last against middle (2,000 against 1,000)** — 4 trials: worlds `B1-20000-26aeaf-s1034`; eras 1,000, 2,000; coins 8,301, 8,302.
> - **B2-10000-bad270-s006: middle against early (1,000 against 200)** — 4 trials: worlds `B2-10000-bad270-s006`; eras 200, 1,000; coins 8,301, 8,302.
> - **B2-10000-bad270-s006: last against middle (2,000 against 1,000)** — 4 trials: worlds `B2-10000-bad270-s006`; eras 1,000, 2,000; coins 8,301, 8,302.
> - **B2-10000-12215f-s001: middle against early (1,500 against 500)** — 4 trials: worlds `B2-10000-12215f-s001`; eras 500, 1,500; coins 8,301, 8,302.
> - **B2-10000-12215f-s001: last against middle (3,000 against 1,500)** — 4 trials: worlds `B2-10000-12215f-s001`; eras 1,500, 3,000; coins 8,301, 8,302.
> - **B1-10000-0c6029-s7901: middle against early (1,500 against 500)** — 4 trials: worlds `B1-10000-0c6029-s7901`; eras 500, 1,500; coins 8,301, 8,302.
> - **B1-10000-0c6029-s7901: last against middle (3,000 against 1,500)** — 4 trials: worlds `B1-10000-0c6029-s7901`; eras 1,500, 3,000; coins 8,301, 8,302.
> - **B1-40000-2d4867-s5801: middle against early (2,500 against 500)** — 4 trials: worlds `B1-40000-2d4867-s5801`; eras 500, 2,500; coins 8,301, 8,302.
> - **B1-40000-2d4867-s5801: last against middle (5,000 against 2,500)** — 4 trials: worlds `B1-40000-2d4867-s5801`; eras 2,500, 5,000; coins 8,301, 8,302.
> - **B2-10000-0df8be-s006: middle against early (5,000 against 1,000)** — 4 trials: worlds `B2-10000-0df8be-s006`; eras 1,000, 5,000; coins 8,301, 8,302.
> - **B2-10000-0df8be-s006: last against middle (10,000 against 5,000)** — 4 trials: worlds `B2-10000-0df8be-s006`; eras 5,000, 10,000; coins 8,301, 8,302.
> - **B2-10000-06b876-s001: middle against early (1,500 against 500)** — 4 trials: worlds `B2-10000-06b876-s001`; eras 500, 1,500; coins 8,301, 8,302.
> - **B2-10000-06b876-s001: last against middle (3,000 against 1,500)** — 4 trials: worlds `B2-10000-06b876-s001`; eras 1,500, 3,000; coins 8,301, 8,302.
> - **B1-40000-2d4867-s5802: middle against early (2,500 against 500)** — 4 trials: worlds `B1-40000-2d4867-s5802`; eras 500, 2,500; coins 8,301, 8,302.
> - **B1-40000-2d4867-s5802: last against middle (5,000 against 2,500)** — 4 trials: worlds `B1-40000-2d4867-s5802`; eras 2,500, 5,000; coins 8,301, 8,302.
> - **B2-10000-89f5b1-s002: middle against early (1,500 against 500)** — 4 trials: worlds `B2-10000-89f5b1-s002`; eras 500, 1,500; coins 8,301, 8,302.
> - **B2-10000-89f5b1-s002: last against middle (3,000 against 1,500)** — 4 trials: worlds `B2-10000-89f5b1-s002`; eras 1,500, 3,000; coins 8,301, 8,302.
> - **B2-10000-4af4a3-s001: middle against early (5,000 against 1,000)** — 4 trials: worlds `B2-10000-4af4a3-s001`; eras 1,000, 5,000; coins 8,301, 8,302.
> - **B2-10000-4af4a3-s001: last against middle (10,000 against 5,000)** — 4 trials: worlds `B2-10000-4af4a3-s001`; eras 5,000, 10,000; coins 8,301, 8,302.
> - **B2-10000-1109f3-s005: middle against early (5,000 against 1,000)** — 4 trials: worlds `B2-10000-1109f3-s005`; eras 1,000, 5,000; coins 8,301, 8,302.
> - **B2-10000-1109f3-s005: last against middle (10,000 against 5,000)** — 4 trials: worlds `B2-10000-1109f3-s005`; eras 5,000, 10,000; coins 8,301, 8,302.
> - **B2-10000-60e522-s001: middle against early (1,500 against 500)** — 4 trials: worlds `B2-10000-60e522-s001`; eras 500, 1,500; coins 8,301, 8,302.
> - **B2-10000-60e522-s001: last against middle (3,000 against 1,500)** — 4 trials: worlds `B2-10000-60e522-s001`; eras 1,500, 3,000; coins 8,301, 8,302.
> - **B2-10000-60e522-s002: middle against early (1,500 against 500)** — 4 trials: worlds `B2-10000-60e522-s002`; eras 500, 1,500; coins 8,301, 8,302.
> - **B2-10000-60e522-s002: last against middle (3,000 against 1,500)** — 4 trials: worlds `B2-10000-60e522-s002`; eras 1,500, 3,000; coins 8,301, 8,302.
>
> To play these trials again: `python3 gol_lab.py run E83`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each writes its settings and engine beside its result, in `GraphOfLifeRuns/<trial>/meta.json` and `result.json`.
<!-- /runs -->

## What happened

All 240 contests were played. The numbers below are read by
`python3 research/atlas/e83.py` (`research/atlas/e83.json`).

### The thesis fails, the other way round

The first half of the claim holds: the brains of the middle of a run beat
those of its first tenth, 0.637 of the [agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") (band 0.589 to 0.685; 52 of 60
coins above a half). The second half does not. The brains of the end of a
run still beat those of its middle: 0.578 (band 0.527 to 0.630; 42 of 60
coins above a half, 18 below). The band lies wholly above a half, so by its
own line the thesis fails. In these thirty worlds the brains were still
gaining at the end, more slowly than at first, but gaining.

| pair | later brains' share of the agents | band | coins above a half | share of the tokens |
|---|---|---|---|---|
| middle against early | 0.637 | 0.589 to 0.685 | 52 of 60 | 0.662 |
| last against middle | 0.578 | 0.527 to 0.630 | 42 of 60 | 0.581 |

### Is it more than a few worlds?

Two coins of one world are not two worlds. Read with each world as one
value, the mean of its two coins, the late gain holds: 0.578 (band 0.522 to
0.635), 19 worlds above a half and 10 below. Two worlds were taken whole by
one era; without them it is 0.548 (band 0.507 to 0.589), small but above a
half. The nineteen B2 worlds alone give 0.562 (band 0.529 to 0.595); the
eleven B1 worlds are too few and too varied to say (0.606, band 0.46 to
0.75).

So the gain at the end is small, about one agent in twenty more than an
[even split](measuring-tokens.md#the-even-split "What the rules do when a brain scores no candidate above zero: the stake is spread evenly."), and it is there in most kinds of world. The early gain is
larger and more even: every one of the nineteen B2 worlds gained in its
first half.

### Why the earlier readings said "it stops"

The earlier readings and this one do not disagree; they read different
worlds. Most of the stop was seen in round 3's random worlds (Experiments
45 and 47), whose last brains, at 3,000, did not beat those of 1,500. The two
round-3 worlds drawn here agree: their last brains took 0.382 of the agents
against their middle ones (4 coins, all below a half). The late gain comes
from the kinds never read this way: the B2 worlds of the first experiments
(nineteen of the thirty, many played 10,000 or 20,000 iterations), and the
long and equal worlds, two each. So the stop is true of some kinds of world,
not of every kind: in the kind B2 makes, brains go on gaining slowly for as
long as these runs were played.

### No reading of the scorecard tells which worlds gain

Beside the thesis, each world's gains were set against its readings on the
scorecard of [What the recorded worlds show](what-the-recorded-worlds-show.md):
the half-life of its mean brain, how much of it lasts, its lines against
chance, the age of its agents and their number. No [rank correlation](statistics.md#rank-correlation "How alike two orders are: the correlation of the ranks, 1 when the orders agree and 0 when one says nothing of the other.") is
larger than 0.37, over 24 to 30 worlds, which is within what chance gives
so few. The worlds that keep gaining do not look different on any of them.

### What it means

The guess on [Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md)
says the gain of later brains goes to nothing within a time that grows
slowly with the size of a world. In the worlds drawn here it had not gone
to nothing by the end of runs of 1,000 to 20,000 iterations. That does not
make the evolution open-ended: a slow gain of the same kind (later brains
a little better at the same [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.")) is what a long climb towards a best
answer looks like too, and wherever it was measured, the room for a
better reply did not shrink as runs went on
([test 7](what-the-recorded-worlds-show.md#is-there-less-room-for-a-better-reply-as-a-run-goes-on-test-7)). But it is the first measured sign, in many kinds
of world, that selection keeps acting late in a run, and the length of a
run decides whether it is seen. Round 4 reads its brains at iteration
1,000 against 750 and 500; this result says to expect little there, and to
read the worlds that play to 3,000 at the larger distances as well.

## How our view changed

- **11 December 2026: played and read.** The thesis fails the other way
  round: brains gain early (0.637) and still gain at the end (0.578, band
  wholly above a half, with worlds as the unit too). The stop seen before
  belongs to round 3's worlds; B2's worlds go on gaining slowly.
- **10 December 2026.** Planned, with its thesis, before any contest was
  played.

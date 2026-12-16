# Where the search stands

> [!question] Questions of this page
> - What has the notebook looked at, from its first experiment to now?
> - Which conclusions hold across all of it?
> - What was tried against the plateau, and what did each try do?
> - What is asked next?

## In short

This page looks back over the whole notebook. It was written on 3 December
2026, and its counts were brought up to 10 December: 75 experiments planned,
66 theses judged, and many studies beside them.

Open-ended evolution has not been found. In every kind of world played,
which is about 320 of the [engine](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.")'s some 300 billion combinations of
[settings](settings.md "One number or switch of a run's rules, fixed before it starts."), the [brains](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") get better early and then stop. The [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") is not used up: in three young worlds of ten, rules written by hand took
half the world from evolved brains, and a better reply gains a little at
every era. What gives out is the search.
One [mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.") is nearly a new brain, a brain's success is mostly its place,
most [agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") live an [iteration](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") or two, and nothing in one game rewards a
body of several agents.

Everything tried against this moved the plateau and did not lift it. Small
mutations gave an order of equal agents that stands still. A rule that
keeps wealth from breaking that order kept it alive, and it still did not
evolve. Pooled stakes gave peace under one family, and so did islands of
agents. A world without the game stops or rushes. So the notebook's own
rule for changing course has, in effect, come due: the next steps change
how a world is built, and read what was recorded and never looked at.

## What was looked at

| time | what | experiments | where |
|---|---|---|---|
| October 2026 | One set of rules, [B1](b1-and-b2.md "The first baseline: the algorithm exactly as a new run is offered it."), measured from every side: lives, wealth, the game, the network, the brains | 1 to 10, 12 | [What B1 is, and what stood in its way](what-the-baseline-world-is.md) |
| October 2026 | [B2](b1-and-b2.md "The second baseline: B1 with the rules that keep its network from breaking and its agents from staking or breeding themselves to death."), a world that cannot break, and a search for a world that is healthy and rich | 13 to 22, 24, 31, 32, 36, 37 | [Building B2](building-b2-and-the-search-for-a-healthy-rich-world.md) |
| October 2026 | Whether evolution goes on: eras of a world played against each other | 12, 16, 28 | [Does evolution keep going?](how-to-tell-a-world-that-keeps-evolving.md), [Every era against three](every-era-against-three.md) |
| October 2026 | Strategies written by hand, planted in evolved worlds | 29, 30, 33 to 35 | [Strategies written by hand](strategies-written-by-hand.md) |
| October and November 2026 | The second aim: is a world a space, and does anything last in it | none | [Is a world a space?](how-many-dimensions-does-a-world-have.md), [Particles](particles.md) |
| November 2026 | Rounds of worlds with every setting drawn at random; health; a rank by evolution; long runs | 38 to 48 | [A screen of random worlds](a-screen-of-random-worlds.md), [Candidates](candidates-for-open-ended-evolution.md) |
| from 23 November 2026 | Why evolution stops, read from recorded worlds; small mutations; the world of equals; a rule wealth cannot break | 49 to 77 | [A world of equals](a-world-of-equals.md) |
| December 2026 | Stakes pooled by family; the simplest world; islands of agents; a world without the game | 78 to 81 | [Stakes pooled by family](stakes-pooled-by-family.md), [The simplest world](the-simplest-world.md), [Agent islands](agent-islands.md), [A world without the game](a-world-without-the-game.md) |

> [!note] How little of the settings was played, counted on 10 December 2026
> The engine has 65 settings. Its on/off and option settings alone allow
> about 300 billion combinations that it accepts, and more than 10²⁰ with
> four values for each number. About 1,000 worlds were played, in about 320
> combinations; 152 of them were drawn at random, over 17 settings. Ten
> settings were added after the last random round and never drawn, and the
> source, the sink and pieces that live on were never played at all. So
> "every kind of world played" is a small corner, and what this page says
> holds for that corner
> (`research/plan-2026-12-10.md` says how it was counted).

## How the theses fared

A thesis is written before its runs exist and judged by a line it draws
itself. Of the 66 judged so far, 21 were confirmed, 37 refuted and 8 left
undecided.

| | confirmed | refuted | undecided | stopped, withdrawn or not played |
|---|---|---|---|---|
| B1 and B2 (1 to 24, 28, 31, 32, 36, 37) | 11 | 16 | 0 | 0 |
| strategies by hand (29, 30, 33 to 35) | 1 | 4 | 0 | 0 |
| the random screen and long runs (38 to 48) | 0 | 3 | 1 | 4 |
| since 23 November (49 to 77) | 8 | 11 | 7 | 1 |
| December (78 to 81) | 1 | 3 | 0 | 0 |
| **all** | **21** | **37** | **8** | **5** |

- **Confirmed:** 7, 8, 9, 12, 13, 16, 19, 20, 22, 29, 36, 37, 65, 67, 68,
  70, 71, 73, 75, 76, 78.
- **Refuted:** 1 to 6, 10, 14, 15, 17, 18, 21, 24, 28, 30 to 35, 38, 45,
  48, 49, 53, 54, 56, 57, 58, 62, 64, 72, 74, 77, 79, 80, 81.
- **Undecided:** 46, 50 with 51 (one thesis), 52, 59, 60, 61, 63, 66.
- **Stopped, withdrawn or not played:** 39 and 44 were withdrawn, 47 was
  never played, and 43 and 69 were stopped. Experiments 40 to 42 made no
  prediction.

Three things stand out.

- **The notebook was wrong more often than right, and said so.** Many
  pages carry dated corrections. Being wrong about what a world does was
  the usual way of learning what it does.
- **Two confirmed theses did not mean what they seemed to.** Experiments 9
  and 16 held by their own test, contests of 20 iterations, and contests
  that last an agent's [lifetime](measuring-lives.md#age-lifetime-and-survival-curves "How many iterations an agent lives, from its birth to its death.") then showed B2 still improving
  ([Does evolution keep going?](how-to-tell-a-world-that-keeps-evolving.md)).
- **Confirmations became more common late**, 8 of the last 13 judged up
  to Experiment 77, because the theses became narrower: one world, one
  pair of eras, one line to pass. The four judged since were theses about
  new kinds of worlds, and three of them were refuted.
- **A verdict can hide what happened.** Experiment 78 was confirmed by its
  line while its three worlds went three different ways, and Experiments
  79 and 80 were refuted by their lines with the direction right.

> [!note] How many worlds the theses had, read on 12 December 2026
> `research/method/power.py` measured how far worlds differ in the two
> readings most theses use ([Statistics](statistics.md#how-many-seeds-an-experiment-needs)).
> Against that spread, the coin theses of Experiments 48, 72, 74, 75, 76 and
> 78 played 1 to 4 worlds, and the smallest effect they could find four times
> in five was 0.36 to 0.72 above a half: more than a share can move. Their
> verdicts are about the worlds they played and say nothing of other worlds of
> that kind; "refuted" there means "not shown". Experiment 83 (19 B2 worlds)
> could see 0.05, its B1 part (11 worlds) 0.21. Experiment 87's lines, in B2
> worlds that differ little, can see a change of 0.06 with 4 worlds a group.
> From now on a thesis states the worlds it needs, and readings are also
> checked on every recorded world where they apply
> ([standing claims](how-this-notebook-is-written.md)).

## What holds across all of it

### Every world gains early and then stops

| kind of world | the brains stop getting better | page |
|---|---|---|
| B1 | by iteration 50 to 100 (later brains hold 0.483 against those of 300) | [Does evolution keep going?](how-to-tell-a-world-that-keeps-evolving.md) |
| B2 | gains go on to about iteration 5,000, ever more slowly | the same page |
| B2 with brains mixed at birth, 50,000 iterations | climb to 20,000 to 25,000, then wander | [Every era against three](every-era-against-three.md) |
| round 3, pooled over 17 worlds | by iteration 500; the eras after 1,500 beat it in exactly half | [Did the brains get better?](round-3-eras-against-each-other.md) |
| round 3's first three by the evolution rank, 100,000 iterations | by iteration 5,000; in the second half level with 5,000 iterations before (0.529, band 0.427 to 0.630), and with iteration 5,000 itself (0.496) | [A hundred thousand iterations](a-hundred-thousand-iterations.md) |
| the world of equals | for about 2,000 iterations after it forms | [A world of equals](a-world-of-equals.md) |
| the world of equals under a head count | no gain over four worlds (0.484); one world gained a way to live in a thin world, and that stopped too | the same page |

> [!note] Read, 11 December 2026
> Thirty worlds drawn by lot from sixteen experiments, never contested
> before ([Experiment 83](do-brains-gain-early-everywhere.md)), say the
> heading above is too broad. Their brains gained early (0.637 of the agents)
> and were still gaining at the end of their runs (last against middle 0.578,
> band 0.527 to 0.630, wholly above a half; with each world one value, 0.522
> to 0.635). The stop holds for round 3's worlds, which gained nothing late
> here either (0.382). B2's worlds went on gaining slowly, in several past
> 5,000 iterations, up to the 20,000 they were played. It is a slow climb
> at the same game, not yet a sign of anything open-ended.

No world has passed any part of the test of open-ended evolution
([What would count](measuring-evolution.md#what-would-count-as-open-ended-evolution)).

### The game is not used up; the search is

- **Better play exists.** From a patch of one agent in twenty, rules
  written by hand took 40% to 62% of three of ten evolved B2 worlds, and a
  brain of 12 units can play them
  ([Strategies written by hand](strategies-written-by-hand.md),
  [What a brain can compute](what-a-brain-can-compute.md)).
- **Evolution does not reach it, because it needs a crowd.** No single
  raider took hold in 20 tries, a hundred did in 4 of 20, and a patch of
  one agent in twenty in 12 of 20 (Experiment 29).
- **One mutation is nearly a new brain.** It changes a third to two thirds
  of what a brain decides, and where it was measured it cost a line about
  a third of its copies within three iterations
  ([Are mutants as fit as their parents?](are-mutants-as-fit-as-their-parents.md)).
- **A world does not keep its brains.** In three worlds played for
  100,000 iterations, the brains of two moments 20,000 iterations or more
  apart have no weight in common. Two of the worlds lose a brain within
  2,500 iterations. The third holds one brain for up to 10,000 iterations,
  while its lines let only small changes through, and then loses it too. The mutation
  draws weights afresh faster than selection holds them
  ([A hundred thousand iterations](a-hundred-thousand-iterations.md#nothing-of-a-brain-lasts)).
  *16 December 2026:* this holds for the brains these worlds evolve, not for
  every brain. A rule that wins clearly, planted as a brain that mutates,
  was held over 1,000 iterations: its line still decided as planted in 0.77
  of situations about 72 changes on, where mutation alone leaves 0.34
  ([Experiment 89](can-evolution-keep-a-good-rule.md#what-experiment-89-found)).
- **A line's success is mostly its place.** The same agents played again
  with their brains swapped: the place counts for far more than the brain
  (Experiment 52, the same page).
- **Lives are short.** In 54 of round 3's 82 living worlds the median
  agent is at most two iterations old; 14 worlds have a median age of ten
  iterations or more (`research/efficient/RESULTS.md`, card A8, read from
  the recorded ages on 3 December 2026). And an old agent is an old place,
  not an old brain: in those 14 worlds 49% to 90% of the nodes get another
  brain in every game. No world of round 3 lets a brain keep a body for
  long.
- **Nothing in one game rewards a body of several agents.** Under the
  lottery every way of staking returns the same on average, and where the
  largest stake wins, a team is worth less than one agent as rich as the
  whole team (the same file, card D2).

### Worlds fall into a few states, and none of them keeps evolving

- **Churn.** Thousands of agents that live an iteration or two. Most of
  round 3, and the worlds without the game whose unused links die
  ([A world without the game](a-world-without-the-game.md)).
- **A [star](measuring-networks.md#stars-and-hubs "An agent joined to far more agents than most; a star is a world held together by a single hub.").** One hub that every game gives to another brain, and leaves
  with one link each
  ([A world of equals](a-world-of-equals.md), Experiments 70 and 77).
- **An order that stands still.** The world of equals, the one family of
  pooled stakes, the one island of agents, and the world without the game
  whose links never die, where nearly every agent holds one [token](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") and
  cannot afford a child.
- **Death.** By culls that cut the network apart, most often in small
  worlds ([Why does evolution level off?](why-does-evolution-level-off.md)).

A world that is both healthy and rich was not found. Round 1 found none in
50 worlds, and the best world of the search passed in none of 5 new [seeds](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.")
([Building B2](building-b2-and-the-search-for-a-healthy-rich-world.md),
[Rounds 1 and 2](rounds-1-and-2-of-the-screen.md)).

### Small mutations give order, not evolution

- With mutations of 10 of a brain's 13,569 numbers one world became a
  **world of equals**: a few hundred agents with the same tokens and
  links, never born and never dying, all staking one token on every
  [neighbour](the-world.md#the-network "An agent joined to another by a connection."). It is the first lasting structure of many agents that formed
  by itself. It formed in 6 of 20 runs with small steps and in none of 10
  with the engine's mutation.
- **It is fallen into, not selected for.** Brains that play otherwise
  leave as many copies there as the rest (Experiment 62).
- **A step that brains inherit shrinks.** From 1,357 numbers to between 4
  and 212 within 500 iterations, in every world, and then to a handful
  (Experiment 58).

All on [A world of equals](a-world-of-equals.md) and
[Does a smaller step restart evolution?](does-a-smaller-step-restart-evolution.md).

### Wealth breaks the order, and the rule that stops wealth freezes it

- **Two worlds of equals died suddenly.** Each was taken by one line of
  brains that hoards and then spreads. A hoarder written by hand did the
  same in 30 of 30 tries, and 25 of those worlds ended (Experiment 65).
- **A [coalition](rules-in-detail.md#how-a-coalition-takes-a-node "A node taken by stakers who each marked part of their stake revolutionary and together staked more than the largest single stake.") counted by heads stops it.** With that rule no line swept
  a world in 30 tries, where all 30 did without it (Experiment 68).
- **Under that rule the order lasts and does not evolve.** None of four
  worlds died (Experiment 71), and their later brains held 0.484 against
  their earlier ones (Experiment 72). One world's brains gained a way to
  live in a thin world, 0.752 in thin worlds that were not their own and
  0.505 in dense ones (Experiments 75 and 76).
- **And the worlds thin out.** Experiment 77's thesis, that the thin world
  grows dense again, failed: it ended with 4.4 links to an agent where it
  had 10.0. The other world it played on became a star.

All on [A world of equals](a-world-of-equals.md). This line of
experiments is closed with Experiment 77.

### Pooled stakes give peace, not bodies that compete

The three runs of Experiment 46 with stakes pooled by family were the only
arm in which every run lived. Read from their [frames](runs-and-records.md#what-a-run-records "A whole world as a run records it after one phase: every agent, its tokens and connections.") on 3 December 2026:
within 1,000 iterations one family holds 98 agents in 100 or more, and
from then on a game moves under 2.5% of the nodes to another brain, where
the control moves 38% to 70%. The agents grow hundreds of iterations old.
Experiment 78 then played their later brains against their earlier ones.
Over the three worlds the brains of iteration 20,000 are not better than
those of 10,000 (0.598, with a band of 0.460 to 0.736), as its thesis
said. But the worlds disagree: in one the later brains won every coin, in
one the sides stayed even, and in one the later brains lost
([Stakes pooled by family](stakes-pooled-by-family.md)).

Agent islands are pools of another kind: joined nodes with one brain that
do not play against each other. Experiment 80 played 48 combinations of
their rules for 1,000 iterations (read on 4 December 2026). One island
took the world
where an island's stakes on a node count together (14 of 18 worlds), and
rarely where each stake counts alone (2 of 18). What followed was a world
that stopped having births, or one brain that could never change again,
or, three times, the death of the whole world in one iteration. One taken
world has the healthiest network the notebook has scored, with two brains
in it. So islands, too, gave peace or an end, not bodies that compete
([Agent islands](agent-islands.md)).

### Without the game a world stops or rushes

Experiment 81 took the game out altogether, in 24 combinations of four
settings (read on 5 December 2026). What is left depends on whether
unused links die. Where they stay, the tokens spread within 20 iterations
until about nine agents in ten hold exactly one, nobody can afford a
child, and the world stands still with 10 to 191 links to an agent. Where
they die, a third or more of the agents are newborn in every iteration and
the median agent is one iteration old. Its thesis, that gifts decide how
long an agent lives there, failed: three of six pairs, and the brains
hardly gift. One thing went as a pressure should: in all twelve worlds
whose links die, fewer agents were cut off late than early
([A world without the game](a-world-without-the-game.md)).

### The rules decide more than the brains

- Where the [estates](measuring-lives.md#the-estate-of-the-dead "The tokens a dead agent leaves, and who gets them.") of the dead go sets how unequal a world is, more than
  anything the brains do
  ([What keeps wealth spread?](what-keeps-wealth-spread.md)).
- A cap of two links kills every world; gifts keep worlds alive; mending
  the dead spares a world its culls
  ([How the drawn settings shape a world](how-the-drawn-settings-shape-a-world.md)).
- In the simplest world, how a node is won decides whether the world
  lives: where the highest bidder takes it, four of six worlds died out,
  and where a raffle decides, none of six (Experiment 79,
  [The simplest world](the-simplest-world.md)).
- Without the game, whether unused links die decides everything else
  about a world (Experiment 81).
- The shape of the brain made no difference that could be told from
  chance ([How big should a brain be?](how-big-should-a-brain-be.md)).
- Yet the brains are needed: worlds that decide by chance die within three
  iterations ([Do the brains matter?](do-the-brains-matter.md)).

### The second aim: a space, but nothing that lasts in it

- B1's worlds are spaces of about three [dimensions](measuring-space.md#three-ways-to-measure-a-networks-dimension "How fast the number of agents within a distance grows with the distance: as its square in a plane, its cube in space.") by the room they hold,
  and about two by how a random walker spreads. B2 is folded into nearly a
  small world ([Is a world a space?](how-many-dimensions-does-a-world-have.md)).
- Nothing like a particle was found in twelve worlds with three detectors
  ([Particles](particles.md)).
- A world is only a few steps of news wide, and the cull, which is not
  local, makes nearly half of all deaths
  ([A world as a Wolfram model](a-world-as-a-wolfram-model.md)).

## Every try against the plateau

| what was changed | what it did | experiments |
|---|---|---|
| the rate of mutation | changes how fast, not whether: every rate still improving at iteration 1,500 in B2 | 9 |
| brains that see (tanh), brains of other shapes | worlds that break; the shape makes no difference | 13, round 3 |
| brains mixed at birth | steadier worlds; climb to 20,000 to 25,000, then wander | 17 to 19, 28 |
| the contest: a lottery, alliances | under the lottery evolution stopped; an alliance spreads over the whole world | [pilots](runs-and-records.md#pilot-worlds "A world made by hand to see whether an idea is worth an experiment, without a thesis or many seeds.") ([Another game](another-game.md)) |
| more tokens | larger worlds live longer; whether they evolve longer was not read | 46 |
| more time | nothing: after 100,000 iterations the brains are level with those of iteration 5,000, and share no weight with those of 20,000 iterations before | 48 |
| the size of a mutation | small steps give the world of equals, which stands still | 50 to 63 |
| a step each brain inherits | shrinks to a handful of numbers | 58 |
| a rule wealth cannot break | the order lasts, does not evolve, and thins | 66 to 77 |
| stakes pooled by family | one family, and peace; the later brains are not better as a rule | 46, 78 |
| islands of agents | one island takes the world where stakes are summed; then no births, one brain, or death | 80 |
| no game at all | a still world of poor agents, or a rush of one-iteration lives | 81 |

Not tried: an open economy, brains that can grow, several societies in
contact, and rules made local.

## What the measures were worth

- **Short contests misled.** Contests of 20 iterations said B2 had
  stopped; contests of an agent's lifetime showed it had not.
- **A few coins cannot judge one world.** Most contests end with one side
  holding nearly every agent, so six contests a pair say little; more than
  25 are needed, or worlds must be pooled
  ([Did the brains get better?](round-3-eras-against-each-other.md)).
- **Neither rank found the worlds that gained.** Health and the evolution
  rank are unrelated to each other (a rank correlation of 0.02), and the
  evolution rank did not tell which worlds gained in Experiment 45
  ([Candidates](candidates-for-open-ended-evolution.md)).
- **Long runs ended undecided.** Experiments 43, 46 and 48 took days and
  none decided its thesis. Since 23 November no experiment may take longer
  than a day.
- **What was read afterwards had to be tested.** Three findings read
  afterwards were tested by a later thesis and held (Experiments 65, 75
  and 76); one did not (the home advantage of Experiment 72, tested in
  74).

## What is left unread or unplayed

- Ten of the fourteen tests of
  [Did evolution happen?](did-evolution-happen.md) were never run.
- Whether the brains of round 3's fourteen worlds of old agents get better
  was never tested: Experiment 45 played 14 worlds of one-iteration lives
  among its 17.
- Five plans were written and never played:
  [A source and a sink](a-source-and-a-sink.md),
  [Local rules only](local-rules-only.md),
  [How far does a difference travel?](how-far-does-a-difference-travel.md),
  [Brains replaced by their average](brains-replaced-by-their-average.md) and
  [One agent in a sea of average agents](one-agent-in-a-sea-of-average-agents.md).
- Experiment 47 was never played.
- Experiment 48's frames, 65 GB, were not read: the brain-copy tree of a
  run of 100,000 iterations, from its restart on.

## What is asked next

The notebook's rule for changing course says: if no change of settings
lifts the plateau, stop turning settings and change how a world is built
([What this notebook is about](what-this-notebook-is-about.md#when-the-notebook-changes-course)).
The experiment that was to decide it, Experiment 46, could not be judged.
The experiments since have decided it in effect.

Since 10 December 2026 the long plan of `research/plan-2026-12-10.md` sets
the order; the four directions below are inside it.

On 3 December 2026 the author chose four directions, in this order:

1. **Stakes pooled by family**, the one rule under which a team gains.
   Read and played (Experiment 78): peace, and brains that are not better
   as a rule. The notebook leaves it there for now.
2. **An open economy**: tokens that enter at a source and leave at a sink
   ([A source and a sink](a-source-and-a-sink.md)). Experiment 82 plays it from 10 December.
3. **Reading what exists**: the tests never run and the worlds of long
   lives. Experiment 48's hundred thousand iterations ended on 7 December
   and are read: more time changes nothing.
4. **The second aim**: rules made local, and how far a difference travels.

## How this was made

The verdicts are those each experiment's page states; the list above was
gathered from the pages on 3 December 2026 and checked against them one by
one, Experiments 78 to 81 were added on 5 December, and Experiment 48 on
10 December. Every number in a section is
from the page that section links to.

## How our view changed

- **10 December 2026, later: a smaller claim, and a new plan.** The author
  asked whether the right combination of settings had simply not been
  played. Counted, about 320 of some 300 billion were. "In every kind of
  world played" now says so, and "rules written by hand beat what evolution
  finds" now says where: in three young worlds of ten. The author's six
  ideas became a long plan (`research/plan-2026-12-10.md`): culls counted
  in both phases of an iteration; every recorded world read with one
  scorecard; a hundred strategies written by hand, with a new group of
  settings that lets an agent remember the last iteration; an attempt to
  show where open-ended evolution cannot happen; missing settings; and a
  fourth random round of 300 worlds over every setting. Experiment 82, the
  open economy, plays first.

- **3 December 2026.** First written, after a look back over the whole
  notebook that the author asked for.
- **5 December 2026.** Experiments 78 to 81 added to the counts and the
  sections: stakes pooled by family (confirmed by its line, the worlds
  disagree), the simplest world, islands of agents, and a world without
  the game (all three refuted by their lines).
- **10 December 2026.** Experiment 48 ended and is judged: refuted. Until
  this day the page counted it as still playing and said its brains were
  level with their recent past "so far". The section on worlds that gain
  early and then stop now also says why time does not help: a world's
  brains share nothing with those of 20,000 iterations before.

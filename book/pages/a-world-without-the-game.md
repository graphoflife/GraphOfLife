# A world without the game

> [!question] Questions of this page
> - What is left of a world when the [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") is taken out and only reproduction remains?
> - Is staying part of the largest piece of the network enough of a pressure?
> - Where unused links die, do gifts decide how long an [agent](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") lives?

## In short

On 4 December 2026 the author asked for a world with no game at all. An
[iteration](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") is then only its reproduction phase. Nobody stakes, no node
changes hands, and nobody can take a [token](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") from anybody. What an agent can
still die of is being cut off from the largest piece of the network.

Three settings were built for it: the game can be switched off
([`game`](settings.md#game)), an agent can cut a link by its own choice
([`link_cut`](settings.md#link_cut)), and unused links can be left alone for
good ([`prune_after`](settings.md#prune_after) = never). Experiment 81
played every combination of them with gifts and with two ways of sharing
out the tokens of the dead, on 4 and 5 December 2026.

**Its thesis fails.** It said that where unused links die, gifts decide how
long an agent lives. The world with gifts is the older one in only three of
the six pairs, and five were needed. Where it is older, the gifts are too
few to be the reason.

What a world without the game becomes depends on one setting above all:

- **Where no link dies unused, the world fills up and stops.** From
  iteration 20 on, about nine agents in ten hold exactly one token. Such an
  agent cannot have a child without starving. Births fall to almost none,
  and most agents are as old as their world. They keep 10 to 191 links
  each, and five of the twelve worlds grew too slow to play to the end.
- **Where unused links die, the world is a rush.** A third or more of the
  agents are newborn in every iteration, and as many are removed. The
  [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") agent is about one iteration old. Still, in most of these worlds
  some agents live for hundreds of iterations.

So where links die, staying part of the largest piece is a heavy pressure.
And in all twelve of those worlds fewer agents were cut off late than
early. Whether the [brains](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") got better at anything else was not tested.

None of these worlds is healthy by the notebook's six criteria. The best
is a still world at place 32 among the 82 living worlds of round 3. And
the reading showed a gap in the measure: its criterion for culled tokens
counts the game phase only, and so cannot see a world without the game.

## What is left without the game

- **Births.** An agent gives some of its tokens to a child and chooses the
  child's links, as always.
- **Deaths.** An agent that is cut off from the largest piece of the network
  is removed ([`cull`](settings.md#cull)). An agent that gives a child its
  last token starves. Nothing else kills.
- **Tokens.** Nobody wins or loses a token. Tokens move only to children,
  as gifts, and from the dead to the living.
- **Brains.** They change at births only.

So everything turns on links: how one is made, and how one can end.

## How a link can end

| setting | values played | what it means here |
|---|---|---|
| [`prune_after`](settings.md#prune_after) | never, reproduction | unused links are left alone, or die after every reproduction phase |
| [`allow_gifting`](settings.md#allow_gifting) | off, on | whether an agent can send tokens across a link, which is the only way to use one |
| [`link_cut`](settings.md#link_cut) | off, either, both | nobody can cut a link; one end can; or it takes both ends |
| [`redistribution`](settings.md#redistribution) | uniform, local | the tokens of the dead go to survivors drawn evenly, or to the nearest living agents |

Without the game a token crosses a link only as a gift. A link counts as
used in the phase it is made and is judged from the next iteration on. So
where unused links die and there are no gifts, every link is gone one
iteration after it was made. An agent is then part of the world only through
the links of that iteration: its newborn children's, and its own if it was
just born.

## Every combination, played once

<!-- experiment E81 -->

The four settings have 2 × 2 × 3 × 2 = 24 combinations, and Experiment 81
plays each of them once, for 500 iterations, with a [seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") of its own. Two
worlds of [B1](b1-and-b2.md "The first baseline: the algorithm exactly as a new run is offered it.") with the game are played beside them.

On the tests' small world some combinations where no link dies reached 60
links to an agent within 40 iterations. Such a world may grow too slow to
play to the end. The [lab](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") then stops it, and that is a result too.

<!-- thesis E81 -->
> [!quote] The thesis of Experiment 81, written down before any of its runs existed
> **The claim.** In a world without the game whose unused links die, gifts decide how long an agent lives. Without gifts an agent stays in the world only while it makes new links, so nobody grows old; with gifts agents keep their links and grow older.
>
> **Why it would be so.** It is the author's own conjecture, said when they asked for this world on 4 December 2026: if links are killed for being unused, gifting will be an important feature, because otherwise no link can be active during reproduction. That follows from the rules. Without the game a token crosses a link only as a gift. A link counts as used in the phase it is made, and is judged from the next iteration on. So without gifts every link is gone one iteration after it was made, and an agent is part of the largest piece only through the links of that iteration: its newborn children's, and its own if it was just born. Whoever has no child is cut off and culled. With gifts a link lives as long as one of its ends sends a token across it every iteration. It may be otherwise. A brain has to gift, and the first brains are random; gifts move tokens to others, and nothing here rewards holding or giving them; a cut by choice or a local estate may matter more than gifts; and a world of either kind may die out or grow too slow to play before anything can be read.
>
> **It holds if:** 24 worlds of B1 at 10,000 tokens without the game, one for every combination of four settings: unused links never die or die after reproduction; gifts off or on; no agent can cut a link, either end can, or both ends must; the tokens of the dead go to survivors drawn evenly or to the nearest living. Each world has a seed of its own and plays 500 iterations. Twelve of them have unused links that die; they are six pairs that differ in gifts alone. An agent's age is the number of iterations it has lived; a world's age is the median age of its agents, averaged over the frames after reproduction of its last 200 iterations (the last 200 it had, if it died out or was stopped as too slow). The thesis holds if in at least five of the six pairs the world with gifts is the older one.
>
> **It fails if:** In two or more of the six pairs the world without gifts is as old or older. Reported beside it, with no line drawn: for all 24 worlds whether they lived, died out (20 agents or fewer) or were stopped as too slow; agents, agents to a token, links to an agent, births and culled agents to an agent and iteration, links cut by choice and links that died unused, the richest agent's share and the dimension, over the last 200 iterations; each setting's two or three values against each other; and two worlds of B1 with the game.
<!-- /thesis -->

> [!note] A limit of two hours a world, added on 4 December 2026
> The thesis speaks of worlds "stopped as too slow", but the plan gave no
> limit. The first three worlds showed that it needs one. All three are
> worlds where no link dies unused, and they grew very dense: after 50 to
> 150 iterations they held 7,400 to 9,600 agents with 26, 68 and 230 links
> to an agent. The densest needed about two minutes for an iteration, and
> about 14 hours more for the rest of its 500. So since the evening of
> 4 December a world of this experiment may take two hours of playing, and
> then stops as too slow. Nothing else of the plan changed, and the thesis
> stands as written. That worlds without the game and without dying links
> fill up with links is a first result.

## What happened

All 26 worlds are played. Of the 24 without the game, 18 played their 500
iterations, five were stopped as too slow, and one died out. The numbers of
a world are averages over its last 200 iterations, as the thesis fixed it.

### The thesis fails

The six pairs whose unused links die, by the median age of their agents:

| who can cut a link | the dead leave to | with gifts | without gifts | older with gifts |
|---|---|---|---|---|
| nobody | anyone | 15.6 | 1.1 | yes |
| nobody | the nearest | 4.2 | 1.1 | yes |
| either end | anyone | 1.4 | 1.0 | yes |
| either end | the nearest | 1.1 | 1.3 | no |
| both ends | anyone | 1.1 | 1.5 | no |
| both ends | the nearest | 0.0 | 1.0 | no |

The world with gifts is older in three of the six pairs. The thesis needed
five, so it fails by its own line. Only the two pairs where nobody can cut
a link show a clear difference. In the other four the two ages are within
one and a half iterations of each other.

### Why the reasoning did not hold

The thesis rested on two steps, and neither held.

**"Without gifts nobody grows old."** Some do. In five of the six worlds
without gifts, 4% to 27% of the agents are older than 10 iterations. In
the world of seed 8117 one agent in twenty is older than 100, and its
oldest agent has lived about 374 iterations. The thesis named the way itself: an
agent stays in the world while a new link reaches it in every iteration. A
child of its own gives it one, and so does another agent's child that
links to it. Some agents keep that up for hundreds of iterations.

**"With gifts agents keep their links."** The brains hardly gift. In four
of the six worlds with gifts there are 0.006 to 0.017 gifts to an agent
and iteration: about one agent in a hundred gifts. The two worlds that are
clearly older with gifts are among these four (0.011 and 0.017). In them
41% and 49% of the agents are older than 10. If gifts kept those agents in
the world, each would need a gift across one of its links in every
iteration, which is more than ten times the gifts there are. And in the
two worlds with the most gifts (0.14 and 0.26 to an agent and iteration)
almost no agent is older than 10.

So in the two pairs that met the thesis's line, gifts are not shown to be
the cause. What differs there is how agents leave: fewer are cut off (0.11
and 0.15 of the agents in an iteration, against 0.34 and 0.36 without
gifts) and more starve (0.28 and 0.19 against 0.12 and 0.10). With one
world for each combination, this may be the seed and not the setting.

### Where unused links die: a rush

| seed | gifts | who can cut | the dead leave to | median age | older than 10 | older than 100 | newborn | cut off | starved | gifts | agents | fewest agents | richest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8113 | no | nobody | anyone | 1.1 | 13% | 1% | 38% | 0.34 | 0.12 | – | 4,434 | 758 | 0.7% |
| 8114 | no | nobody | the nearest | 1.1 | 16% | 0% | 42% | 0.36 | 0.10 | – | 2,655 | 103 | 10.5% |
| 8115 | no | either end | anyone | 1.0 | 17% | 1% | 40% | 0.31 | 0.15 | – | 4,001 | 1,441 | 0.8% |
| 8116 | no | either end | the nearest | 1.3 | 4% | 0% | 34% | 0.38 | 0.01 | – | 1,820 | 24 | 20.9% |
| 8117 | no | both ends | anyone | 1.5 | 27% | 5% | 39% | 0.26 | 0.17 | – | 3,074 | 2,281 | 1.3% |
| 8118 | no | both ends | the nearest | 1.0 | 0% | 0% | 40% | 0.46 | 0.00 | – | 1,629 | died out | 17.1% |
| 8119 | yes | nobody | anyone | 15.6 | 49% | 10% | 37% | 0.11 | 0.28 | 0.011 | 3,079 | 1,564 | 0.8% |
| 8120 | yes | nobody | the nearest | 4.2 | 41% | 12% | 33% | 0.15 | 0.19 | 0.017 | 5,028 | 4,214 | 3.8% |
| 8121 | yes | either end | anyone | 1.4 | 24% | 3% | 39% | 0.26 | 0.17 | 0.006 | 3,625 | 1,693 | 0.7% |
| 8122 | yes | either end | the nearest | 1.1 | 0% | 0% | 32% | 0.34 | 0.00 | 0.255 | 3,376 | 333 | 10.5% |
| 8123 | yes | both ends | anyone | 1.1 | 1% | 0% | 33% | 0.41 | 0.00 | 0.137 | 6,151 | 2,263 | 0.1% |
| 8124 | yes | both ends | the nearest | 0.0 | 4% | 2% | 93% | 0.02 | 0.91 | 0.013 | 6,169 | 5,930 | 2.9% |

*Cut off, starved and gifts are counted to an agent and iteration. "Fewest
agents" is the smallest number the world had in its last 200 iterations.
"Richest" is the richest agent's share of all tokens.*

- **Most agents live one iteration.** In eleven of the twelve worlds 32%
  to 42% of the agents are newborn in any iteration, and 11% to 46% are
  cut off from the largest piece and removed. In the two worlds with the
  game, played beside them, 4% and 5% are newborn and the median agent is
  29 and 41 iterations old.
- **Fewer are cut off as time goes by.** In all twelve worlds a smaller
  share of the agents is cut off in the last 200 iterations than in
  iterations 20 to 99. The share of agents older than 10 rose in all
  twelve as well: by more than two points in eight of them, and by less
  than half a point in the other four. This is what a pressure to stay
  connected should do. It is not shown that brains caused it.
- **Where the dead leave to the nearest, worlds boom and bust.** In four
  of those six worlds the richest agent holds 10% to 21% of all tokens,
  and the world fell to 333 agents or fewer at some time in its last 200
  iterations. One of the four died out at iteration 346. Where the dead
  leave to anyone, the richest agent holds 0.1% to 1.3% and no world fell
  under 758 agents.
- **One world is a relay.** In the world of seed 8124, 93% of the agents
  are newborn in every iteration, and 91 agents in 100 starve in it. Nearly
  every agent hands all its tokens to a child and is gone. Yet 2% of its agents
  are older than 100, and its oldest agent is as old as the world.
- **Cutting takes the place of dying unused.** In four of the eight worlds
  where a link can be cut, agents cut more than one link each in every
  iteration (1.1 to 2.0). In three of those four almost no link is left to
  die unused.

### Where no link dies unused: the world fills up and stops

| seed | gifts | who can cut | the dead leave to | played | agents | links to an agent | hold one token | births to 1,000 agents | median age |
|---|---|---|---|---|---|---|---|---|---|
| 8101 | no | nobody | anyone | all 500 | 6,888 | 14.8 | 94% | 0.3 | 392 |
| 8102 | no | nobody | the nearest | all 500 | 5,928 | 15.7 | 90% | 4.6 | 392 |
| 8103 | no | either end | anyone | stopped at 117 | 8,474 | 175.0 | 90% | 27.4 | 45 |
| 8104 | no | either end | the nearest | all 500 | 8,476 | 9.6 | 100% | 0.8 | 372 |
| 8105 | no | both ends | anyone | stopped at 274 | 7,951 | 89.9 | 94% | 1.6 | 160 |
| 8106 | no | both ends | the nearest | all 500 | 6,540 | 31.9 | 96% | 4.8 | 388 |
| 8107 | yes | nobody | anyone | all 500 | 6,149 | 38.4 | 94% | 0.5 | 392 |
| 8108 | yes | nobody | the nearest | stopped at 366 | 7,287 | 67.1 | 92% | 6.5 | 232 |
| 8109 | yes | either end | anyone | stopped at 167 | 8,845 | 63.3 | 93% | 17.2 | 64 |
| 8110 | yes | either end | the nearest | all 500 | 9,404 | 27.0 | 95% | 0.5 | 364 |
| 8111 | yes | both ends | anyone | stopped at 73 | 7,341 | 190.6 | 84% | 34.2 | 24 |
| 8112 | yes | both ends | the nearest | all 500 | 6,955 | 20.0 | 97% | 9.6 | 367 |

*Births are counted to 1,000 agents and iteration. A world that was
stopped is read over the last 200 iterations it had, and the two stopped
before iteration 200 over all of theirs, so their births include the
first rush.*

- **The tokens spread until nobody can afford a child.** Without the game
  nobody takes a token from anybody. Every birth splits a holding, and
  nothing brings tokens together again except the death of an agent. Over
  iterations 20 to 99, 88% to 98% of the agents already hold exactly one
  token. An agent that gives a child its last token starves.
- **So births stop, and with them everything else.** The seven worlds
  that played all 500 iterations have 0.3 to 9.6 births to 1,000 agents
  and iteration at the end. The worlds with the game have 46 and 47. With
  almost no births no brain changes, and almost no token moves. The
  median agent is 364 to 392 iterations old only because nothing has
  happened to it.
- **The links stay, and there are many.** The agents keep 10 to 191 links
  each, where the worlds with the game have 2.2 and 3.7. Letting agents cut
  links did not keep the worlds thin: the three densest worlds are all
  worlds where a link can be cut.
- **Five worlds grew too slow.** They were stopped at the limit of two
  hours. Four of the five are worlds where the dead leave to anyone.

### What this means for the two questions of the page

- **What is left of a world when the game is taken out?** Two things,
  and neither is like the worlds with the game. Where links stay, there is
  one burst of births and then a still world of poor agents. Where unused
  links die, there is a rush in which most agents live one iteration.
- **Is staying part of the largest piece enough of a pressure?** Where
  links stay it is almost no pressure: hardly anybody is cut off. Where
  unused links die it is heavy, and fewer agents are cut off as time goes
  by. But it rewards only one thing, a new link in every iteration.

### Is any of these worlds healthy?

No. The 18 worlds without the game that played to the end, and the two
worlds with the game, were each scored alone among the 82 living worlds of
round 3 by the notebook's six criteria of health: decentralised,
resilient, a space, diverse, uneven, and few tokens culled
([Round 3 of the screen](a-screen-of-random-worlds.md)). A score says how
many worlds a world does better than: 1 is the best, near 0 the worst. A
world's place says how many of round 3's 82 are healthier, plus one.

**One criterion cannot see these worlds.** The sixth criterion counts the
share of all tokens that are culled in a game. A world without the game
has no game. All its culls happen in the reproduction phase, the criterion
sees none of them, and so all 18 worlds get its best score. Read that way,
the world of seed 8123 would stand at place 2. But in that world 27% of
all tokens are culled in every iteration, more than in any game of any
world of round 3 (26% at most). So every world was scored a second time,
with the tokens culled in a whole iteration, both phases together. The
world of seed 8123 then stands at place 73.

The middle world of each kind, by the second score:

| kind of world | worlds | best place | middle place | decentralised | resilient | space | diverse | uneven | few culls |
|---|---|---|---|---|---|---|---|---|---|
| no link dies unused | 7 | 32 | 68 | 0.11 | 0.17 | 0.77 | 0.15 | 0.92 | 0.78 |
| unused links die | 11 | 45 | 61 | 0.42 | 0.13 | 0.44 | 0.29 | 0.92 | 0.30 |
| with the game | 2 | 42 | 57.5 | 0.17 | 0.21 | 0.44 | 0.30 | 0.58 | 0.76 |

- **The best world is a still one.** The world of seed 8101 stands at
  place 32. The two worlds with the game stand at 42 and 73. The worlds
  where unused links die stand between 45 and 73, and the relay of seed
  8124 comes last, at place 83, behind all of round 3.
- **The still worlds are wide, and their agents are alike.** Their
  networks are 2.7 to 4.6 times as wide as a random network of the same
  size, with a [dimension](measuring-space.md#three-ways-to-measure-a-networks-dimension "How fast the number of agents within a distance grows with the distance: as its square in a plane, its cube in space.") of 2.4 to 3.0, which gives them the best
  score for space. But nearly every agent holds one token and none has a
  child, which gives them the worst score for diversity.
- **The rush has no centre, and it is thin and wasteful.** The worlds
  where unused links die are the most decentralised of the three kinds.
  But with two to four links an agent they break easily, and in ten of the
  eleven, 5% to 27% of all tokens are culled in every iteration.
- **A network can look healthy while nobody in it lasts.** The world of
  seed 8123 scores well on five criteria: no [hub](measuring-networks.md#stars-and-hubs "An agent joined to far more agents than most; a star is a world held together by a single hub."), hard to cut, wide, a
  dimension of 2.8. A third of its agents are newborn in every iteration.
  Its shape is kept while its agents are replaced.

These worlds play 500 iterations and keep two worlds each, where round 3's
play 3,000 and keep six. The scores say how a world compares, not that it
would stay so.


### What this does not show

- **More than one world a combination.** Every difference between two
  settings stands on single worlds with seeds of their own. The pair
  without cuts, where gifts seemed to matter, is the plainest case.
- **Anything after iteration 500.** The share of old agents was still
  rising in most worlds where links die.
- **That the brains evolved.** Fewer agents were cut off late than early,
  but no brain of a later time was played against an earlier one.
- **What the dense worlds would have become.** The five stopped worlds
  are read over fewer iterations than the others.

### What could be asked next

1. **The pair without cuts, with more seeds.** Gifts off and on where
   nobody can cut a link and unused links die, several seeds each. It is
   the one place where the thesis looked right, and it stands on two
   worlds a side.
2. **Do the brains of the rush get better?** Play the brains of iteration
   500 against those of iteration 100 in a world where unused links die,
   as [eras](measuring-evolution.md#eras-contests-and-invasions-does-a-world-keep-getting-better "Brains of a world at two moments, its eras, played against each other: do the later ones win?") are played elsewhere. That would say whether "fewer cut
   off" is something the brains learned.
3. **A way for tokens to come together again.** The still worlds stop
   because a last token cannot be shared and nothing gathers tokens. A
   world without the game needs some other way to make an agent rich
   enough for a child, or its first burst is its last.
4. **The world of seed 8117, played longer.** Without gifts and without
   the game, a quarter of its agents are older than 10 and the share was
   rising. Does a lasting core form?
5. **A health score that counts every cull.** The criterion for culled
   tokens reads the game phase only. For worlds with the game that misses
   a part (in the two here, 2.1% and 1.8% of all tokens are culled in a
   game and 2.5% and 2.2% in a whole iteration). For worlds without the
   game it misses everything. Counting both phases for every world would
   mean scoring round 3 again, so it waits for the author's word.

<!-- runs E81 -->
> [!info]- The runs behind this page
> **26 runs.** Every condition below is run once for each of its seeds, for 500 iterations — or until its world dies out, or until 2 hours of playing have gone by: a world that slow stops as too slow. Every setting is that of the baseline **B1** (the algorithm exactly as a new run is offered it) unless the condition changes it ([At a glance](settings.md#at-a-glance)).
>
> - **no game: no link dies unused, no gifts, nobody cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = never; 10,000 tokens; seeds 8101. Run `B1-10000-302b80-s8101`.
> - **no game: no link dies unused, no gifts, nobody cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = never, `redistribution` = local; 10,000 tokens; seeds 8102. Run `B1-10000-ae09f8-s8102`.
> - **no game: no link dies unused, no gifts, either end cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = never, `link_cut` = either; 10,000 tokens; seeds 8103. Run `B1-10000-007cc4-s8103`.
> - **no game: no link dies unused, no gifts, either end cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = never, `link_cut` = either, `redistribution` = local; 10,000 tokens; seeds 8104. Run `B1-10000-7f569a-s8104`.
> - **no game: no link dies unused, no gifts, both ends cut, the dead leave to anyone** — changes `game` = off, `prune_after` = never, `link_cut` = both; 10,000 tokens; seeds 8105. Run `B1-10000-db7c9d-s8105`.
> - **no game: no link dies unused, no gifts, both ends cut, the dead leave to the nearest** — changes `game` = off, `prune_after` = never, `link_cut` = both, `redistribution` = local; 10,000 tokens; seeds 8106. Run `B1-10000-62b6d0-s8106`.
> - **no game: no link dies unused, gifts, nobody cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = never, `allow_gifting` = on; 10,000 tokens; seeds 8107. Run `B1-10000-0f657d-s8107`.
> - **no game: no link dies unused, gifts, nobody cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = never, `allow_gifting` = on, `redistribution` = local; 10,000 tokens; seeds 8108. Run `B1-10000-678672-s8108`.
> - **no game: no link dies unused, gifts, either end cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = never, `allow_gifting` = on, `link_cut` = either; 10,000 tokens; seeds 8109. Run `B1-10000-e144ac-s8109`.
> - **no game: no link dies unused, gifts, either end cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = never, `allow_gifting` = on, `link_cut` = either, `redistribution` = local; 10,000 tokens; seeds 8110. Run `B1-10000-5006a3-s8110`.
> - **no game: no link dies unused, gifts, both ends cut, the dead leave to anyone** — changes `game` = off, `prune_after` = never, `allow_gifting` = on, `link_cut` = both; 10,000 tokens; seeds 8111. Run `B1-10000-69262f-s8111`.
> - **no game: no link dies unused, gifts, both ends cut, the dead leave to the nearest** — changes `game` = off, `prune_after` = never, `allow_gifting` = on, `link_cut` = both, `redistribution` = local; 10,000 tokens; seeds 8112. Run `B1-10000-53bc75-s8112`.
> - **no game: unused links die, no gifts, nobody cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = reproduction; 10,000 tokens; seeds 8113. Run `B1-10000-4c4cca-s8113`.
> - **no game: unused links die, no gifts, nobody cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = reproduction, `redistribution` = local; 10,000 tokens; seeds 8114. Run `B1-10000-8a3510-s8114`.
> - **no game: unused links die, no gifts, either end cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = reproduction, `link_cut` = either; 10,000 tokens; seeds 8115. Run `B1-10000-69b7f4-s8115`.
> - **no game: unused links die, no gifts, either end cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = reproduction, `link_cut` = either, `redistribution` = local; 10,000 tokens; seeds 8116. Run `B1-10000-ed5694-s8116`.
> - **no game: unused links die, no gifts, both ends cut, the dead leave to anyone** — changes `game` = off, `prune_after` = reproduction, `link_cut` = both; 10,000 tokens; seeds 8117. Run `B1-10000-1677ef-s8117`.
> - **no game: unused links die, no gifts, both ends cut, the dead leave to the nearest** — changes `game` = off, `prune_after` = reproduction, `link_cut` = both, `redistribution` = local; 10,000 tokens; seeds 8118. Run `B1-10000-97259d-s8118`.
> - **no game: unused links die, gifts, nobody cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = reproduction, `allow_gifting` = on; 10,000 tokens; seeds 8119. Run `B1-10000-e9538a-s8119`.
> - **no game: unused links die, gifts, nobody cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = reproduction, `allow_gifting` = on, `redistribution` = local; 10,000 tokens; seeds 8120. Run `B1-10000-970e54-s8120`.
> - **no game: unused links die, gifts, either end cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = reproduction, `allow_gifting` = on, `link_cut` = either; 10,000 tokens; seeds 8121. Run `B1-10000-8d6c74-s8121`.
> - **no game: unused links die, gifts, either end cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = reproduction, `allow_gifting` = on, `link_cut` = either, `redistribution` = local; 10,000 tokens; seeds 8122. Run `B1-10000-095aad-s8122`.
> - **no game: unused links die, gifts, both ends cut, the dead leave to anyone** — changes `game` = off, `prune_after` = reproduction, `allow_gifting` = on, `link_cut` = both; 10,000 tokens; seeds 8123. Run `B1-10000-4999e3-s8123`.
> - **no game: unused links die, gifts, both ends cut, the dead leave to the nearest** — changes `game` = off, `prune_after` = reproduction, `allow_gifting` = on, `link_cut` = both, `redistribution` = local; 10,000 tokens; seeds 8124. Run `B1-10000-f5cd4c-s8124`.
> - **B1 with the game, for comparison** — changes nothing: B1 as it is; 10,000 tokens; seeds 8125 to 8126. Runs `B1-10000-s8125` … `B1-10000-s8126`.
>
> To make these runs again: `python3 gol_lab.py run E81`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each run writes its settings, seed and engine version beside its frames, in `GraphOfLifeRuns/<run>/meta.json` and `provenance.json`.
<!-- /runs -->

## How it was read

- **The thesis.** Twelve of the 24 worlds have unused links that die. They
  are six pairs that differ in gifts alone. In each pair the world whose
  agents are older, by the median, is noted.
- **Every world.** Whether it lived, died out or was stopped as too slow;
  its agents, links, births and culled agents; the links cut by choice and
  the links that died unused. Added when the worlds were read, with no line
  drawn: the shares of agents that are newborn, older than 10 and older
  than 100 iterations, the share that holds exactly one token, the gifts,
  and the same counts over iterations 20 to 99.
- **Every setting.** Its values against each other, over the worlds that
  share it, for the worlds where links die and the worlds where they stay
  apart.

## Where to go next

- [The settings](settings.md#game): the three new rules, one by one.
- [Agent islands: does one island take the world?](agent-islands.md): the
  other new kind of world, planned the same day.
- [Where the search stands](where-the-search-stands.md): what the notebook
  has found so far, and what is asked next.

## How this was made

The plan is `book/experiments/E81.json`, written by
`research/nogame/design.py`. The note on 60 links to an agent is from a
40-iteration check of all 24 combinations on the tests' world of 3,000
tokens, made while the settings were built; it is no run of the notebook.

Every number of the result is made by `python3 research/nogame/e81.py`,
which reads the runs' statistics and [frames](runs-and-records.md#what-a-run-records "A whole world as a run records it after one phase: every agent, its tokens and connections.") and writes `e81.json` beside
it. The health of the worlds is scored by
`python3 research/nogame/health81.py`, which writes `health81.json`.

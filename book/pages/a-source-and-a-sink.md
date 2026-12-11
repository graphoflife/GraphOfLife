# A source and a sink

> [!question] Questions of this page
> - What would a world be like with a flow running through it, as sunlight
>   runs through the Earth?
> - Where could [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") enter a world that grows and dies, and how could they
>   leave, with no number set by hand but the flow itself?
> - What should form in such a flow, and how would we see it?

## In short

Every world of this notebook is closed: its tokens are a fixed sum, and its
[game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") spreads them like heat towards an even rest. Life on Earth feeds on a
flow instead: energy that arrives concentrated from the Sun and leaves spread
out. This page plans a world with a flow. Tokens enter at one [node](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions."), the
source, which stays with its place and passes to a [neighbour](the-world.md#the-network "An agent joined to another by a connection.") only when that
place dies; and every agent pays one token an [iteration](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game."), which leaves the
world. The inflow then takes the place of the total tokens as a world's one
number: a world fed *J* tokens an iteration holds, on average, *J* agents. It
would be tried on three of round 3's candidate worlds, in the local world of
[Local rules only](local-rules-only.md), each fed as many tokens an iteration
as it held agents when closed. The draft thesis: the open world arranges
itself around its source, with tokens, births and the turnover of [brains](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.")
falling away from it, and holds together, since a piece cut off from the
source runs down and dies.

> [!note] Played and read on 11 December 2026: the thesis fails
> Two of the three worlds fed at one node lost their source and died out;
> the third formed no gradient. But the larger finding is that every world,
> the closed ones too, broke into dust: agents alone, without a link. A
> newborn's one link, to its parent, lapses when nobody stakes across it, and
> without the cull nothing removes the lone child. Closed worlds fill with
> lone agents holding a token or two; open worlds become a rush of short
> lives. The cull is what holds round 3's worlds together, and a flow cannot
> be tested in this local world ([What happened](#what-happened)).

## Why a flow

Order can grow where a flow runs through, as on Earth
([Why life is possible](physical-inspiration.md#why-life-is-possible-a-flow-of-low-entropy));
a Graph of Life world has the conservation, not the flow.

The same sum can be done for tokens, as an analogy only. A token that enters
at one node and leaves from any of *N* agents arrives at a known place and
leaves from one of *N*. In the language of information, it leaves carrying
ln *N* more uncertainty about where it is than it brought: for a world of
1,900 agents, about 7.5 nats, or 11 bits, a token. Tokens are not energy, and
this is not heat. But it says what an open world would export: knowledge of
where its tokens are.

## Where a source could sit

A world of Graph of Life has no fixed places. Nodes are born and die, and the
world has no coordinates. So where should tokens come in?

1. **Everywhere.** The engine can do this now:
   [`tokens_created_per_phase`](settings.md#tokens_created_per_phase) adds
   tokens to the pool at every [cleanup](one-iteration.md#cleanup "The end of every phase: only the largest connected piece of the network lives on, and the tokens of the dead are shared out."), dealt out like an [estate](measuring-lives.md#the-estate-of-the-dead "The tokens a dead agent leaves, and who gets them."). A flow
   without a place makes no gradient. It is kept below as a control.
2. **At the oldest living agent.** The source would jump across the world
   whenever the oldest died, and finding the oldest means looking at every
   agent at once. Not local.
3. **Where the world began.** The [founders](rules-in-detail.md#the-starting-ring "One of the agents a world starts with, each holding the same tokens, on a ring with a few shortcuts.")' ring does not last: its nodes die
   like any others ([A beginning](physical-inspiration.md#a-beginning)), and
   without coordinates "near where it began" means nothing once they are gone.
4. **On a node that stays a node.** The source starts on the first founder's
   node, and stays with that node, whoever holds it: a node keeps its id when
   it is taken. Only when the node itself dies does the source pass, to the
   living neighbour that holds the most tokens. It is local, and has no number
   in it. **This is the plan's choice.**
5. **On a star that is no agent.** A node outside the game, which never dies,
   with agents linked to it. It is physics' cleanest picture, but a node that
   cannot be staked on, starve or be mended would need an exception in almost
   every rule.
6. **On several nodes.** How many would be a number to choose; it is left for
   later.

The tokens land on the source node at the start of every phase, before
anyone looks, so its holder sees them and stakes them. That holder will be by
far the richest agent of its world. In [seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") 3026, fed 938 tokens a phase where
the median agent holds 9, it could take every neighbour's node in every game,
and its neighbours will fight for its own. A line that holds the source may
hold it long, as a hub's place was handed down in [B1](b1-and-b2.md "The first baseline: the algorithm exactly as a new run is offered it.")
([How a star is handed down](b1-lives-and-wealth.md#how-a-star-is-handed-down)).

## What a sink could be

What comes in must leave somewhere, or the tokens pile up for ever. Again,
without a number set by hand:

1. **Every agent pays one token an iteration, and the token leaves the
   world.** Living costs a token, as a body radiates heat: everywhere, all the
   time. An agent that cannot pay starves. The payment falls after the game,
   so a newborn plays one game before it first pays. **This is the plan's
   choice.**
2. **Every link costs one token an iteration, and the token leaves.** Upkeep
   paid for links already exists ([`link_upkeep`](settings.md#link_upkeep));
   its token could leave the world instead of going to the link's other end
   or the estate ([`upkeep_to`](settings.md#upkeep_to)). Then the network
   itself, the world's space, would be what the flow pays for. But brains
   choose which links to pay for. Where a used link needs no payment
   (`paid_or_used`), payments may fade away and the tokens pile up; only where
   every link must be paid (`paid_only`) is the sink sure. And an agent with no
   link pays nothing, so an island of one never runs down. For a world that
   already pays upkeep, it is one setting changed.
3. **Friction.** A token is lost on every link a stake crosses: the flow
   dissipates where tokens move. It changes the game itself, since staking on
   a neighbour would cost.
4. **The estates of the dead leave**, instead of being shared out. Then the
   sink is death. In round 3's worlds only the culled leave an estate, so the
   sink would be the cull, which acts on a whole world at once.
5. **At the edge.** Tokens leave only from agents with one link, as a planet
   radiates from its surface. A sink only where the world thins out: it is
   contrived.

Why the first?

- **It is everywhere**, as the Earth radiates from all of itself.
- **It gives an open world one law.** In every phase, the tokens a world holds
  change by what comes in less what is paid. Over a long stretch the tokens
  held stop growing, so the agents, each paying a token an iteration, average
  as many as the tokens fed in an iteration. A world fed *J* tokens an
  iteration holds *J* agents on average. The inflow replaces the total tokens
  as the world's one number, and the world's size follows from it, with
  nothing tuned.
- **A piece cut off from the source runs down.** Each of its agents loses a
  token an iteration and none comes in, so the piece dies by itself. The
  islands that pieces living on would leave in a closed world
  ([Local rules only](local-rules-only.md#in-short)) have a local death
  here: the sink is a grave that needs no cull.
- **It needs no new output from the brain**, so it can be added to any world
  of round 3 as it was drawn.

Its price: an agent left with a single token after a game pays it and
starves, and a child born with one token must win another in its first game
or die. An open world will be one of fewer, richer agents than its closed
self, gathered where the tokens are.

## The world's one number

Today a world's one number is its total of tokens: 30,000 in round 3. In an
open world it is the inflow: *J* tokens an iteration, half of them at the
start of each phase. How should it be chosen, without tuning it?

The plan's answer: **feed each world as many tokens an iteration as it held
agents when it was closed.** Seed 3026 held a median of 1,876 agents in its
round-3 run, from iteration 500 on, so it is fed 938 tokens a phase. Then the
open world can hold about as many agents as the closed one. How many tokens it
holds at once is left to emerge.

<!-- table localrules/flow -->
| world | agents | links per agent | tokens per agent | tokens a game's cleanup shares out | inflow a phase, to feed as many agents | hours for 3,000 iterations |
|---|---|---|---|---|---|---|
| [s3026](run:B1-30000-d6955f-s3026) | 1,876 | 3.33 | 16.0 | 9.7% | 938 | 1.6 |
| [s3004](run:B1-30000-7d5208-s3004) | 1,610 | 5.79 | 15.7 | 0.09% | 805 | 0.6 |
| [s3080](run:B1-30000-625bc7-s3080) | 1,900 | 3.36 | 14.0 | 1.4% | 950 | 0.8 |
<!-- /table -->

The flow is not large for every world. In seed 3026 a game's cleanup already
shares out 9.7% of all the tokens, the estates of the agents it culls: about
2,900 tokens a game, more than the 1,876 an iteration the flow would bring. In
seed 3004, which barely culls, the cleanup shares out 0.09%, and the flow
would be about sixty times as large.

## The experiment

### Three worlds

The worlds are the three of
[How far does a difference travel?](how-far-does-a-difference-travel.md):
seeds 3026 and 3004, whose rules would keep a [light cone](a-world-as-a-wolfram-model.md#past-light-cones "Everything that could have had an effect on an agent by now (its past cone), or that it can affect (its future one)."), and seed 3080, whose
agents jump to strangers. A source's gradient may wash out through such long
links.

### Three conditions

1. **The local world, closed:** the control, played as condition 4 of
   [Local rules only](local-rules-only.md#in-short).
2. **The local world, open:** the source on a node, fed *J* tokens an
   iteration, and every agent paying a token an iteration.
3. **The same flow, spread everywhere:** the same inflow dealt out over every
   agent, as `tokens_created_per_phase` deals it now, with the same sink. It
   is not local, by design: it tells what the place adds to the flow.

Each starts as its closed control did: the same founders, seed and 30,000
tokens. Each is played for 3,000 iterations and recorded as round 3 recorded
its worlds, with every agent's decisions.

An open world holds as many tokens as it comes to hold. Should its mean
holding settle more than a fifth away from 30,000, a closed world with that
many tokens is played beside it, so that open and closed are also compared at
the same mean tokens.

### What is measured

- **Distance from the source**, for every agent in every recorded frame, by
  walking the network outward from the source node.
- **Profiles by distance,** over iterations 500 to 3,000: how many agents
  stand at each distance; their tokens, their ages; births and deaths per
  agent; the share of nodes taken in a game, which is how fast brains turn
  over; how many kinds of brain there are; and the health of the network
  there: links per agent, and the share of agents in the
  [2-core](measuring-networks.md#core-trees-and-leaves).
- **The outward flow:** the net tokens that cross from each distance to the
  next in a game, read from the stakes recorded with each frame. It must
  balance what the agents beyond pay.
- **What lasts in the flow.** Channels: the links that carry most of the
  outward flow, and how many of them still do fifty games later, against the
  same flow shuffled among the links at each distance. The source's dynasty:
  how long one line of descent holds the source node. Beats: peaks in the
  [power spectrum](statistics.md#the-power-spectrum-of-a-time-series) of
  the tokens at each distance, against a random walk's.
- **The books and the size:** the tokens that come in and go out in every
  phase; the agents against *J*; the tokens held; the moves of the source.
- **Health and evolution**, as round 3's worlds were read, against the closed
  control: the six criteria of [Which worlds are healthy?](which-worlds-are-healthy.md)
  and the generations, heredity and late novelty of
  [Candidates for open-ended evolution](candidates-for-open-ended-evolution.md).

## What we expect

**A gradient.** Tokens should leave the source as warmth leaves a stove in a
cold room: richest near it, poorer with every step, since every agent on the
way pays away a token an iteration. Births need tokens, so most children
should be born near the source.

**A world shaped by its sun.** Agents too far away to be fed starve, so the
world should gather round the source, as large as *J* tokens can feed.

**A wind of brains.** A node taken copies its winner's brain, and the rich
near the source take nodes in every game. Brains should turn over fastest
near the source, and lines of descent should spread outward from it.

**No islands.** A piece cut off from the source loses a token per agent an
iteration and gains none, so it dies. The open world should stay in one piece,
where the closed local world is expected to break into islands that never die.

**Against.** The source's holder may take every node near it in every game and
copy one brain over the whole neighbourhood: a monoculture at the centre,
however fast it turns over. A world whose agents jump to strangers may wash
its gradient out through long links. And whether a flow makes evolution last
longer, which is why the notebook asks, the thesis leaves open: the
measurements above will say.

<!-- thesis E82 -->
> [!quote] The thesis of Experiment 82, written down before any of its runs existed
> **The claim.** A world fed at one node and drained everywhere arranges itself around its source, and holds together. Tokens, births and the turnover of brains are highest near the source and fall away from it, and the world stays in one piece without any cull, since a piece cut off from the source runs down and dies.
>
> **Why it would be so.** The game spreads tokens as heat spreads, from where they are many to where they are few, and every agent on the way pays away a token an iteration, so fewer reach the edge. Births need tokens, so they follow them. A node taken copies its winner's brain, and the rich near the source take nodes in every game. A piece cut off from the source loses a token per agent an iteration with none coming in, so it starves, while in the closed local world an island that holds a token can never die. Against this, the source's holder may copy one brain over its whole neighbourhood, and a world whose agents jump to strangers (seed 3080) may wash its gradient out through long links.
>
> **It holds if:** Three worlds of round 3 (seeds 3026, 3004, 3080), each with its drawn rules made local (no cull, estates to the nearest living) and played from its own founders for 3,000 iterations: closed; fed at one node with tokens_created_per_phase equal to half the agents it held in round 3 (938, 805, 950) and every agent paying a token each game; and the same inflow dealt out to everyone with the same sink. The thesis holds if, over iterations 500 to 3,000, in at least two of the three worlds fed at one node, all of: (1) the median agent within two steps of the source holds at least three times the tokens of the median agent eight steps away or more; (2) births per agent within two steps are at least twice those eight steps away or more; (3) the share of nodes taken in a game is higher within two steps than at any greater distance; (4) the largest piece holds at least 90% of the agents in every game.
>
> **It fails if:** In two of the three worlds fed at one node the ratio of (1) is below 1.5, so that no gradient forms; or the world breaks into pieces, its largest holding less than 90% of the agents in a tenth of the games or more; or it dies, its agents falling to 20, or its source lost with no neighbour to pass to. Reported beside it, with no line drawn: the same readings in the worlds fed everywhere, the closed worlds' pieces, the tokens held, health among round 3's worlds, and later brains against earlier ones.
<!-- /thesis -->

## What has to be built first

> [!note] Built on 3 December 2026
> Steps 2, 3 and 4 below were built: the settings `source`, `sink` and
> `cull`, and books that add up what came in and went out. Step 1 is played
> as two of its three rules (see Experiment 82 below). Steps 5 and 6, the
> measures and the viewer, wait for the runs.

1. **The local world** of [Local rules only](local-rules-only.md), which is
   also the closed control. In a world with the cull and a share-out over
   everyone, the estates of the dead would land anywhere at once, and wash any
   gradient out.
2. **The source:** a new setting, off by default. Its inflow is
   `tokens_created_per_phase`, which exists; with the source on, those tokens
   land on the source node at the start of every phase instead of joining the
   pool. The source starts on the first founder's node, stays with its node,
   and passes to the richest living neighbour when its node dies. Where it is
   goes into every frame and the statistics. A source whose node dies with no
   living neighbour is lost, and that is recorded too.
3. **The sink:** a new setting, off by default. After every game, every agent
   pays one token, which leaves the world; one left with none has starved.
   [`buy_life`](settings.md#buy_life) already takes a token an iteration from
   the old; the sink takes it from everyone, and sends it away instead of into
   the estate.
4. **The books.** Every phase's statistics gain the tokens that came in and
   went out. The lab's checks that a world's tokens add up must check an open
   world's books instead: what it held, plus what came in, less what went out.
5. **The measures** above: distances from the source in every frame, the
   outward flow from the recorded stakes, channels, the dynasty and beats.
6. **In the viewer:** the source marked, and the agents coloured by their
   distance from it.

The names need care: `token_colours`, reserved in `research/strains.md`, is
the other road to a gradient, tokens with a quality, and is not this.

## Experiment 82: how it is played

<!-- experiment E82 -->

On 10 December 2026 the plan became Experiment 82. The source, the sink and
the switch that lets cut-off pieces live on (`cull` = off) were built on
3 December. Three things differ from the plan above:

- **The local world is two of its three rules.** Every world plays with no
  cull and with each estate flowing to the nearest living agent. The third
  rule, a random stream of each agent's own, is not built. It changes the
  luck of the draw, not where tokens go, so it cannot make or hide a
  gradient.
- **The closed control is played here**, in the same three worlds, since
  [Local rules only](local-rules-only.md) was never played.
- **The choices were taken as the plan proposed them,** the author having
  asked for the work to go on on its own: one source node, every agent
  paying one token a game, an inflow of half the agents each world held in
  round 3 in each phase (938, 805, 950), and the local world.

Nine runs, three in each world, each from the world's own founders and seed,
for 3,000 iterations: closed; fed at one node; fed the same tokens dealt out
to everyone, with the same sink. Every agent's decisions are recorded, as
in round 3. The plan asks for no contests of later brains against earlier
ones: they would make the experiment last two days. If the worlds call for
them, they are played afterwards as trials.

<!-- runs E82 -->
> [!info]- The runs behind this page
> **9 runs.** Every condition below is run once for each of its seeds, for 3,000 iterations — or until its world dies out, or until 8 hours of playing have gone by: a world that slow stops as too slow. Every setting is that of the baseline **B1** (the algorithm exactly as a new run is offered it) unless the condition changes it ([At a glance](settings.md#at-a-glance)).
>
> - **s3026 closed** — the settings of world 26 of [Experiment 40](a-screen-of-random-worlds.md#the-worlds-of-round-3) (seed 3026), as drawn but with `cull` = off, `redistribution` = local; 30,000 tokens; seeds 3026. Run `B1-30000-2828dc-s3026`.
> - **s3026 open: fed at one node** — the settings of world 26 of [Experiment 40](a-screen-of-random-worlds.md#the-worlds-of-round-3) (seed 3026), as drawn but with `cull` = off, `redistribution` = local, `sink` = agents, `source` = node, `tokens_created_per_phase` = 938; 30,000 tokens; seeds 3026. Run `B1-30000-ab3230-s3026`.
> - **s3026 fed everywhere** — the settings of world 26 of [Experiment 40](a-screen-of-random-worlds.md#the-worlds-of-round-3) (seed 3026), as drawn but with `cull` = off, `redistribution` = local, `sink` = agents, `tokens_created_per_phase` = 938; 30,000 tokens; seeds 3026. Run `B1-30000-671377-s3026`.
> - **s3004 closed** — the settings of world 4 of [Experiment 40](a-screen-of-random-worlds.md#the-worlds-of-round-3) (seed 3004), as drawn but with `cull` = off, `redistribution` = local; 30,000 tokens; seeds 3004. Run `B1-30000-d6f2e1-s3004`.
> - **s3004 open: fed at one node** — the settings of world 4 of [Experiment 40](a-screen-of-random-worlds.md#the-worlds-of-round-3) (seed 3004), as drawn but with `cull` = off, `redistribution` = local, `sink` = agents, `source` = node, `tokens_created_per_phase` = 805; 30,000 tokens; seeds 3004. Run `B1-30000-227846-s3004`.
> - **s3004 fed everywhere** — the settings of world 4 of [Experiment 40](a-screen-of-random-worlds.md#the-worlds-of-round-3) (seed 3004), as drawn but with `cull` = off, `redistribution` = local, `sink` = agents, `tokens_created_per_phase` = 805; 30,000 tokens; seeds 3004. Run `B1-30000-ad14ee-s3004`.
> - **s3080 closed** — the settings of world 80 of [Experiment 40](a-screen-of-random-worlds.md#the-worlds-of-round-3) (seed 3080), as drawn but with `cull` = off, `redistribution` = local; 30,000 tokens; seeds 3080. Run `B1-30000-de3581-s3080`.
> - **s3080 open: fed at one node** — the settings of world 80 of [Experiment 40](a-screen-of-random-worlds.md#the-worlds-of-round-3) (seed 3080), as drawn but with `cull` = off, `redistribution` = local, `sink` = agents, `source` = node, `tokens_created_per_phase` = 950; 30,000 tokens; seeds 3080. Run `B1-30000-06fd79-s3080`.
> - **s3080 fed everywhere** — the settings of world 80 of [Experiment 40](a-screen-of-random-worlds.md#the-worlds-of-round-3) (seed 3080), as drawn but with `cull` = off, `redistribution` = local, `sink` = agents, `tokens_created_per_phase` = 950; 30,000 tokens; seeds 3080. Run `B1-30000-45097a-s3080`.
>
> To make these runs again: `python3 gol_lab.py run E82`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each run writes its settings, seed and engine version beside its frames, in `GraphOfLifeRuns/<run>/meta.json` and `provenance.json`.
<!-- /runs -->

## What happened

Eight of the nine worlds were played to the end. The ninth, seed 3080
closed, stopped as too slow at iteration 2,625, when it had used its
budget (its 24,668 lone agents made every iteration slow); it is read to
there, and it is like the other closed worlds. All numbers are over
iterations 500 to the end, as the thesis fixed it.

### The thesis fails

| world fed at one node | what became of it | tokens near the source over tokens 8 steps away (3 needed) | births near over far (2 needed) | nodes taken most often near the source | agents in the largest piece |
|---|---|---|---|---|---|
| s3026 | source lost at iteration 7; died out at iteration 165 | – | – | – | – |
| s3004 | lived 3,000 iterations | 1.14 | 1.27 | no: 56% near, 63% three steps away | 0.4% |
| s3080 | source lost at iteration 147; died out at iteration 213 | – | – | – | – |

Two of the three worlds fed at one node died, and the third formed no
gradient and broke into pieces. The thesis fails by all three of its lines.

### How the sources were lost

Both sources were lost the same way. The agent on the source node had come
to have a single neighbour. In one reproduction it put every token it held
into one child and handed its one neighbour over to that child. It was left
with no tokens and no neighbour, and starved. The rule built for the source
passes it only to a living neighbour of the dying node, and there was none.
The child that had just received every token was not one: it was linked to
the neighbour, not to its parent.

So the two deaths say more about the rule as built than about a flow. The
thesis counted a lost source as a death, and its line stands. But a source
that follows the tokens (to the agent the dying holder gave the most) would
not have been lost here.

### Every world became dust

The surprise is not the source. Every world, the closed ones too, broke
into dust: agents alone, without a single link.

| world | agents | links an agent | tokens an agent | agents in the largest piece | births an agent in a reproduction | starved in a game |
|---|---|---|---|---|---|---|
| s3026 closed | 14,561 | 0.001 | 2.1 | 0.01% | 0 | 1 |
| s3004 closed | 27,787 | 0.000 | 1.1 | 0.004% | 0.006 | 0 |
| s3080 closed (to iteration 2,625) | 24,668 | 0.001 | 1.2 | 0.008% | 0.09 | 17 |
| s3004 fed at one node | 1,088 | 0.010 | 16.7 | 0.4% | 0.75 | 544 |
| s3026 fed everywhere | 1,835 | 0.005 | 13.8 | 0.1% | 0.89 | 1,627 |
| s3004 fed everywhere | 1,481 | 0.043 | 6.2 | 0.3% | 0.77 | 678 |
| s3080 fed everywhere | 1,624 | 0.118 | 4.9 | 0.4% | 0.47 | 366 |

Why? A newborn starts with one link, to its parent. In these worlds a link
that nobody stakes across in a game lapses (`prune_after` = blotto). In
round 3 the cull then removes the child, now cut off from the largest piece.
Here there is no cull, so the child lives on alone. In the closed world of
seed 3004, 96% of the agents had no link at iteration 100, 99% at iteration
500, and none at iteration 2,000. In most worlds the dust forms within 25 to
50 iterations; in seed 3004 fed at one node, by iteration 1,000.

A closed world of dust is still. An agent alone holds its own node, cannot
be staked on, and keeps what it has. Its children start alone too. So the
world fills with lone agents until each holds one or two tokens and births
all but stop: 14,561 to 27,787 agents for 30,000 tokens, where round 3's
same worlds held about 1,600 to 1,900.

An open world of dust is a rush. Every agent pays a token a game, and an
agent alone cannot win one in the game. So a
quarter to nine tenths of the agents starve in every game, and about as many
are born in every reproduction: lives are short. The size the plan foresaw holds where the flow is dealt out to
everyone: fed *J* tokens an iteration, the worlds held 1,835, 1,481 and
1,624 agents for *J* of 1,876, 1,610 and 1,900.

### What it means

- **The cull is what holds round 3's worlds together.** It removes every
  agent whose links lapse. Without it, nothing joins two pieces again
  (as [Local rules only](local-rules-only.md) expected), and links lapse
  faster than pieces can last. The local world of that page, played here as
  the closed control, is not islands but dust.
- **A flow cannot be tested in this local world.** A gradient needs a
  network to run along, and here there is almost none after the first
  hundreds of iterations.
- **Not scored:** health among round 3's worlds needs a network to read, and
  contests of later brains against earlier ones need longer lives, or a
  world where anything still happens. Neither is played.

## What it would cost

In round 3 the three worlds took 3.1 hours of one worker for 3,000 iterations:
1.6 for seed 3026, 0.6 for seed 3004 and 0.8 for seed 3080. An open world fed
as many tokens as its closed self held agents should hold about as many and
cost about as much: about three worker-hours a condition, and twice that with
the flow spread everywhere
([What a simulation costs](runs-and-records.md#what-a-simulation-costs)). The
closed controls are those of Local rules only; closed worlds at the open
worlds' mean tokens, if they are needed, cost about as much again. Each
condition fills about 2.3 GB of disk.

## Choices for the author

> [!note] After Experiment 82 (11 December 2026)
> Two new choices, if the flow is to be tried again:
>
> - **A source that follows the tokens.** When its node dies, the source
>   passes to whoever the dying holder gave the most in its last phase (a
>   child it invested in, or its estate's heir), and only then to its richest
>   neighbour. It has no number in it.
> - **A world that keeps a network without the cull.** Links that never lapse
>   unused (`prune_after` = never, as in
>   [A world without the game](a-world-without-the-game.md)), or a child
>   always linked to its parent's neighbours (`birth_links`), or the cull kept
>   only for agents that hold nothing. Each keeps the flow local.
>
> The six choices below were taken as proposed for Experiment 82.

1. **The sink:** every agent pays, as proposed; every link pays; friction;
   estates that leave; or tokens that leave at the edge.
2. **The source:** one node that stays a node, as proposed; its whole
   neighbourhood; several nodes; or a star that is no agent.
3. **The inflow:** as many tokens an iteration as the closed world held
   agents, as proposed; or a round number, set as the total is set today.
4. **The world:** the local world, as proposed, or each world's own rules,
   whose cull and share-out would carry the tokens of the dead anywhere at
   once.
5. **The floor of 10,000 tokens.** An open world holds what it holds. Should
   one settle below 10,000 tokens, it could be played again with more inflow.
6. **Tokens with a quality** instead (`research/Research.md`, §4.3): a fresh
   token becomes spent when used, and only slowly fresh again, so the count is
   conserved but the quality is not.

## Where to go next

- [Local rules only](local-rules-only.md): the local world this flow runs
  through, and the islands it would leave without one.
- [How far does a difference travel?](how-far-does-a-difference-travel.md):
  the light cone of the same worlds.
- [Physical inspiration](physical-inspiration.md#why-life-is-possible-a-flow-of-low-entropy):
  why a flow of low entropy makes life possible.
- [Where tokens flow](b1-the-game-and-its-flows.md#where-tokens-flow): the game as a random walk of
  tokens, the closed world's heat.

## How this was made

Experiment 82 is read by `python3 research/source/e82.py`, which writes
`research/source/e82.json`: from every frame of every world after iteration
500, the distance of each agent from the source (in links, breadth first),
tokens, births and nodes taken by distance, and the largest piece after each
game; from each run's statistics, the medians of the second table. The causes
told in [How the sources were lost](#how-the-sources-were-lost) and
[Every world became dust](#every-world-became-dust) were read from single
frames: the births, hand-overs and lapsed links each frame records.

Before the runs, the sizes, holdings, shares and times of
the three worlds come from their own statistics in round 3 (`stats.jsonl`,
from iteration 500 on for sizes and holdings, the whole run for the time),
and the inflow is half the median number of agents, rounded. To make the
table again: `python3 book_figures.py localrules`
(`book_chapters/localrules.py`). The working notes are in `research/Plans.md`,
under *A source and a sink*.

## How our view changed

- **11 December 2026, later: the last world read.** Seed 3080 closed
  stopped as too slow at iteration 2,625 and was read to there: dust like
  the other closed worlds (24,668 agents, 0.001 links an agent). Nothing
  else changed.
- **11 December 2026: played and read.** The thesis fails: two of three
  sources were lost, by a flaw of the rule that passes a source on, and the
  third world formed no gradient. Every world, closed or open, became dust,
  since a newborn's link lapses unused and no cull removes the lone child.
  The flow waits for a world that keeps a network without the cull.

- **10 December 2026: to be played.** The plan became Experiment 82, with
  its thesis as drafted and the choices as proposed. The closed control is
  played beside it, and the local world has no random streams of its own.

- **11 November 2026.** Moved from Space and [dimension](measuring-space.md#three-ways-to-measure-a-networks-dimension "How fast the number of agents within a distance grows with the distance: as its square in a plane, its cube in space.") to Does evolution keep
  going?. It is the open-economy plan of the evolution track: a closed,
  zero-sum game is one of the candidate reasons why evolution levels off, and a
  world with a flow is the change of structure the notebook turns to if no
  change of settings lifts the plateau. The plan itself is as it was.

<!-- turns -->
---

← [Stakes pooled by family](stakes-pooled-by-family.md) · [Does evolution keep going?](../README.md#does-evolution-keep-going) · [Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md) →

**Also about:** [Space and dimension](../README.md#space-and-dimension), [Changing the rules](../README.md#changing-the-rules).

> [!info]- Pages that link here (10)
> [What this notebook is about](what-this-notebook-is-about.md) · [Where the search stands](where-the-search-stands.md) · [Round 4: an open round of random worlds](round-4-an-open-round.md) · [Physical inspiration](physical-inspiration.md) · [Local rules only](local-rules-only.md) · [How far does a difference travel?](how-far-does-a-difference-travel.md) · [Why does evolution level off?](why-does-evolution-level-off.md) · [Every simulation: what was run, and what was measured](every-simulation.md) · [Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md) · [Designing for open-ended evolution](designing-for-open-ended-evolution.md)
<!-- /turns -->

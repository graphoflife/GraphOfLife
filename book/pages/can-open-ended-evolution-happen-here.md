# Can open-ended evolution happen here at all?

> [!question] Questions of this page
> - What exactly would it mean that [open-ended evolution](measuring-evolution.md#what-would-count-as-open-ended-evolution "Evolution that keeps producing new things without end, not only up to a plateau.") cannot happen in Graph of Life?
> - What can be proven about it now, for which [settings](settings.md "One number or switch of a run's rules, fixed before it starts.")?
> - What is only a guess, and how could it be shown wrong?
> - Where would a proof have to stop?

## In short

The author asked on 10 December 2026: since no world has shown open-ended
evolution, try to prove that none can, first for simple settings, and where
a proof is out of reach, make a well-founded guess, the way mathematicians
held the Riemann hypothesis long before anyone could prove it.

A proof for every combination of settings is out of reach: there are about
3 × 10¹¹ combinations of the switches alone, and a world is too complicated
to solve. What can be done is a ladder. Each rung is a statement that holds
for a stated set of rules, proven or measured, and together they say why
evolution stops here and where it might not.

The rungs are climbed from the simplest worlds up, simplest meaning the
fewest lines of the [engine](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") a combination of settings runs (the author's rule
of thumb). **Without the [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone."), no line can gain**: where [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") pass only
from parent to newborn, every line keeps forever the tokens its [founder](rules-in-detail.md#the-starting-ring "One of the agents a world starts with, each holding the same tokens, on a ring with a few shortcuts.") had.
**Under the lottery, every line's tokens settle for good**: the fair bet,
followed over time, is a bounded martingale, so every line ends holding a
fixed amount. Four more rungs stand. **A finite world must repeat**, so open-ended evolution
can only mean evolution that goes on for longer, and grows richer, the larger
the world is. **Under the lottery no way of staking wins or loses tokens on
average**, whatever everyone else does, so selection on staking can only see
risk and the number of [nodes](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") held. **A line that its brain does not help
changes at the rate of [mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.")**, and the lines that last in recorded worlds
change at that rate or more slowly. **A brain is a fixed function of a fixed
size**, so anything that grows without bound would have to grow in groups of
agents, and the game as it stands gives a group nothing for being a group.

From these comes the guess, written so that round 4 can refute it: in every
combination of the present settings, later brains stop beating earlier ones
within a time that grows slowly with the size of the world, and from then on
the lines that last change no faster than chance. Every rung rests on
assumptions: a fixed brain, no memory beyond [messages](rules-in-detail.md#messages "Numbers an agent writes to itself and to each neighbour every phase, which their brains read."), a closed economy, a
contest that does not pay for size. Each of these can be switched off, and
each is a place to look next.

## What would have to be disproved

"Open-ended evolution" is used in many ways. Three can be measured here, and
the notebook already measures them in part:

1. **Later beats earlier, without end.** Brains of a later time, played
   against those of an earlier time in the same world, win more often than
   chance, and keep doing so as the gap and the run grow
   ([Did evolution happen?](did-evolution-happen.md),
   [A hundred thousand iterations](a-hundred-thousand-iterations.md)).
2. **Something keeps moving one way.** Some reading of behaviour or of the
   world keeps changing in one direction, rather than wandering about a
   resting state.
3. **Variety or depth grows without bound.** The number of kinds of agent,
   or the depth of their organisation (groups of groups), keeps growing as
   time goes on and as the world is made larger.

To show that open-ended evolution cannot happen in a world is to show that
all three end. So far every world played has shown the first end within a
few thousand [iterations](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") ([Where the search stands](where-the-search-stands.md)).

## The simplest worlds first

On 11 December 2026 the author proposed a rule of thumb for where to start:
the fewer lines of code a combination of settings needs, the simpler it is,
and the more likely a proof. The engine can measure that itself. A world of a
combination is made and played for a few iterations, and every line of the
repository's own code that runs is counted: the engine and the modules it
calls (`research/simple/lines.py`). Code the combination never reaches is
code it would not need.

| world | lines it runs |
|---|---|
| the engine file alone, for scale | 4,060 in all |
| [B1](b1-and-b2.md), the first baseline | 867 |
| the smallest game: the smallest world with the game under the lottery | 779 |
| the same under the largest stake | 785 |
| the smallest world sampler 4 can draw: no game, no messages, no [coalitions](rules-in-detail.md#how-a-coalition-takes-a-node "A node taken by stakers who each marked part of their stake revolutionary and together staked more than the largest single stake."), no cull of cut-off pieces, no handing over of links | 649 |

Every setting that is only a number (the size of a brain, how often and how
much it mutates, the noise inputs) adds no line at all: it changes what a
world does, not how much algorithm it is. Of the switches, most add a few
lines to the smallest world: a limit to links (3), telling agents the time
(4), cutting links (8), messages (16), handing links over (20). The game is
by far the largest step, 136 lines, and the lottery is the smaller of its
two contests. Placing stakes a token at a time, weakest or strongest
first, adds about 90 more, in a module of its own. So the rungs below start
without the game, then take the lottery, and climb.

## The rungs at a glance (12 December 2026)

Since 12 December 2026 this page serves the first goal of the research:
prove where open-ended evolution is impossible, in the smallest worlds first
([the map](what-open-ended-evolution-needs-here.md)). A rung counts only if
it says which of the three readings above it rules out, and if it explains
something the recorded worlds showed. Its assumptions are the places where a
new mechanism would have to break it. A standing claim checks its prediction
in every recorded world where it applies (`research/standing/standing.py`).

| rung | proven? | rules out | explains | checked on every world by | a mechanism would have to break |
|---|---|---|---|---|---|
| [without the game, no line can gain](#without-the-game-no-line-can-gain) | yes | 1: no line can win anything | worlds without the game stop or rush ([A world without the game](a-world-without-the-game.md)) | not yet | tokens pass only to newborns (8 single changes of the smallest world break it) |
| [a finite world must repeat](#a-finite-world-must-repeat) | yes | all three, for one fixed size: "without end" must mean "growing with the world" | nothing by itself; it fixes the form of every other rung | not needed | nothing: true of any program |
| [under the lottery, staking is a fair bet](#under-the-lottery-staking-is-a-fair-bet) | yes | 1, as far as stakes go: no way of staking wins on average | lasting lines at chance under the lottery | lines at chance under the lottery: holds (74 worlds) | the lottery itself, incumbency 1, no pools |
| [every line's tokens settle for good](#under-the-lottery-every-lines-tokens-settle-for-good) | yes | 2: no line's tokens keep moving one way | lines that stop trading tokens | not yet | tokens pass between lines only in the game |
| [a line its brain does not help changes at the rate of mutation](#a-line-its-brain-does-not-help-changes-at-the-rate-of-mutation) | yes | 1, where lasting does not depend on the brain | lines at 0.96 of chance in the [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") of 404 worlds | lines at chance under both contests: holds (404 worlds) | lasting that does not depend on the brain |
| [a brain is a fixed function of a fixed size](#a-brain-is-a-fixed-function-of-a-fixed-size) | yes | 3, for one agent: its behaviour is bounded | why growth would have to be growth of groups | not needed | brains of fixed size, memory only in messages |
| [on a fixed network, under the largest stake, wealth decides](#on-a-fixed-network-under-the-largest-stake-wealth-decides) | yes | 1 and 2 once a world of turtles or a kingdom that stays home is reached | the world of turtles of round 4; kingdoms, rare and followed by death | kingdoms end in death: holds (681 worlds) | a fixed network, no coalitions |
| a frozen population is for good | **no**: the recorded worlds refute it | | still spells, with no birth and no death while tokens move, that ended after up to 7,483 iterations: 66 spells of 200 iterations or more ended, nearly all in the worlds of equals of 40,000 tokens under the largest stake (`research/critical/frozen_spells.py`) | | |

The last row was the next rung to work on, and the recorded worlds answered
it the same day. If births and deaths, once stopped, could never start again,
a world would have an end state of evolution that no brain can leave. They do
start again: a population can stand still for thousands of iterations while
tokens move, and then a burst of births comes. So the still state is not an
end state; at most it is a long wait. Long quiet stretches broken by bursts are
what the Bak–Sneppen model calls punctuated equilibrium. Whether their lengths
have no scale within one world is a question for the fourth goal
([A critical state as a goal](physical-inspiration.md#a-critical-state-as-a-goal-12-december-2026)).

## What can be proven now

### Without the game, no line can gain

The smallest world has no game. In each iteration every agent gives a share
of its tokens to a newborn, a share its brain chooses, and links the newborn
to some of its [neighbours](the-world.md#the-network "An agent joined to another by a connection."); an agent left with nothing dies. Nothing else
moves a token.

**Claim.** In a world where a token changes hands only at a birth, from a
parent to its newborn, every founder's line holds, forever, exactly the
tokens its founder held at the start. So does the line that begins at any
later birth: forever, it holds what that newborn was given.

**Proof.** A birth moves tokens from an agent to its own newborn, inside its
line. No tokens are made or lost, and an agent is removed only when it holds
nothing, so none leave with it. So the tokens of a line never change. ∎

What it says: no brain can make its line richer or poorer. Selection on
tokens is exactly zero, whatever the brains do. What a brain can still
change is into how many agents its line splits its tokens, but every living
agent holds a token or more, so a line never has more agents than its
founder had tokens, a ceiling fixed at the start. In the three senses above:
there is no contest to win, and the one thing a line can gain stops at its
ceiling; a line's tokens cannot move at all; and variety is bounded by the
tokens, as everywhere. [Experiment 81](a-world-without-the-game.md) played
such worlds and found what the ceiling predicts: they stopped with one token
an agent, or rushed through lives of one iteration.

**Where it holds.** Played for 40 iterations of 10,000 tokens, the smallest
world and each of its 57 single changes were checked after every iteration
(`research/simple/frozen.py`). 49 keep every line's tokens exactly, mixing
brains at birth among them. Eight break it in the first iteration, each one
a rule that moves tokens between agents: the game, gifts, the cull of
cut-off pieces (whose tokens are shared out), searches for strangers that
cost tokens (`jump`, `walk`; `reach` is free and keeps it), tokens held by
links, and both kinds of link upkeep. Tested in `tests/test_engine.py`,
`test_where_tokens_pass_only_to_newborns_every_line_keeps_its_tokens`.

**What it does not cover.** Where brains are mixed at birth, the mate is a
neighbour drawn at random, under `mix_mates` = parents one with a child of
its own. A brain that breeds more, or is linked to more often, is drawn as a
mate more often, and its numbers spread into other lines while the tokens
stay put. Selection on brains can act there, through mating alone. Whether
it can go on is the open question of this rung.

### A finite world must repeat

A world holds a fixed number of tokens, so at most that many agents, each with a brain of a fixed number of weights, each weight stored with a fixed
precision.
So a world can be in only finitely many states. Its random stream, too, is
a program with a finite state. A world with a fixed [seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") is therefore a
machine with finitely many states, and every such machine, run long enough,
comes back to a state it was in and repeats from there. Read as a random
process instead, a world is a Markov chain on finitely many states, and
every one of its readings has a long-run average it settles to.

This is true of every program on every computer, and of any finite piece
of the universe too, so it proves less than it seems. But it says what the
question must be: not "does evolution go on forever?", which no finite
world can do, but "does the time it goes on, and what it builds, grow
without bound as the world grows?". In the sizes played so far, from 10,000
to 100,000 tokens, every world stopped gaining within a few thousand
iterations; whether the larger ones went on longer has not been measured
directly.

### Under the lottery, staking is a fair bet

The rule (settings `contest` = lottery, `incumbency` = 1, `pool` off, as in
50 of round 3's 82 living worlds and all of Experiment 48): every token
staked on a node is a ticket; the node goes to one staker, drawn with a
chance equal to its share of the stakes, and the node ends the game holding
all the tokens staked on it, as a new body of the winner's brain
([Other contests](another-game.md#a-lottery)).

**Claim.** Whatever every agent stakes, the tokens a brain's line holds
after the game are, on average, exactly the tokens it staked.

**Proof.** Take one node *v*, with stakes *s₁ … sₙ* adding up to *S*. The
line of staker *i* ends up holding the node, and so its *S* tokens, with
chance *sᵢ / S*. On average it holds *(sᵢ / S) · S = sᵢ* from that node.
Adding over the nodes it staked on, it holds on average what it staked in
all. ∎

So under the lottery no way of staking gains tokens on average, against any
opponents: no clever play is rewarded in tokens. Selection on staking can
see only two things. One is **risk**: spreading over many nodes gives a
steadier outcome than everything on one. The other is **bodies**: the
nodes a line holds on average are *Σ sᵢ / S* over the nodes, and that is
larger where others stake little. Both are real, but they are weak signals,
and the recorded worlds show the result: under the lottery each [era](measuring-evolution.md#eras-contests-and-invasions-does-a-world-keep-getting-better "Brains of a world at two moments, its eras, played against each other: do the later ones win?") stakes
in its own way and eras tie when they meet
([A hundred thousand iterations](a-hundred-thousand-iterations.md)).

The proof fails as soon as an owner's stake counts more than once
(`incumbency` above 1, as in B2), or stakes are pooled: then the owner, or
the pool, wins more than its share, and some ways of staking are better
than others.

### Under the lottery, every line's tokens settle for good

The fair bet is about one game. Over many games it says more.

**Claim.** Under the lottery (`incumbency` = 1, no pools), in a world where
tokens pass between lines only in the game, every founder's line comes, with
probability one, to an iteration after which its tokens never change again.
So there comes a time after which no token ever passes between two
founders' lines.

**Proof.** Take a line, and its tokens after each phase. In a phase of
reproduction they do not change: births stay inside the line, and an agent
dies only with nothing. In a game they change, but by the fair bet the line
holds on average, afterwards, exactly what it held before. So the line's
tokens are what probability calls a martingale: a fair game played over
time. They are whole numbers between 0 and the world's tokens. A martingale
that stays within bounds converges with probability one (Doob's martingale
convergence theorem), and whole numbers that converge are, from some point
on, constant. There are finitely many founders, so all their lines settle. ∎

The same holds for the line that begins at any birth, so for any finite set
of lines one cares to follow. What it says: under the lottery selection on
tokens not only has no direction (the fair bet), it stops. In the end
either one line holds every token, as a neutral allele fixes in population
genetics, or the lines that are left no longer stake where the others
stake. What a line's brain is like decides neither its expected share,
which never moves, nor whether it ends with everything. The nodes a line
holds are not bound by this (they are not a fair bet), and lines that begin
later can still exchange tokens until they settle in turn.

**Where it holds.** The proof needs the fair bet and nothing else that moves
tokens between lines. The second is checked the same way as the rung
before, with the game under the lottery added to the smallest world: each
reproduction phase is compared with the world just before it
(`research/simple/frozen.py --lottery`). Of 63 single changes the engine
accepts, 56 keep it. The seven that break it are the rules that broke the
rung before, but for the game: gifts, the cull of cut-off pieces, searches
that cost, tokens held by links and both kinds of upkeep. The fair bet
itself needs `incumbency` = 1, no pools and no wealth guard. With those,
the proof holds in each of the 56; for combinations of several changes, it
holds wherever none of them moves tokens between agents outside the game,
which is what the proof needs, not what was played.

### A line its brain does not help changes at the rate of mutation

Where whether a brain's line lasts does not depend on the brain, the
changes a lasting line went through are a fair draw of all changes: a line
copied *c* times, each copy changed with chance *p*, is changed *c · p*
times on average. This is the neutral theory of molecular evolution (Kimura,
1968) in the notebook's terms. A ratio of a lasting line's changes to *c · p*
near 1 says the brain does not matter for lasting; below 1, changes cost
(changed brains are lost more often); above 1, changed brains are favoured,
which is what ongoing adaptation needs.

In Experiment 48 the ratio was 0.29, 0.98 and 0.74 in its three worlds:
changes cost, or did nothing; in no world were they favoured.

The same count for every recorded world that kept all its [frames](runs-and-records.md#what-a-run-records "A whole world as a run records it after one phase: every agent, its tokens and connections.") and
three kept worlds or more, 404 runs from Experiment 1 on
(`research/atlas/linecard.py`, [What the recorded worlds show](what-the-recorded-worlds-show.md)),
with a line's births and its nodes won each counted against the world's own
chance of a birth, and of a node won, being changed:

- **The median ratio is 0.96**; half the runs lie between 0.92 and 0.98,
  and 320 of the 404 within a tenth of 1. 82 are below 0.9, where changes
  cost.
- **Only two runs are above 1.1**, at 1.14 and 1.10, one that mixes brains
  at birth and one that copies them. No world favours changed brains.
- A first count (11 December 2026) gave chance one rate for every copy and
  found 24 runs above 1.1, 23 of them mixing brains at birth, up to 2.1.
  Where brains mix, a birth is changed far more often than a node won, so a
  line that bred more than it conquered looked favoured. Counted apart, the
  lead is gone.

So in the worlds played, a lasting line changes about as often as chance
makes it, or a little less: the neutral picture, with mild costs. The
rung holds in the worlds that copy brains and in those that mix them.

> [!note] 16 December 2026: where the brain does help
> The rung's assumption is that lasting does not depend on the brain.
> [Experiment 89](can-evolution-keep-a-good-rule.md#what-experiment-89-found)
> planted a brain that clearly helps, the raider set by hand into a B2
> brain's weights, as an ordinary brain that mutates. After 1,000 iterations
> its line was about 72 changes deep, yet still decided as planted in 0.77
> of 200 situations, where mutation alone would leave 0.34: selection held
> about two thirds of what mutation would have changed. So where a brain
> helps this much, selection holds it, and mutation does not outrun it: the
> error threshold the experiment's card named as a [candidate](one-iteration.md#phase-1-reproduction "An agent itself and each of its neighbours, the ones its brain looks at when it decides.") rung is not one
> in B2. The resident's brain, planted the same way, was held by 2% to 30%.

### A brain is a fixed function of a fixed size

A brain is a network of fixed shape. Shown the same inputs, it decides the
same way (apart from its noise inputs, where they are drawn). What it can
remember is what it writes in its messages to itself, read back a phase
later: a few numbers ([The brain](the-brain.md)). So the behaviour one agent
can show is bounded by the size of its brain and of its messages, and these
are fixed before a world starts. Twelve units of a brain set by hand already
decide as a written rule does in nearly every situation
([What a brain can compute](what-a-brain-can-compute.md)): brains are not
too small for good play, but they cannot keep growing.

So anything that grew without bound in a world would have to grow in how
agents are put together: groups, groups of groups, roles. And in the game
as it is, a group gets nothing for being a group. Solved exactly for small
teams, a team of up to four agents holds no more per token than one agent
under the lottery or under the largest stake, and gains a little only when
stakes are pooled and it surrounds a poorer agent (card D2,
`research/efficient/RESULTS.md`). A brain's line also counts for only 1% to
6% of the differences in how lines fare; the rest is place and luck
([Are mutants as fit as their parents?](are-mutants-as-fit-as-their-parents.md)).

### On a fixed network, under the largest stake, wealth decides

The simplest world of all is the game alone, on a network that never
changes: setting `network` = fixed (since 11 December 2026), where nobody is
born or removed, no link is made or lost, and a node that holds nothing stays
as an empty place that any neighbour takes with one token. Take the largest
stake as the contest (`contest` = largest), no coalitions
(`allow_revolutions` off), no pools (`pool` off), no wealth guard
(`wealth_guard` off), and `incumbency` 1 or more. Then three things can
be proven, and the engine is tested against each.

**A world of turtles stands still.** If every agent stakes everything on its
own node, every node goes to its owner with the tokens it had, so nothing
changes: the same tokens, the same brains, iteration after iteration, until
a mutation makes one brain stake otherwise. With rules written by hand,
which never mutate, it is a resting state for good.

**An agent cannot lose its node to a poorer one while it stays home.**
*Proof.* A staker puts at most what it holds on a node. If the owner stakes
everything at home and holds more than any staker, its stake is the
largest, so it keeps the node, and the node ends the game holding the
owner's stake plus everything staked on it: never less than the owner had. ∎

**A kingdom that stays home is forever.** An agent that holds more than half
of all tokens and stakes everything at home keeps its node, and its tokens
never fall, whatever every other agent does. *Proof.* Every other agent
holds less than half, so less than it, and the step before applies in every
game; its tokens never fall, so it stays above half. ∎ Whatever is staked on
it is lost to it. Only a change of its own brain, one that leaves home, can
end it.

These hold for the highest bidder and fail under the lottery, where any
staker can take the kingdom's node, with a chance equal to its share of the
stakes (the fair bet above). That is the difference
[The simplest world](the-simplest-world.md) found in the free network: four
of six worlds of the highest bidder died, two of them taken apart by an agent
that held more than half of all tokens, and none of six raffle worlds did.

What this says about open-ended evolution: on a fixed network under the
largest stake, the game has a resting state that selection cannot leave,
once one line holds more than half and stays home. The rest of the world can
go on changing at its edges, but what it changes cannot take the kingdom's
node. Tested: `tests/test_engine.py`,
`test_on_a_fixed_network_a_world_of_turtles_stands_still` and
`test_on_a_fixed_network_a_kingdom_that_stays_home_is_forever` (an agent
dealt more than half of 3,000 tokens among 59 agents dealt the hundred rules
of the grammar kept its node and gained tokens for 40 iterations).

## The guess

From the rungs, the notebook's guess, written down on 10 December 2026,
before round 4 is played:

> In every combination of the present settings, the gain of later brains
> over earlier ones goes to nothing within a time that grows slowly with the
> size of the world, and from then on the lines of descent that last change
> no faster than chance gives them.

**How it would fail.** Round 4 draws 300 worlds over every setting, the ones
added since round 3 included, and reads every world the same way: later
brains against earlier at two lags, and the ratio of the lasting lines'
changes to chance. One world whose later brains keep beating earlier ones in
three seeds out of three, or whose lasting lines change clearly faster than
chance in its second half, refutes it.

> [!note] 11 December 2026
> Two things since the guess was written. Round 4 became an open round at
> the author's word: worlds of 30,000 to 50,000 tokens, played in turn for as
> long as the author likes, each to iteration 1,000 and then on while its
> lasting lines change faster than chance (`research/round4/README.md`). And
> [Experiment 83](do-brains-gain-early-everywhere.md) found later brains
> still beating earlier ones at the end of runs of 1,000 to 20,000
> iterations, in thirty worlds drawn by lot (0.578, band wholly above a
> half), mostly B2 worlds; round 3's worlds gained nothing late, as before.
> The guess stands as written, but "goes to nothing within a time" may be
> long in some kinds of world, and round 4's worlds that play to 3,000 are
> read at the larger distances too.

## Where a proof would have to stop

Every rung rests on assumptions that are settings, or could become settings:

| assumption | the rung it carries | what would break it |
|---|---|---|
| a brain of fixed size | a fixed function | brains that can grow (a [pilot](runs-and-records.md#pilot-worlds "A world made by hand to see whether an idea is worth an experiment, without a thesis or many seeds.") had them) |
| memory only in messages | a fixed function | Senses: inputs of what happened last game |
| tokens neither made nor lost | a finite world, the fair bet | an open economy: a source and a sink ([A source and a sink](a-source-and-a-sink.md)) |
| the lottery, or the largest stake | the fair bet; groups get nothing | pooled stakes, incumbency, new contests |
| one kind of place | groups get nothing | several sources, places that differ |

Each of these is in the plan of 10 December 2026. The rung on the fixed
network above is the first piece of the simplest world solved exactly. What
is still open there: the best play against a kingdom, and how often a world
of brains that evolve reaches a kingdom at all. Both can be played now that
the fixed network is a setting; round 4 will draw it.

> [!note] 12 December 2026
> The first new contest is built: [locks and keys](locks-and-keys.md), where
> a stake counts on another's node only where the staker's key opens the
> node's lock, and every key opens half of all locks. It leaves the rungs
> above standing: under the lottery a stake that counts is still a fair bet,
> and a kingdom that stays home still keeps its node, since locks only take
> stakes away. What it changes is which stakes can be placed, so that no key
> can take every node and the common lock is the easiest to reach. Whether
> that makes changed [genotypes](measuring-evolution.md#genotypes-families-and-the-common-ancestor "The identity of a brain: a number that a copy keeps and a change replaces, and that remembers the genotype it came from.") win is Experiment 87
> ([Designing for open-ended evolution](designing-for-open-ended-evolution.md)).
>
> *Later the same day:* it does not. Under the largest stake with locks, the
> lines that last changed less than chance in all four worlds (0.918 to
> 0.945); locks spread into hundreds of kinds but were open among neighbours
> more often than random ones would be ([Locks and keys](locks-and-keys.md#what-experiment-87-found)).
> Read whole on 14 December: locks moved the lines by at most 0.018 either
> way, and the keys stood about a fifth of a turn ahead of the locks, so the
> chase ran one way and settled.

> [!note] 12 December 2026: how often a world reaches a kingdom
> Read from the statistics of every recorded run whose tokens are all its
> own (797 runs, `research/simple/kingdoms.py`). Under the largest stake,
> 86 of 681 worlds ever had one agent holding more than half of all tokens.
> The kingdom held in a median of 12% of the games after it formed and
> lasted to the end in 24 worlds. Where it was lost (75 worlds), it mostly
> fell at once: in 62 the largest agent lost more than a quarter of all
> tokens between two recorded games. In the 13 worlds without revolts, where
> the rung says a kingdom that stays home keeps its tokens, 10 fell like
> that, so those kingdoms had left home; with revolts, a coalition can
> also take one. 49 of the 86 worlds died afterwards (57%, against 17% of the worlds
> without a kingdom). So the resting state of the rung above is seldom
> reached by brains that evolve. Every recorded world played on the free
> network; round 4 draws the fixed one.

> [!note] 14 December 2026: a rule that reaches the kingdom, and what it does to invaders
> Brains that evolve seldom reach a kingdom, but a rule written by hand can.
> In [Experiment 88](the-best-rules-two-at-a-time.md#what-experiment-88-found),
> a world of round 3 filled with a rule that never breeds shrank within 100
> iterations to 30 and 14 agents, the richest holding 92% and 54% of all
> tokens. No invader of seven took either world; most died in their first
> iteration. Two more rules did the same in one of the two worlds. A rule
> that nothing invades turned out to be a rule whose world becomes a
> kingdom: the resting state of the rung above, reached by play that stops
> the game rather than by play that beats the others.

## How this was made

The proofs are on this page. The figures they are checked against come from
pages and scripts named where they are used: card D2 in
`research/efficient/RESULTS.md` (`research/efficient/D2/`), Experiment 48's
line counts in `research/long/e48_line.py`, and the line counts of every
world in `research/atlas/linecard.py`.

## How our view changed

- **10 December 2026.** Written at the author's request, as Track C of the
  plan of 10 December (`research/plan-2026-12-10.md`).
- **11 December 2026.** A rung added: on a fixed network under the largest
  stake, a world of turtles stands still, and an agent with more than half
  of all tokens that stays home keeps its node forever (Track C 3).
- **11 December 2026, later still.** The lines rung corrected: chance
  counts births and nodes won each at their own rate. The 23 mixing runs
  that seemed to favour changed brains were the error of one rate for both;
  two runs stay above 1.1, at 1.14 and 1.10.
- **11 December 2026, later.** At the author's word, the rungs ordered by
  the lines of the engine a combination runs (`research/simple/lines.py`),
  and two rungs added from the bottom: without the game no line can gain,
  and under the lottery every line's tokens settle for good, each checked
  for which single changes of the smallest world keep its premise
  (`research/simple/frozen.py`).
- **11 December 2026.** The lines rung read in 403 runs, not three: lasting
  lines change at 0.97 of chance (median), and the only ones above 1.1
  but one mix brains at birth.
- **12 December 2026.** The page now serves the first goal of the plan of
  12 December. A table of the rungs added: what each rules out, what it
  explains, which standing claim checks it, and what a mechanism would have
  to break. A new candidate rung, a frozen population, refuted the same day by the
  recorded worlds: still spells of up to 7,483 iterations ended.

## References

- Kimura, M. (1968). Evolutionary rate at the molecular level. *Nature* 217, 624–626.
- Tullock, G. (1980). Efficient rent seeking. In *Toward a Theory of the Rent-Seeking Society*, 97–112.

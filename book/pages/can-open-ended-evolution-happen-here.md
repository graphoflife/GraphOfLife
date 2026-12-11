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

Four rungs stand now. **A finite world must repeat**, so open-ended evolution
can only mean evolution that goes on for longer, and grows richer, the larger
the world is. **Under the lottery no way of staking wins or loses [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") on
average**, whatever everyone else does, so selection on staking can only see
risk and the number of [nodes](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") held. **A line that its brain does not help
changes at the rate of [mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.")**, and the lines that last in recorded worlds
change at that rate or more slowly. **A brain is a fixed function of a fixed
size**, so anything that grows without bound would have to grow in groups of
agents, and the [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") as it stands gives a group nothing for being a group.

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

## What can be proven now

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
(`incumbency` above 1, as in [B2](b1-and-b2.md "The second baseline: B1 with the rules that keep its network from breaking and its agents from staking or breeding themselves to death.")), or stakes are pooled: then the owner, or
the pool, wins more than its share, and some ways of staking are better
than others.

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
three kept worlds or more, 403 runs from Experiment 1 on
(`research/atlas/linecard.py`, [What the recorded worlds show](what-the-recorded-worlds-show.md)):

- **The [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") ratio is 0.97**; half the runs lie between 0.92 and 0.99,
  and 289 of the 403 within a tenth of 1. 90 are below 0.9, where changes
  cost.
- **Changed brains were favoured, above 1.1, in 24 runs, and 23 of them mix
  brains at birth.** Of the 308 runs that only copy brains, one reaches 1.1
  (exactly), and the median is 0.96. Where brains mix, a birth whose mate is
  of another [genotype](measuring-evolution.md#genotypes-families-and-the-common-ancestor "The identity of a brain: a number that a copy keeps and a change replaces, and that remembers the genotype it came from.") counts as a change, so a line that lasts because it
  mixes with strangers looks the same as one that lasts because its changes
  help. The highest ratios, 1.4 to 2.1, are in Experiments 31 and 32, whose
  [estate](measuring-lives.md#the-estate-of-the-dead "The tokens a dead agent leaves, and who gets them.") goes to the parents or the newborns; they are worth a closer look,
  not yet a finding.

So in the worlds played, a lasting line changes about as often as chance
makes it, or a little less: the neutral picture, with mild costs. The
rung holds in every world that copies brains; worlds that mix leave it open.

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
as an empty place that any [neighbour](the-world.md#the-network "An agent joined to another by a connection.") takes with one token. Take the largest
stake as the contest (`contest` = largest), no [coalitions](rules-in-detail.md#how-a-coalition-takes-a-node "A node taken by stakers who each marked part of their stake revolutionary and together staked more than the largest single stake.")
(`allow_revolutions` off), no pools (`pool` off), no wealth guard
(`wealth_guard` off), and `incumbency` 1 or more. Then three things can
be proven, and the [engine](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") is tested against each.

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
- **11 December 2026.** The lines rung read in 403 runs, not three: lasting
  lines change at 0.97 of chance (median), and the only ones above 1.1
  but one mix brains at birth.

## References

- Kimura, M. (1968). Evolutionary rate at the molecular level. *Nature* 217, 624–626.
- Tullock, G. (1980). Efficient rent seeking. In *Toward a Theory of the Rent-Seeking Society*, 97–112.

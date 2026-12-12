# Physical inspiration

> [!question] Questions of this page
> - Which ideas from physics shaped the rules of Graph of Life?
> - Where does the algorithm follow them, and where does it break them?
> - What would it mean for a space, a particle or life to emerge here — and
>   how would one measure it?

## In short

The rules of Graph of Life were chosen with physics in mind: they conserve
the [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes."), are the same everywhere, and are almost all local. The notebook's
second aim asks whether such rules grow, by themselves, a space of a few
dimensions and things that last in it. The worlds of the first baseline are
spaces: about three-dimensional by the room they hold, but two-dimensional to
a random walker. The second baseline's rules keep a world whole but fold it
into a near small world; nothing that lasts like a particle has been found.
Three rules still reach across a whole world at once; making them local is
what physics asks, and what [open-ended evolution](measuring-evolution.md#what-would-count-as-open-ended-evolution "Evolution that keeps producing new things without end, not only up to a plateau.") asked for too.

## The second aim

Graph of Life was not built to simulate our universe. But its rules were
chosen with physics in mind. The hope was that very simple rules, local and
conserving, might grow by themselves the kinds of thing physics describes:

- a space with a few dimensions;
- stable things that persist in it;
- and, in rare places, something that lives.

This is the notebook's second aim, beside open-ended evolution
([What this notebook is about](what-this-notebook-is-about.md)). As this page
will show, the two keep meeting.

The page teaches the physical ideas behind the rules, one at a time. For each,
it says where the algorithm follows the idea, and where it breaks it. Then it
asks the question this raises: a question the notebook can measure.

> [!warning] Analogies are questions, not answers
> An analogy says "this might work like that". It does not say that it does.
> Tokens are not energy, and [agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") are not particles. A [brain](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") that "decides"
> is a function: in the first baseline it turns 154 numbers into 45 others
> ([What a brain sees](rules-in-detail.md#what-a-brain-sees)). Every analogy below is offered as a
> way to ask a sharper question, and the page says where each one stops.

## Space made of relations

In everyday physics, space is the stage: things happen *in* it. Several
attempts to unite gravity with quantum theory turn this around. They build
space itself out of discrete pieces and the relations between them:

- causal sets (Bombelli, Lee, Meyer and Sorkin 1987);
- causal dynamical triangulations (Ambjørn, Jurkiewicz and Loll 2005);
- the hypergraph models of Wolfram (2020).

Space, in these pictures, is what a very large network looks like from far
away.

Graph of Life takes the same view. There is no space outside the network.
Agents are not *somewhere*; they are joined. The distance between two agents
is the number of [connections](the-world.md#the-network "A link between two agents of the network: they are neighbours, and can stake on each other's nodes.") on the shortest path between them
([Path length](measuring-networks.md#distances-in-a-network-path-length-radius-and-diameter-the-spectral-gap)), and nothing else.

A network suits this well, because it can take any shape: a line, a sheet, a
lattice of cubes, a tree, a tangle. Nobody chooses which shape a world takes:
it follows from the rules. So the first question is: **which rules make a
network that, seen from far away, looks like a space of three dimensions?**

### How to read a dimension off a network

A network has no coordinates, but it has distances, and distances are enough.
For instance, *N* agents packed into *d* dimensions span about *N*^(1/*d*)
steps: a cube of a thousand points is ten points wide. On a lattice of *d*
dimensions every ruler gives *d*; elsewhere they need not agree
([Three rulers](measuring-space.md#three-rulers)). The spectral dimension, read
off how a random walker returns, is the one quantum-gravity models measure: in
causal dynamical triangulations it is about 4 at large scales, and about 2 at
the smallest (Ambjørn, Jurkiewicz and Loll 2005).

### What the worlds turn out to be

The worlds of B1 are spaces. By the room within *r* steps they read about
three: 3.3 from 3 steps to 14 at 60,000 agents, and 3.0 to 3.2 over their
settled lives. Their diameter grows as *N*^0.26 to 0.30. To a random walker they
read about 2, and their random twins have no dimension at all
([Is a world a space?](how-many-dimensions-does-a-world-have.md)).

That the worlds are spaces at all is a surprise worth taking seriously, and
also with care. By box covering, the worlds measure about 1.9. They are full
of stars, hubs with many agents of one connection around them, and of trees.
And about a quarter of their connections (a third at 10,000 tokens) are
**bridges**: cut one, and the network falls in two ([Bridges](measuring-networks.md#bridges-cut-risk-loops-and-the-core-how-a-network-can-be-cut)).
Some of them, at times, hold half a world to the rest
([How a world breaks](b1-the-network-size-and-scaling.md#how-a-world-breaks)).

A three-dimensional lattice has no bridges at all. To cut a cube of *N* points
in two, you must cut about *N*^(2/3) connections: a whole cross-section.

So the worlds are spaces, with room like a three-dimensional body. But they
are full of dead ends, which slow anything that spreads through them. They are
a fractal more than a solid.

### A well-knit world

So the aim can be put precisely. Find rules under which a world grows into a
network that is three-dimensional by every measure at large scales, and **well
knit**: bridges should hold twigs, not half the world
([Cut risk](measuring-networks.md#cut-risk),
[The spectral gap](measuring-networks.md#the-spectral-gap)).

B2 was built with such rules, all of them local, and its worlds cannot break
([B2](b1-and-b2.md#b2-a-world-that-cannot-break)). In a model without brains,
mending cut the worst loss of one agent from 37% of a world to 1.4%. But a
world that cannot break is not yet a space. B2 folds into a near small world
once its first generation dies
([What folds a world](how-many-dimensions-does-a-world-have.md#what-folds-a-world)).
The B2 worlds whose estates go to births stay three-dimensional, but they are
poor, and their evolution stops.

## A speed limit

Nothing in physics travels faster than light. Whatever happens at a point can
only affect what lies inside its **[light cone](a-world-as-a-wolfram-model.md#past-light-cones "Everything that could have had an effect on an agent by now (its past cone), or that it can affect (its future one).")**. That is the region light
could reach from it: a sphere that grows at the speed of light. This is
**locality**, and it is one of the deepest facts we know about the world.

Graph of Life is built to be local. Every iteration has two phases, one of
reproduction and one of the game
([One iteration, step by step](one-iteration.md)). In one phase, an agent
reads only a few things ([What a brain sees](rules-in-detail.md#what-a-brain-sees)):

- itself and its [neighbours](the-world.md#the-network "An agent joined to another by a connection.");
- a summary of each neighbour's own neighbourhood;
- messages written by itself and its neighbours ([Messages](rules-in-detail.md#messages)). In
  B1 they are written in a first look of the same phase, before anyone acts;
  in B2, in the phase before.

And it acts only on its own node and its neighbours' nodes. Follow a
difference at one agent, *x*, through one phase:

![A light cone on a network](../diagrams/light-cone.svg)

So news of *x* can travel at most **four connections per phase**, eight per
iteration. Tokens and brains are slower. A token moves at most one connection
per game, because a stake goes only to a neighbour. A brain moves at most one
connection per game too, because a node is won only by a neighbour. This
mirrors physics as well: light is the fastest thing there is, and matter
moves more slowly.

Lines of descent move far more slowly still. In a B1 world, the patch a line
holds advances about a step every thirty-five iterations. It widens as a
random walk spreads
([Where the lines live](b1-the-network-size-and-scaling.md#where-the-lines-live)).

### Where the speed limit is broken

Three rules reach across the whole world at once.

1. **The cull.** After every phase, only the largest connected piece of the
   network survives, and every agent outside it dies
   ([One iteration, step by step](one-iteration.md#cleanup)). Whether a
   region lives depends on the connections of the entire world, at that
   instant: action at a distance. In B1, three deaths in four are of this
   kind, and the big losses come this way, whole regions at once
   ([How a world breaks](b1-the-network-size-and-scaling.md#how-a-world-breaks)). The regions lost grow with
   the world
   ([Big worlds do not average out](b1-the-network-size-and-scaling.md#big-worlds-do-not-average-out)).
   In B2 nobody can be cut off, so the cull has nothing left to do.
2. **The share-out.** The tokens of the dead are dealt out to survivors drawn
   at random from the whole world
   ([The share-out](b1-lives-and-wealth.md#the-share-out)). In B1 these are the
   tokens of agents cut off; in B2, those of agents that die of age. The
   tokens are conserved, but they jump: a token can leave one end of a world
   and arrive at the other in one step.
3. **The one random stream.** Every random number in a world is drawn from a
   single sequence, in a fixed order ([Seeds and the random stream](rules-in-detail.md#seeds-and-the-random-stream)).
   That holds for every tie, every probabilistic decision and every mutation.
   This is what makes a run exactly repeatable. But it also couples
   everything. If one agent anywhere takes one more random number, every
   later draw everywhere shifts. So two worlds that differ in one detail
   cannot keep their difference inside a light cone.

Each of the three could be made local:

- a piece that separates could live on, as a world of its own;
- the tokens of the dead could go to their former neighbours;
- every agent could draw its random numbers from a stream of its own, fixed
  by the seed, its id and the iteration. Generators called "counter-based" do
  exactly this, and keep a run exactly repeatable (Salmon, Moraes, Dror and
  Shaw 2011).

The first two changes were also proposed for quite another reason. The cull
and the share-out stand in the way of open-ended evolution, as
[Questioning the mechanics](questioning-the-mechanics.md#one-rule-reaches-across-the-world)
and
[What the measurements say about open-ended evolution](what-the-baseline-world-is.md#what-the-measurements-say-about-open-ended-evolution)
found. Physics and evolution, asked separately, point at the same rules.

B2 took another road for the first: its worlds cannot split at all, rather
than living on apart. The tokens of the dead have been given to other heirs,
such as the newborns, their parents or the poorest
([The estate of the dead](measuring-lives.md#the-estate-of-the-dead)). Since 24 October 2026 they can also
flow to the nearest living, step by step through the network
([`redistribution`](settings.md#redistribution) `local`), and round 3 of the
random screen drew that rule in some of its worlds: they are the most unequal
of all ([What keeps wealth spread?](what-keeps-wealth-spread.md)). The other
two changes, and all three together, are planned in
[Local rules only](local-rules-only.md).

### A word of care about long-range connections

[What the measurements say about open-ended evolution](what-the-baseline-world-is.md#what-the-measurements-say-about-open-ended-evolution)
also proposed letting distant agents connect, to renew the world's shortcuts.
A connection between two agents that were a hundred steps apart is a message
that travelled a hundred steps in an instant, so new connections should form
only between agents a few steps apart. When B2's agents could search for
strangers, the strangers they found were two or three steps away, and the
world's dimension did not change
([Links to strangers](what-the-switches-did-in-pilots.md#links-to-strangers)).

### A test: how far does a difference travel?

Locality makes a prediction that can be checked. Run two worlds that are
identical except for one token at one agent. Then watch where they differ,
game after game. Under local rules, the difference must stay inside a cone
that grows by at most four connections per phase. How fast it actually
spreads, and whether it grows or dies away, says how chaotic the world is.

This is **damage spreading**, a standard experiment on cellular automata and
random networks (Derrida and Weisbuch 1986). It needs local random numbers
first: with one shared stream, the difference is everywhere at once. It is
planned, as [How far does a difference travel?](how-far-does-a-difference-travel.md)

## Conservation

Energy is conserved: it changes form, but the total never changes. Emmy
Noether (1918) showed why. Conservation of energy follows from the laws being
the same at every moment.

Tokens are conserved in the same sense. Every game moves them, every birth
splits them, and every death passes them on. The total stays exactly what it
was at the start ([One iteration, step by step](one-iteration.md)). Tokens
also come in whole units, like quanta.

Physics asks more than a constant total: energy is conserved **locally**. The
energy in a region changes only by what flows across its boundary: a
*continuity equation*. Stakes respect this, since a token moves only along a
connection. The share-out does not, as above.

## Why agents and links are limited

Physics was not only an analogy for Graph of Life afterwards: it was the
first source of its rules. One of its oldest lessons is that nothing comes
free. A finite amount of energy limits how much matter there can be, and
matter acts only on what is near it. So the work the universe does in one
moment is in proportion to what it holds.

Graph of Life takes over both halves:

- **A finite store limits what exists.** Every agent needs at least one
  token, so a world of T tokens never holds more than T agents. A link lasts
  only while tokens cross it, or while it is paid for, or up to a cap per
  agent. The number of tokens, fixed when a world is made, sets its scale.
- **Locality limits the work.** An agent looks only at itself and its
  neighbours. So one step costs work in proportion to the agents and links
  there are, and no more.

Together they make the cost of a world linear in its size. Measured over 570
runs, the time per iteration grows with the agents to the power 0.96,
where 1 is linear ([Computational complexity](computational-complexity.md)).
That is what lets a world of tens of thousands of tokens run for thousands
of iterations on one computer. Without the limits a world could grow until
no computer could follow it, and without locality every step would cost
more the larger the world, as when every star of a galaxy is made to pull on
every other in a simulation of gravity.

## Agents as little calculators

The laws of physics are written as differential equations. Such an equation
says how a quantity at a point changes, given its values nearby. To solve one,
a computer cuts space into a grid. Each point of the grid then updates itself
from its own value and its neighbours'. This is a **finite-difference**
scheme. Every grid point is a little calculator that looks only at itself and
its neighbours, and information moves one cell per step. Physicists, in this
sense, already simulate the world with local agents.

Graph of Life's agents are such calculators, with one difference. Their
calculator, the brain, is not given by any equation: it evolves. And yet, in
B1, what the agents do comes to something an equation would give. They spread
their stakes almost evenly over themselves and their neighbours
([Where tokens flow](b1-the-game-and-its-flows.md#where-tokens-flow)). And an
[even split](measuring-tokens.md#the-even-split) is exactly one step of the **heat equation**:

![The even split as a step of the heat equation](../diagrams/finite-difference.svg)

On a network, the same holds with the discrete Laplacian, the
[token curvature](b1-lives-and-wealth.md#token-curvature). It adds up, over an
agent's neighbours, how many more tokens each holds than the agent. For
agents with *d* neighbours each, an even split changes an agent's tokens by
its curvature divided by *d* + 1
([Tokens run downhill](b1-lives-and-wealth.md#tokens-run-downhill)). So a settled
B1 world, in its tokens, behaves almost like a computer solving the heat
equation on its own network.

### Down to a numerical artefact

The likeness even reaches a known artefact of such computations. An explicit
step of the heat equation that moves more than half of a cell's content to its
neighbours overshoots. The solution then flips about its resting value at
every step. A hub with *d* neighbours keeps only 1/(*d* + 1) of its tokens.
With two neighbours or more, it passes more than half of them on.
[A two-game rhythm](b1-lives-and-wealth.md#a-two-game-rhythm) found exactly
that flip: wealth swings between hubs and their leaves with a period of two
games.

### What the brains do, and what the rules do

Do the brains, then, compute the heat equation? No. The evolved brains of B1
are nearly blind: they score every candidate alike, and the rules split their
tokens evenly ([How often it happens](measuring-tokens.md#how-often-it-happens)).
Selection set one constant: spread the stake. The heat equation is what the
rules make of it. B2's brains go all in, so there the even split hardly
arises.

### Heat, not waves

That is also a limitation. The heat equation **forgets**. It smooths every
difference away, and its world ends uniform: "heat death" in miniature. The
fundamental equations of physics are of another kind. They are wave
equations, which carry signals and energy without losing them, and run as
well backwards as forwards. Diffusion appears in physics only when many
particles are averaged.

So a question: **can rules make tokens move like waves**, sloshing back and
forth with a characteristic frequency, rather than spread like heat? A
frequency would show as a peak in a power spectrum
([The power spectrum](statistics.md#the-power-spectrum-of-a-time-series)).
The spectrum of the number of agents shows none
([Power laws, real and apparent](b1-the-network-size-and-scaling.md#power-laws-real-and-apparent-and-how-to-fit-one)). In B1's
worlds of 100,000 tokens it falls as *f*^−1.80, close to the smooth slope of a
random walk. It flattens only at the slowest rhythms, where something pulls a
world back to its level.

The two-game swing of the hubs is no such wave either. It is the overshoot of
a step that is too large, damped in every game, and it carries nothing from
place to place. In physics a frequency is an energy (*E* = *hν*). Whether the
rate of an exchange could play that part here is an open, speculative
question.

## A beginning

The universe began small, dense and hot. It expanded and cooled, and formed
structure out of a nearly uniform start: atoms, stars, galaxies.

A world of Graph of Life begins the same way, at least in outline
([The first hundred iterations](b1-lives-and-wealth.md#the-first-hundred-iterations)).
In a world of 10,000 tokens, a hundred founders hold a hundred tokens each, in
a ring: small, dense in tokens and uniform. Then the network, which is space
here, grows explosively. There are about 75 births per hundred agents in each
of the first ten iterations.

In the median world, the founders' 100 become 1,132 agents by iteration 10,
and about 1,850 by iteration 20. Meanwhile the tokens per agent fall from 100
to under 9, and then to about 5. That is expansion, and cooling, if tokens per
agent are read as a temperature.

Then comes a crash and a bottleneck. The families fall from a hundred to about
twenty, and every later brain descends from a single founder. Then comes
structure: inequality, hubs, and after about a hundred iterations a world that
has settled down. (The notebook measures a world from iteration 500 on, its
settled life.)

The worlds of 100,000 tokens do the same ten times over, a little faster.
Their bottleneck keeps about 400 of their 1,000 founders' lines. And three of
thirty still descended from more than one founder after 1,500 iterations.

The differences matter as much. Space here does not stretch everywhere at
once: new places are born one at a time, next to their parents. Birth makes
space. Every B2 world starts as one. It folds only from iteration 100 on,
when its first generation begins to die of age
([A world through its life](how-many-dimensions-does-a-world-have.md#a-world-through-its-life)).
And nothing here plays the part of gravity, which in the real universe gathers
matter into clumps.

## Everywhere the same

On large scales the universe looks the same everywhere and in every
direction: the *cosmological principle*. Look closely at any part, and you see
only elementary particles, all of a few kinds, all alike. Structure appears
only when very many are taken together.

Graph of Life's agents are its elementary particles. Every one follows the
same rules, and differs only in its state: its tokens, its connections, its
brain. And its worlds are statistically homogeneous, nearly the same at every
size. Inequality, home stakes and [genotypes](measuring-evolution.md#genotypes-families-and-the-common-ancestor "The identity of a brain: a number that a copy keeps and a change replaces, and that remembers the genotype it came from.") per agent are the same in worlds
of five hundred agents and of sixty thousand
([Worlds of many sizes](b1-the-network-size-and-scaling.md#is-a-big-world-the-same-kind-of-world)).
Births and deaths run a little faster in larger worlds: 13 to 21% more per
agent at 100,000 tokens than at 10,000.

Structure, where there is any, shows only in collective patterns: families
side by side ([One world, many colours](measures-atlases-and-assembly.md#one-world-many-colours-what-the-viewer-can-colour-by)), hubs with
their stars. And most of it does not reach far.
[Like next to like](b1-the-network-size-and-scaling.md#how-alike-at-a-distance) measured how
alike agents are at a distance. Tokens, ages and connections are alike only
within one or two steps, and agents of one genotype within two or three.
Beyond that, what one agent holds is like what any other holds.

Lines of descent reach further. Give every agent its *family*: the genotype it
descends from, a number of iterations back. Two agents belong to the same
family of 25 iterations back more often than chance would have them out to
about 7 steps. For a family of 200 iterations back, it is out to about 12
([Where the lines live](b1-the-network-size-and-scaling.md#where-the-lines-live)).
A family is a patch of the world that widens as its line ages, as a random
walk spreads. So a world has territories after all: of lines, not of
genotypes.

### No scale at all

Many natural systems have **no characteristic scale**. Think of water at a
critical point, 374 °C and 218 atmospheres, or of a magnet at its Curie
temperature. There, fluctuations of every size appear at once. Correlations
span the whole system, and quantities follow power laws.

Bak, Tang and Wiesenfeld (1987) proposed that some systems tune themselves to
such a point: **self-organised criticality**. That, they argued, is why
sandpiles, earthquakes and perhaps evolution show events of every size (Bak
and Sneppen 1993). Some have argued that complex structure and computation
live best near such a point, "at the edge of chaos" (Langton 1990).

What the notebook has found is mixed
([Power laws, real and apparent](b1-the-network-size-and-scaling.md#power-laws-real-and-apparent-and-how-to-fit-one)):

- the tokens of the richest agents follow the most convincing power law, over
  one to two decades;
- the connections of the best-connected agents plausibly follow one;
- most games remove a few agents, a typical number; but the pieces a game
  cuts off follow P(*s*) ∝ *s*^−2 up to the size of the whole world, so about
  one game in ninety cuts off a tenth of a world or more, at 10,000 tokens as
  at 100,000
  ([Which properties have no scale?](space-at-scale.md#big-cuts-keep-their-share));
- and a world's wander is a random walk's, pulled back to its level within a
  few hundred iterations. It is not the 1/*f* noise of a critical system,
  which has memory on every time scale.

Measured at many sizes and rescaled, three things have no scale but the
world's ([Which properties have no scale?](space-at-scale.md#which-properties-have-no-scale)):
- its space: about *r*^3 agents within *r* steps, from 3 steps to 14;
- the branches that hang from it by one connection;
- the big cuts in which they fall away: the mean game cuts off about 2% of a
  world and the worst a third to a half, from 500 agents to 60,000.

Nothing is critical: likeness fades within one or two steps at every size.

### A critical state as a goal (12 December 2026)

Open-ended evolution is hard to define, and every definition the notebook
uses has a way out (a finite world must repeat, so "without end" has to mean
"growing with the world"). On 12 December 2026 the author proposed another
target, taken from physics: perhaps what we are looking for is a **critical
state that is the same at every scale**. That is a state with events of every
size, correlations across the whole world, and a largest event that grows as
the world grows. It is now the fourth goal of the plan
(`research/plan-2026-12-12.md`). This section says what it would mean here and
how it would be tested.

**The idea that makes it a question for these worlds.** The tokens of a
closed world never change in number. In physics, a pile of sand on which
no grain is added and none falls off is called a *fixed-energy sandpile*
(Vespignani and others 1998). Such a pile has two kinds of state:
- **active**, where grains keep toppling;
- **absorbing**, where nothing can move any more, and the pile stays still
  for good.

Between them lies a critical point at one particular density of sand. The
worlds of the notebook end in states that look like these two sides:
- **The absorbing side:** worlds that stop (one token each, no births:
  [A world without the game](a-world-without-the-game.md)), worlds of dust
  ([A source and a sink](a-source-and-a-sink.md)), and worlds of turtles
  where everyone stakes at home ([Round 4](round-4-an-open-round.md)).
- **The active side:** worlds that rush, where agents live one iteration.

A critical world would sit between them, at the edge of stopping, without
falling in. Here the density is tokens per agent, and the number of agents is
not set by hand: it grows and shrinks with the tokens. So the density might
**tune itself** to the edge. That would be self-organised criticality (Bak,
Tang and Wiesenfeld 1987), and it would need no hand-set number, as the
notebook's rules ask ([Rules without numbers](rules-without-numbers.md)).
This is a guess by analogy, not a result: on many networks the density a
sandpile settles at differs from the critical one (Fey, Levine and Wilson
2010).

**Why it is worth a goal.**
- It can be measured, and it can fail.
- Evolving systems have been shown to drift toward criticality:
  - agents that must model a varied world (Hidalgo and others 2014);
  - networks that rewire themselves by a local rule (Bornholdt and Rohlf 2000).
- It has been argued that Zipf's law, a power law with exponent one, is what
  an open-ended process leaves behind (Corominas-Murtra, Seoane and Solé
  2018).

**Why it is not the same as open-ended evolution.**
- The Bak–Sneppen model (1993) is critical by construction and never invents
  anything: its "species" are random numbers.
- Power laws come from many things that are not critical: mixtures,
  [preferential attachment](measures-of-the-archived-studies.md#preferential-attachment-and-its-kernel "The well connected gaining new connections faster than the poorly connected."), random walks, a shared slow input (Touboul and
  Destexhe 2017; Priesemann and Shriki 2018).
- Adami (1995) read power-law lifetimes in self-copying programs as
  criticality, and Newman and others (1997) showed a simpler cause.

So the goal asks two questions:
1. Can a world here sit at a critical point by itself?
2. Do the worlds that evolve best sit nearer to it?

**How it would be tested.** No single power law counts. A world is called
critical only if several signatures hold together, at several world sizes,
each against its own null:

| signature | what is measured | what rules out a false one |
|---|---|---|
| avalanches of every size | sizes and durations of cascades of changed agents after a quiet game, fitted as Clauset, Shalizi and Newman (2009) ask | a power law must beat a lognormal and a cut-off exponential over two decades or more |
| the crackling-noise relation | the exponents of size, duration, and size at a given duration agree, and the average shapes of avalanches fall on one curve (Sethna and others 2001; Friedman and others 2012) | the same analysis on shuffled worlds, and on agents made independent, must fail |
| growth with the world | the largest avalanche grows as a power of the tokens, and rescaled curves fall on one | three sizes or more: 10,000, 20,000 and 40,000 tokens |
| a branching ratio of one | how many changes one change causes, by multistep regression (Wilting and Priesemann 2018) | it must stay near one when mutation or world size changes; one only at one setting was tuned, not found |
| the same at every scale | agents merged step by step into ever larger groups keep the same statistics (Meshulam and others 2019) | shuffled in time, the scaling must vanish; the world's total must be taken out first |
| a fractal structure | the network covered by boxes of growing size: the number of boxes falls as a power of their size (already recorded as the box dimension), and the network of boxes, each box made one agent, has the same law of connections and the same dimension as the network it came from (Song, Havlin and Makse 2005) | a finite dimension alone is not enough (a lattice has one): the network of boxes must look like the original at three steps of merging or more, and rewiring the links at random, each agent keeping its number of links, must destroy it |
| the edge of chaos | twin worlds a token apart: the difference neither dies out nor takes over ([How far does a difference travel?](how-far-does-a-difference-travel.md)) | worlds pushed to either side must show order and chaos |
| [lineages](measuring-evolution.md#families "A line of descent: the agents whose genotypes go back to one ancestor.") | sizes of lines and of their extinctions | a neutral shadow with the same births and deaths must not give the same law |

A critical point is not only events of every size. At it, the structure is
without scale too: clusters are fractals, and how alike two places are falls
off as a power of their distance instead of within a few steps. So the
author's "similar on each scale" can be read in space as well as in time.
A fractal structure is still not proof of a critical point: random trees and
some kinds of growth are fractal by their making. That is why the fractal row
above asks for self-similarity under merging and a rewired null.

**What is already known.** The side study at eight world sizes found nothing
critical in B1 (above): likeness fades within two steps; the wander of a world
is a random walk pulled back; and the cut-off pieces have no scale only
because the cull removes every piece cut off from the largest, wherever it
lies. The study named a world with a local cull
([Local rules only](local-rules-only.md)) as the test that remains.

**What comes first.** The work is planned in the order of the plan, and
nothing is played for it until a reader passes its controls:
- **The phase picture of every recorded world.** This is reading only: each
  world's activity against its tokens per agent, and where its fate puts it.
  A standing claim tests whether the worlds that evolve best sit nearest the
  edge.
- **Avalanches rebuilt from [frames](runs-and-records.md#what-a-run-records "A whole world as a run records it after one phase: every agent, its tokens and connections.")**, on the size ladder of Experiment 8.
- **Twin worlds**, for the edge of chaos.
- **Rules that might hold a world at the edge** without a tuned number:
  - a slow drive kept apart in time from the game, the textbook recipe for
    self-organised criticality;
  - a local cull.

## Why life is possible: a flow of low entropy

Energy is conserved. And disorder always grows: that is the second law of
thermodynamics. How, then, is anything as ordered as life possible? The
answer was given by Boltzmann (1886) and made famous by Schrödinger (1944).
The Earth is not a closed system.

It takes in energy as **sunlight**: a few energetic photons, from the Sun's
surface at about 5,800 kelvin. It sends the same energy back to space as
**infrared**: many feeble photons, from a planet at about 255 kelvin. Energy
in equals energy out. But the radiation it sends out carries about twenty
times the entropy of the radiation it takes in. That is roughly the ratio of
the two temperatures, 5,800/255 ≈ 23.

That export of entropy pays for every ordered thing on Earth, from a cloud to
a cell. The Sun, in turn, is a reservoir. Gravity gathered its hydrogen, and
fusion releases the energy slowly, over billions of years: a gradient that
lasts.

Graph of Life has the conservation, and not the gradient. A token is a token,
wherever it came from: there are no fresh tokens to feed on, and no spent
tokens to shed. And in B1 the even split drives a world towards its resting
state. There every agent holds tokens in proportion to its connections plus
one ([The game as a random walk](b1-the-game-and-its-flows.md#the-game-as-a-random-walk)).
That is the miniature heat death above.

There are two ways a gradient could be built in.

- **Tokens with a quality.** Fresh tokens would become spent when used, and
  only slowly fresh again: the count conserved, the quality not. The token
  colours of the research plan (`research/Research.md`, §4.3) are one version.
  They have not been tried yet.
- **Sources and sinks.** A few "stars" would release tokens slowly, and there
  would be a way for tokens to leave: a driven, open world. Physics knows what
  can form in such a flow. Heat a thin layer of oil from below, and past a
  point it turns over in hexagonal cells, which exist only while the heat
  flows (Bénard 1900). Such patterns are **dissipative structures** (Nicolis
  and Prigogine 1977). That a flow of energy through a system tends to
  organise it is an old idea of biology too (Morowitz 1968).

Either would make a world in which order can feed on a flow: the condition, on
Earth, for life. A world fed at one place and drained everywhere is planned, as
[A source and a sink](a-source-and-a-sink.md).

## Particles: stable things in a restless world

Conway's Game of Life (Gardner 1970) is a grid of cells, each alive or dead,
with three local rules. Out of them come **gliders**: small patterns that move
across the grid and persist, although every cell under them keeps changing.
They behave like particles: they travel, collide, annihilate and make new
patterns. And they are made of nothing but the rule.

In Graph of Life, a particle would be the same kind of thing. It would be a
pattern that persists while the agents, tokens and brains that carry it
change. That is exactly the third rung of the ladder towards open-ended
evolution: P3, an organisation
([A ladder of four steps](what-this-notebook-is-about.md#a-ladder-of-four-steps)).
Something as humble as an electron, emerging here, would already be a win for
both aims.

What to look for:

- **Bound tokens**: tokens that keep going round a closed loop of agents,
  instead of spreading.
- **Groups that outlast their members**: a set of agents whose membership
  turns over while the set persists.
- **A beat**: a pattern with a characteristic frequency, local in the
  network.

### What has been found

Nothing yet lasts as a glider does
([Particles](particles.md#a-particle-in-a-world-like-this)).
[Particles: patterns that outlast what carries them](particles.md) put three
detectors, each with a null and a pattern planted to test it, on twelve
worlds of B1 and of round 3. Nothing behaved like a particle: no ring of
tokens outlasts the next stretch of games, no agent keeps a rhythm beyond a
random walk's, and groups outlast their members only as the network's own
regions do, without moving.

### Vacuum and matter

Most of the universe is nearly empty; matter is a tiny fraction of it. Most of
a B1 world is a restless sea of ordinary agents playing a near-even split: a
kind of vacuum. Could something stable form in it, rarely and locally, as
matter did?

One way to ask is an experiment planned for later,
[One agent in a sea of average agents](one-agent-in-a-sea-of-average-agents.md).
Make a sea of agents that all decide as the average evolved
agent decides. Place in it a single agent, or a small group, with a brain of
its own. Can it draw tokens from the sea without exhausting it, and without
being cut off? Can a group hold together in it?

Biologists know this as the question whether a rare mutant can **invade** a
resident population (Maynard Smith and Price 1973; Metz, Nisbet and Geritz
1992). Physicists know it as a small system in contact with a **reservoir**.

A first answer, of another kind, has come from evolved B2 worlds. Strategies
written by hand were planted there, as patches of agents
([How large a crowd a raider needs](strategies-written-by-hand.md#how-large-a-crowd-a-raider-needs)).
A single raider never took hold. About a hundred raiders had to start
together, and the world they started in decided as much as their number.

## Clocks, cones and relativity

Special relativity says there is no absolute "now". Two observers moving past
each other disagree about which distant events happen at the same time. Yet
the laws of physics are the same for both. Graph of Life has one clock for
everyone: its iterations and phases. So it is not relativistic. And a speed
limit alone does not make it so: a grid with a speed limit still has a
preferred frame, its own.

But one idea points the way. To compute the future of one agent, you do not
need the whole world, only its past cone. That is the agents near it, then the
agents near those, back to the start. Different regions could then be computed
to different "times", as long as no region gets ahead of what can reach it.
Computer scientists use exactly this to run large simulations in parallel:
every part keeps its own clock, "virtual time" (Jefferson 1985).

Wolfram (2020) argues for more. Suppose the outcome of a system of local
updates does not depend on the order in which they are applied: **causal
invariance**. Then observers who order them differently must agree on what
happens, and special relativity follows in the large.

Graph of Life is not there. Its global rules make every agent's future depend
on the whole world, so no cone can be computed on its own. In B2 the cull has
nothing left to do, but the share-out and the one random stream still reach
everywhere. Making them local is the first step towards even asking the
question.

There is a second, looser parallel, with general relativity. There, space is
not fixed but shaped by what is in it. Wheeler put it in one line:
"Spacetime tells matter how to move; matter tells spacetime how to curve"
(Wheeler and Ford 1998).

In Graph of Life, the network tells the tokens where they can flow: only along
connections. And the tokens tell the network which connections remain. In B1,
a connection that no token crosses in a game is cut
([How a world breaks](b1-the-network-size-and-scaling.md#how-a-world-breaks)). In B2 an unused connection
lapses only where its two ends share two neighbours, and deaths are mended
with new connections. There, the tokens have less say over the network.

## Where the analogy stops

- There is nothing quantum here: no superposition, no interference.
- The rules have no continuous symmetries, no rotations and no boosts, and
  the network is no smooth space.
- Agents carry brains, functions that evolve. Particles carry no such thing,
  and the laws of physics, as far as anyone knows, do not evolve.
- Three rules are global, as above.
- And the "beginning" is a choice of the program, not an event.

## What this asks of the notebook

The second aim adds its own questions, and its own pages, under
[Space and dimension](../README.md#space-and-dimension) in the contents.
Three are studies of worlds already played; four are plans that wait for
rules the [engine](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") does not have yet:

- [Dimensions at scale](space-at-scale.md#dimensions-at-scale). Both rulers at every size
  the notebook has, beside bodies cut from grids: within a world the
  dimension holds across scales, as a finite body's does, and larger worlds
  read more at the same radius, through their hubs.
- [How far does a difference travel?](how-far-does-a-difference-travel.md)
  Damage spreading: the light cone, measured, once random numbers are local.
  A draft plan.
- [Which properties have no scale?](space-at-scale.md#which-properties-have-no-scale) The
  same quantities across many sizes, rescaled: written, from Experiments 2, 8
  and 10.
- [Local rules only](local-rules-only.md). The cull, the share-out and the
  random stream, each made local, and what changes. A draft plan, with what
  round 3 already shows of the local share-out and of mending.
- [A source and a sink](a-source-and-a-sink.md). A world with a flow running
  through it: fed at one node, drained by every agent. A draft plan.
- [Particles](particles.md). Bound tokens, persistent groups, beats: none
  found, in twelve worlds read with nulls and planted patterns.
- [One agent in a sea of average agents](one-agent-in-a-sea-of-average-agents.md).
  The invasion experiment above. A draft plan.

## What we learned

- **The rules were made local, conserving and uniform on purpose**, so that
  space, stable things and life could emerge rather than be built in.
- **Three rules break locality**: the cull, the share-out and the single
  random stream. Making them local is what physics asks, and what open-ended
  evolution asked for independently. B2 has left the cull with nothing to do;
  the other two remain.
- **B1's worlds are spaces of a kind.** They look three-dimensional in how
  their balls grow and how their diameter grows. But a walker reads only two
  dimensions in them: they are full of dead ends, held together by bridges
  ([Is a world a space?](how-many-dimensions-does-a-world-have.md)).
- **A world that cannot break folds.** B2's local rules keep every world
  whole, but deaths mended in a ring fold it into a near small world. Room and
  resilience pull apart.
- **B1's evolved brains spread their stakes evenly, and the rules make that a
  step of the heat equation.** A world that only diffuses ends uniform. A
  world in which something lasting forms will need more: a flow, a gradient,
  something that holds tokens together.
- **Particles and organisations are the same question.** A pattern that
  persists while what carries it changes is what both aims are looking for.
  The nearest so far are a star's dynasty, a place handed down, and chains of
  takeovers that wander.

## Where to go next

- [Is a world a space? Dimension, and what folds it](how-many-dimensions-does-a-world-have.md):
  the dimension of the worlds, measured, and the rules that fold them.
- [Where tokens flow](b1-the-game-and-its-flows.md#where-tokens-flow): the game as a random walk of
  tokens, the other face of the heat equation.
- [Gliders, and who helps whom](cooperation-help-and-gliders.md#gliders-and-who-helps-whom): patterns that
  outlast their parts, looked for in the record of play.
- [What this notebook is about](what-this-notebook-is-about.md): the first
  aim, open-ended evolution, which keeps meeting this one.

## How our view changed

- **14 October 2026.** From 9 October, this page said that the evolved brains
  compute, in effect, the heat equation.
  [What the brains are like](what-the-brains-are-like.md) found them nearly
  blind. Selection made them spread their stakes. The rules turn a spread
  stake into a step of the heat equation
  ([What the brains do, and what the rules do](#what-the-brains-do-and-what-the-rules-do)).
- **14 October 2026.** From 9 October, this page said that kin, like tokens,
  ages and connections, are alike only within one or two steps. Beyond three
  steps, it said, every part of a world is like every other. Agents of one
  genotype cluster within two or three steps
  ([Like next to like](b1-the-network-size-and-scaling.md#like-next-to-like-how-alike-agents-are-at-a-distance)). And
  [Worlds of 100,000 tokens](b1-the-network-size-and-scaling.md#worlds-of-100000-tokens)
  found that lines of descent hold patches. They reach about 7 steps for
  families of 25 iterations back, and about 12 for 200. So a world has
  territories, of lines ([Everywhere the same](#everywhere-the-same)).
- **17 October 2026.** From 14 October, this page said that
  [A world that cannot break](building-b2-and-the-search-for-a-healthy-rich-world.md#building-b2-a-world-that-cannot-break) builds rules for a
  well-knit world. It gave them a ball dimension of 3.7, in a model without
  brains.
  [What folds a world](how-many-dimensions-does-a-world-have.md#what-folds-a-world)
  then read B2's worlds with the full rulers. They are not spaces but nearly
  small worlds, folded by deaths mended in a ring. A dimension read off a
  world's first few steps cannot tell the two apart
  ([A well-knit world](#a-well-knit-world)).
- **24 October 2026.** When the page was rewritten in simple English, four
  statements were checked against the pages that measure them, and
  corrected:
  - From 9 October, the page said that on a tree, the agents within *r*
    steps grow faster than any power of *r*. That holds for a tree in which
    every agent has two children or more. A tree drawn at random among all
    trees has a ball dimension of 2
    ([The rulers, tried on known spaces](how-many-dimensions-does-a-world-have.md#the-rulers-tried-on-known-spaces)).
  - From 9 October, it said that births, like inequality, home stakes and
    genotypes, are the same in worlds of every size. But since 11 October,
    [Worlds of many sizes](b1-the-network-size-and-scaling.md#a-large-world-beside-ten-small-ones)
    has found them a little faster in larger worlds. Births and deaths per
    agent are 13 to 21% higher at 100,000 tokens than at 10,000.
  - From 9 October, it said that the richest agents' tokens follow a clean
    power law. On this day,
    [Power laws, real and apparent](b1-the-network-size-and-scaling.md#power-laws-real-and-apparent-and-how-to-fit-one) read its
    figure again, point by point. At 100,000 tokens the law holds for one
    decade, to about 500 tokens; at 10,000, for two.
  - From 9 October, it said that the share of a world one game cuts off has
    the same distribution at every size.
    [Worlds of many sizes](b1-the-network-size-and-scaling.md#big-worlds-do-not-average-out)
    shows less. The mean, about 2%, and the worst game, 35% to 48%, do not
    change with size. The whole distributions have not been compared.
- **9 November 2026.** From 9 October, the page said that worlds of 60,000
  agents read 3.3 by balls and that within *r* steps lie about *r*^3.3
  agents. Read at five moments of their settled lives instead of after their
  last game, they read 3.0 to 3.2
  ([Dimensions at scale](space-at-scale.md#dimensions-at-scale)).
- **9 November 2026.** From 9 October, the page said that deaths do not come
  in avalanches of every size, the agents one game removes having a typical
  size. [Which properties have no scale?](space-at-scale.md#which-properties-have-no-scale)
  compared the whole distributions at eight sizes. Most games remove a few
  agents, but the pieces a game cuts off follow P(*s*) ∝ *s*^−2 up to the size
  of the world, and the big cuts keep their share at every size.
- **12 December 2026.** A section on why agents and links are limited, at the author's word that physics was the first source of the rules; the cost of a world measured ([Computational complexity](computational-complexity.md)).
- **12 December 2026, later.** At the author's proposal a critical state, the same at every scale, became a goal of the research: [A critical state as a goal](#a-critical-state-as-a-goal-12-december-2026), with what the literature tests for and how a false one is told apart.

## References

- Adami, C. (1995). Self-organized criticality in living systems. *Physics Letters A* 203, 29–32.
- Ambjørn, J., Jurkiewicz, J. and Loll, R. (2005). Spectral dimension of the universe is scale dependent. *Physical Review Letters* 95, 171301.
- Bak, P. and Sneppen, K. (1993). Punctuated equilibrium and criticality in a simple model of evolution. *Physical Review Letters* 71, 4083–4086.
- Bak, P., Tang, C. and Wiesenfeld, K. (1987). Self-organized criticality: an explanation of 1/*f* noise. *Physical Review Letters* 59, 381–384.
- Boltzmann, L. (1886). *Der zweite Hauptsatz der mechanischen Wärmetheorie*. Lecture to the Imperial Academy of Sciences, Vienna.
- Bombelli, L., Lee, J., Meyer, D. and Sorkin, R. D. (1987). Space-time as a causal set. *Physical Review Letters* 59, 521–524.
- Bornholdt, S. and Rohlf, T. (2000). Topological evolution of dynamical networks: global criticality from local dynamics. *Physical Review Letters* 84, 6114–6117.
- Bénard, H. (1900). Les tourbillons cellulaires dans une nappe liquide. *Revue générale des sciences pures et appliquées* 11, 1261–1271 and 1309–1328.
- Clauset, A., Shalizi, C. R. and Newman, M. E. J. (2009). Power-law distributions in empirical data. *SIAM Review* 51, 661–703.
- Corominas-Murtra, B., Seoane, L. F. and Solé, R. (2018). Zipf's law, unbounded complexity and open-ended evolution. *Journal of the Royal Society Interface* 15, 20180395.
- Derrida, B. and Weisbuch, G. (1986). Evolution of overlaps between configurations in random Boolean networks. *Journal de Physique* 47, 1297–1303.
- Fey, A., Levine, L. and Wilson, D. B. (2010). Driving sandpiles to criticality and beyond. *Physical Review Letters* 104, 145703.
- Friedman, N., Ito, S., Brinkman, B. A. W., Shimono, M., DeVille, R. E. L., Dahmen, K. A., Beggs, J. M. and Butler, T. C. (2012). Universal critical dynamics in high resolution neuronal avalanche data. *Physical Review Letters* 108, 208102.
- Gardner, M. (1970). Mathematical games: the fantastic combinations of John Conway's new solitaire game "life". *Scientific American* 223(4), 120–123.
- Hidalgo, J., Grilli, J., Suweis, S., Muñoz, M. A., Banavar, J. R. and Maritan, A. (2014). Information-based fitness and the emergence of criticality in living systems. *Proceedings of the National Academy of Sciences* 111, 10095–10100.
- Jefferson, D. R. (1985). Virtual time. *ACM Transactions on Programming Languages and Systems* 7, 404–425.
- Langton, C. G. (1990). Computation at the edge of chaos: phase transitions and emergent computation. *Physica D* 42, 12–37.
- Meshulam, L., Gauthier, J. L., Brody, C. D., Tank, D. W. and Bialek, W. (2019). Coarse graining, fixed points, and scaling in a large population of neurons. *Physical Review Letters* 123, 178103.
- Metz, J. A. J., Nisbet, R. M. and Geritz, S. A. H. (1992). How should we define 'fitness' for general ecological scenarios? *Trends in Ecology & Evolution* 7, 198–202.
- Morowitz, H. J. (1968). *Energy Flow in Biology*. New York: Academic Press.
- Newman, M. E. J., Fraser, S. M., Sneppen, K. and Tozier, W. A. (1997). Comment on "Self-organized criticality in living systems". *Physics Letters A* 228, 202–204.
- Nicolis, G. and Prigogine, I. (1977). *Self-Organization in Nonequilibrium Systems*. New York: Wiley.
- Noether, E. (1918). Invariante Variationsprobleme. *Nachrichten von der Gesellschaft der Wissenschaften zu Göttingen, Mathematisch-Physikalische Klasse*, 235–257.
- Priesemann, V. and Shriki, O. (2018). Can a time varying external drive give rise to apparent criticality in neural systems? *PLoS Computational Biology* 14, e1006081.
- Salmon, J. K., Moraes, M. A., Dror, R. O. and Shaw, D. E. (2011). Parallel random numbers: as easy as 1, 2, 3. *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC11)*.
- Schrödinger, E. (1944). *What Is Life?* Cambridge: Cambridge University Press.
- Sethna, J. P., Dahmen, K. A. and Myers, C. R. (2001). Crackling noise. *Nature* 410, 242–250.
- Song, C., Havlin, S. and Makse, H. A. (2005). Self-similarity of complex networks. *Nature* 433, 392–395.
- Touboul, J. and Destexhe, A. (2017). Power-law statistics and universal scaling in the absence of criticality. *Physical Review E* 95, 012413.
- Vespignani, A., Dickman, R., Muñoz, M. A. and Zapperi, S. (1998). Driving, conservation, and absorbing states in sandpiles. *Physical Review Letters* 81, 5676–5679.
- Wheeler, J. A. and Ford, K. (1998). *Geons, Black Holes, and Quantum Foam: A Life in Physics*. New York: W. W. Norton.
- Wilting, J. and Priesemann, V. (2018). Inferring collective dynamical states from widely unobserved systems. *Nature Communications* 9, 2325.
- Wolfram, S. (2020). A class of models with the potential to represent fundamental physics. *Complex Systems* 29(2), 107–536.

<!-- turns -->
---

[Space and dimension](../README.md#space-and-dimension) · [Computational complexity: what a world costs to run](computational-complexity.md) →

**Also about:** [Start here](../README.md#start-here).

> [!info]- Pages that link here (23)
> [What this notebook is about](what-this-notebook-is-about.md) · [What open-ended evolution needs here: the map](what-open-ended-evolution-needs-here.md) · [Questioning the mechanics](questioning-the-mechanics.md) · [The rules in detail](rules-in-detail.md) · [Measuring a network: connections, hubs, distances and cuts](measuring-networks.md) · [Computational complexity: what a world costs to run](computational-complexity.md) · [Is a world a space? Dimension, and what folds it](how-many-dimensions-does-a-world-have.md) · [Measuring space: dimension and the random twin](measuring-space.md) · [Local rules only](local-rules-only.md) · [How far does a difference travel?](how-far-does-a-difference-travel.md) · [Particles: patterns that outlast what carries them](particles.md) · [A world as a Wolfram model: rewrites, light cones and curvature](a-world-as-a-wolfram-model.md) · [A source and a sink](a-source-and-a-sink.md) · [What a brain can compute](what-a-brain-can-compute.md) · [One agent in a sea of average agents](one-agent-in-a-sea-of-average-agents.md) · [Measuring health: criteria, the health bar and diversity](measuring-health.md) · [What B1 is, and what stood in its way](what-the-baseline-world-is.md) · [B1: lives and wealth](b1-lives-and-wealth.md) · [B1: the game and its flows](b1-the-game-and-its-flows.md) · [B1: the network, size and scaling](b1-the-network-size-and-scaling.md) · [Rounds 1 and 2 of the screen, and the criteria they were judged by](rounds-1-and-2-of-the-screen.md) · [Space at scale (side study)](space-at-scale.md) · [Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md)
<!-- /turns -->

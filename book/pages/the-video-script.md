# A video: Graph of Life, built step by step

> [!question] Questions of this page
> - What story does the video tell, and in what order?
> - What did each stage of the build do when it was run?
> - What is known about the other algorithms and ideas the video shows?

## In short

The video tells how an artificial-life algorithm could be invented, as a
search: each act tries something, runs it, and finds what is still missing.
It opens with other people's algorithms and with the one thing they share: a
space that was fixed before anything lived in it. Then it builds Graph of
Life one rule at a time. Every run it shows is a real run of the code on the
screen.

The plan has ten acts and about thirty minutes. The author speaks the
narration. The build has been played once, stage by stage, with a small
script. Each stage failed in a way that asks for the next rule: the world
exploded, then froze, then drowned in links, then fell to a single [brain](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions."). With
[mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.") it lives, but one [agent](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") keeps growing rich enough to empty it. A
[healthy world](measuring-health.md#the-definition-in-force-health-of-9-november-2026 "A world scored high by health as the author defined it on 9 November 2026: six criteria from fifteen measures, each against round 3's living worlds. Since 11 November health only filters.") is not reached yet; the next stages look for it.

The order of the video is not the order in which the algorithm was really
found. It is a reconstruction, and the video says so in one sentence. What is
true in it is every run.

## The ten acts

| act | name | what it shows | about |
|---|---|---|---|
| 1 | The dream | Famous algorithms running: a few rules, and things nobody wrote. None of them keeps inventing. | 4 min |
| 2 | The stage is the problem | A grid has favoured directions. Lenia hides them, at a price. Real space is no grid. A grid becomes a network. | 3 min |
| 3 | Who draws the network? | It is fixed; chance draws it; a law from outside rewrites it; or those who live on it build it. | 2 min |
| 4 | First try: it explodes | A brain on every node may have children, link and unlink. | 3 min |
| 5 | Something must be scarce | [Tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes."). The world can no longer explode, but it freezes. | 3 min |
| 6 | Someone has to lose | The game. Now there is death, but the links explode. | 4 min |
| 7 | Links must be scarce too | A link nobody stakes across is cut. Now there is shape, but one brain takes everything. | 3 min |
| 8 | Variation | Every copy of a brain is changed a little. The world lives, and a rich agent empties it. | 3 min |
| 9 | The first living world | The fix for the rich agent, a long run, and the speed limit shown on the grown world. | 3 min |
| 10 | What was found, and what was not | Evolution levels off. What is open. | 2 min |

Three things stay on the screen through acts 4 to 9, so that the stages can
be compared:

- **one dashboard**: agents, links, the most links one agent has, the richest
  agent's share of all tokens, and how many different brains are left;
- **a card of the rules so far**, one line longer in each act;
- **the same start**: 100 agents in a ring, and from act 5 on 10,000 tokens.

## Act by act

### 1. The dream

**The point.** People have written very small programs in which things
appear that nobody wrote. That is what makes inventing such a program worth
trying.

**On the screen**, each for ten to twenty seconds, each written again for
the video from its published rules:

| algorithm | by, year | the rule in one sentence | what appears | the space it lives in |
|---|---|---|---|---|
| Game of Life | John Conway, 1970 | A dead cell with three live [neighbours](the-world.md#the-network "An agent joined to another by a connection.") is born; a live cell with two or three stays alive. | Gliders, and a gun that makes a glider every 30 steps. | A square grid. |
| Langton's ant | Chris Langton, 1986 | On a white cell turn right, on a black cell turn left; flip the cell and step. | About 10,000 steps of mess, and then a road, built without end. | A square grid. |
| Gray–Scott reaction and diffusion | Gray and Scott; the idea is Alan Turing's, 1952 | Two substances spread, and one feeds on the other. | Spots that grow and divide in two. | A square grid. |
| Boids | Craig Reynolds, 1987 | Keep apart, turn the way your neighbours fly, stay close to them. | A flock. | A plane or a room, given. |
| Particle Life | Jeffrey Ventrella ("Clusters") | Kinds of particles pull or push each other, each pair by its own number. | Cells, chasers, skins. | A plane, given. |
| Lenia | Bert Chan, 2018 | Like the Game of Life, but smooth: each cell reads a round ring of cells about it and grows or fades a little. | Creatures that glide in any direction. | A fine square grid that stands for a plane. |
| Tierra | Tom Ray, 1991 | Programs copy themselves in a block of memory, with mistakes. | Parasites, then hosts immune to them: evolution, for a while. | A block of computer memory. |

**Words that fit here.** "More is different" (Philip Anderson, 1972).
Aristotle: "the whole is something besides the parts". And John von Neumann,
who saw that below a certain size such a process runs down, but above it can
become "explosive".

**The turn.** None of these has been shown to keep inventing. The field's own
summary in 2019 was that its "work is not done": worlds run out of new things
once the space of what they can make is used up. The one thing we know that
never ran out is life on Earth. Darwin's last sentence: "endless forms most
beautiful and most wonderful have been, and are being, evolved".

### 2. The stage is the problem

**The point.** In every algorithm of act 1 the space was there first, drawn
by the programmer. And a grid is a poor space: it is not the same in every
direction.

**On the screen.**

- **The square.** In the Game of Life nothing moves faster than one cell a
  step, and a diagonal step counts as one. So after *t* steps a signal has
  reached a square, not a circle: along the diagonal it gets 1.41 times as
  far. The grid has favoured directions. (Its glider moves at a quarter of
  that speed, its fastest ships at half.)
- **It matters.** The first gas made of particles on a square grid (Hardy,
  Pomeau and de Pazzis, 1973) flowed wrongly: its whirls came out square. It
  took a grid of hexagons to repair that (Frisch, Hasslacher and Pomeau,
  1986). In three [dimensions](measuring-space.md#three-ways-to-measure-a-networks-dimension "How fast the number of agents within a distance grows with the distance: as its square in a plane, its cube in space.") no regular grid is good enough; the repair used
  a grid in four dimensions (d'Humières, Lallemand and Frisch, 1986).
- **Lenia's way out, and its price.** Lenia keeps the grid but makes it fine,
  and lets every cell read a round neighbourhood that reaches 13 cells out: 528 cells
  instead of the Game of Life's 8, with numbers instead of on and off. A
  creature turned by 77 [degrees](measuring-networks.md#degree "The number of an agent's connections: how many neighbours it has.") then shows "no visible effect". But the
  paper's own word is that patterns are "minimally affected", not unaffected.
  And the space is still flat, still fixed, and still given: nothing that
  lives in it can change it.
- **Real space.** The only world we know in which evolution never stopped is
  not a grid. Light has been found to travel equally fast in every direction
  to about one part in a billion billion. And its space is not fixed either:
  "Spacetime tells matter how to move; matter tells spacetime how to curve"
  (John Wheeler).
- **A grid becomes a network.** The lit cells of a grid become agents, the
  grid fades, and links are drawn between them. A grid is one network among
  many. In a network, who your neighbours are is the only kind of place there
  is.

### 3. Who draws the network?

**The point.** If space is a network, something has to say how it changes.
There are four answers, and all four have been tried.

| the answer | examples | who decides |
|---|---|---|
| **It is fixed.** | Cellular automata played on a network. | The programmer, once. |
| **Chance draws it.** | Random networks (Erdős and Rényi, 1959); networks in which new nodes prefer well-linked ones (Barabási and Albert, 1999). | Dice. Nothing competes. |
| **A law from outside rewrites it.** | Grids whose links depend on their cells (Ilachinski and Halpern, 1987); the Wolfram Physics Project (2020), where one rule rewrites a hypergraph and dimension and a speed limit come out. | One rule, chosen by the researcher. That hypergraph grows without end. |
| **Those who live on it build it.** | Slime mould that grew a network like Tokyo's railways (Tero and others, 2010); players of a game who may drop a neighbour and pick another (Zimmermann, Eguíluz and San Miguel, 2004). | The inhabitants. |

The video takes the fourth answer and goes one step further than the games
on networks: its inhabitants have brains that are inherited, they have
children, and they live on something scarce. A short search found no earlier
work that puts these together; that is "none found", not "there is none".

### 4. First try: it explodes

**The rule.** On every node sits an agent with a small brain, a neural
network drawn at random. Each step, the brain looks at the agent and at each
neighbour and answers three questions: have a child? join the child to this
neighbour? cut the link to this neighbour?

**The run.** The 100 agents are 134 after one step, 1,195 after six and
62,170 after twelve, with 3,565,915 links between them; one agent alone has
4,095 neighbours, twice as many as the step before. Here the run was stopped.
A third of the brains drawn at random said "have a child" in the first
step, and a child has its parent's brain; soon nearly every agent says it.

**What is missing.** Nothing is scarce, and nobody can die.

### 5. Something must be scarce

**The rule.** The world holds 10,000 tokens, and none is ever made or
destroyed. A child needs tokens, and they come from its parent. An agent
without tokens is dead.

**The run.** The world grows fast, to 3,947 agents in twelve steps, and
then slows down: an agent gives its child a share of its tokens, rounded
down, and after a few gifts that share is less than one token. At 4,104
agents it stops. From iteration 49 on
nothing changes at all: the same agents, the same 11,777 links, the same
tokens, for as long as one cares to watch. The world can no longer explode.
It can no longer do anything.

**What is missing.** Nobody can lose anything. A token, once held, is never
at risk.

### 6. Someone has to lose

**The rule.** Every step, every agent stakes all its tokens on places: its
own and its neighbours'. Each place goes to whoever staked most on it, with
every token staked there, and the winner's brain is copied into it. So a
token is health and ammunition at once: to take a place an agent has to move
tokens off its own. A part of the network cut off from the largest piece is
no longer part of the world; its tokens are dealt out among the living.

**The run.** Now agents die, and brains with them: of the 100 brains of the
start, 38 are left after seven iterations and 12 after thirty-one. The
tokens do their work, and the world never holds more agents than tokens. But
every child adds links, and nothing ever takes one away from a living
agent. After 14 iterations there are 121,775 links, after 31 there are
1,232,477 among 4,053 agents: 304 links an agent, and one agent with 1,082
neighbours. Each agent has to look at every neighbour, so each step is
slower than the last. Here the run was stopped.

**What is missing.** Tokens keep the number of agents down, but nothing keeps
the number of links down.

### 7. Links must be scarce too

**The rule.** A link lives only as long as it is used: one that no token was
staked across, in either direction, is cut. The brain no longer decides about
cutting; the stakes do. And since a used link needs at least one token, a
world of 10,000 tokens can never hold more than 10,000 links after a game.

**The run.** The links stay few: two or three an agent, never more than 5,267
in all. The world has a shape now. But the brains go fast: 6 are left after
ten iterations, 3 after twenty, and from iteration 99 a single brain holds
every place. Its world then shrinks, from 2,404 agents to 202, and stays
there: one agent with 168 links and 43% of all tokens in the middle, and
83% of the others hanging on it by a single link. A [star](measuring-networks.md#stars-and-hubs "An agent joined to far more agents than most; a star is a world held together by a single hub.").

**What is missing.** There is selection, but nothing to select from. Brains
are only ever copied, so their number can only fall.

### 8. Variation

**The rule.** Every copy of a brain, at birth and when a place is taken, is
changed a little.

**The run.** The world no longer settles. It lives through all 400
iterations, but in booms and busts: 1,197 agents at iteration 20, 113 at
iteration 200, and at iteration 260 only 17, when one agent held up to 69%
of all tokens. Sixty iterations later there are 1,374 again, and at the end
130. The shape is better than a star (the best-linked agent has 22 links at
the end), but a world that falls to 17 agents is one bad step from its end.

**What is missing.** Something that stops one agent from holding everything.

### 9. The first living world

Not reached yet. A first try replaced the highest bidder by a raffle, in
which every token staked on a place is a ticket for it. That world is
steadier, between 563 and 2,332 agents. But from iteration 150 one agent
grows rich: 29% of all tokens, then 46%, and from iteration 276 over half
for 85 iterations in a row, before it loses them again. And many agents
hang on the world by a single link: 45% of them at iteration 100, 29% at
the end.

The notebook knows this problem from its own worlds
([A world of equals](a-world-of-equals.md)). The act will show the fix that
works in the small script, a long run of it, and the world's speed limit: a
piece of news started at one agent spreads one ring of neighbours a step, and
on a grown world that ring is round, where act 2's was a square.

### 10. What was found, and what was not

What the notebook found in the full [engine](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.")
([Where the search stands](where-the-search-stands.md)): worlds that live,
with a shape of their own, in which brains get better at their game for some
hundreds of iterations and then stop. Why they stop is open. The video ends
on the open question, and on the last sentence of Turing's paper of 1950:
we can only see a short way ahead, but "plenty there that needs to be done".

## What the stages did

One world for each stage: 100 agents in a ring, 10,000 tokens from stage 2
on, [seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") 1. These are single runs, first looks and not findings.

| stage | rule added | played | agents | links | what happened |
|---|---|---|---|---|---|
| 1 | a brain on every node: children, links, cuts | 12 steps, stopped | 62,170 | 3,565,915 | Everything doubles. |
| 2 | tokens | 80 | 4,104 | 11,777 | Nothing changes from iteration 49. |
| 3 | the game; only the largest piece lives | 31, stopped | 4,053 | 1,232,477 | Brains fall from 100 to 12; links explode. |
| 4 | unused links are cut | 400 | 202 | 225 | One brain from iteration 99; a star, its centre holding 43% of the tokens. |
| 5 | every copy is changed a little | 400 | 17 to 1,562 | at most 4,651 | Alive, in booms and busts; one agent up to 69% of the tokens. |
| 6 | a raffle instead of the highest bidder | 400 | 563 to 2,332 | at most 5,334 | Steadier; one agent over half of the tokens for 85 iterations. |

Agents and links are those at the end of the run; for stages 5 and 6 they are
the range from iteration 20 on.

A world that passes a million agents or a million links is stopped, because
its next step would take the script hours.

> [!example]- How to play the stages again
> The script is `research/video/life.py`: a world of three tables (links,
> tokens, brains) and one function for an iteration, in which each stage
> switches one more rule on. It is not the notebook's engine; it is the same
> idea with everything left out that the story can do without.
>
> 1. `python3 research/video/life.py 1-free 20 1 3,6,9` plays stage 1 for at
>    most 20 iterations with seed 1 and keeps pictures of iterations 3, 6 and
>    9. The other stages are `2-tokens` (80 iterations), `3-game` (150),
>    `4-cut`, `5-mutation` and `6-raffle` (400 each).
> 2. Each run writes what it counted after every iteration to
>    `research/video/out/stages/<stage>-s1.json`.
> 3. `python3 research/video/stages.py` prints the numbers of this page from
>    those files.

## Where the facts of acts 1 to 3 come from

The facts were looked up on 3 December 2026; each was read in the source
named, unless marked.

- **The algorithms of act 1.** Lenia: B. W.-C. Chan, *Lenia: Biology of
  Artificial Life*, Complex Systems 28(3), 2019 (the numbers of act 2 are
  from its text; the count of 528 cells within 13 is our own). Tierra: T.
  Ray, *Evolution, Ecology and Optimization of Digital Organisms*, 1992.
  Boids: C. Reynolds, 1987. Langton's ant, the glider gun, Gray–Scott: the
  usual descriptions (Wikipedia; K. Sims' page on reaction and diffusion).
  Particle Life's rule differs between its versions.
- **Not open-ended yet.** N. Packard and others, *An Overview of Open-Ended
  Evolution: Editorial Introduction to the Open-Ended Evolution II Special
  Issue*, Artificial Life 25(2), 2019.
- **The square.** That a signal in the Game of Life reaches a square is our
  own reasoning from its rule; the speeds are the known ones.
- **Gases on grids.** The models of 1973 and 1986, as described in
  Wikipedia's article on lattice gas automata.
- **Real space.** M. Nagel and others, 2015: the speed of light is the same
  in every direction to about 10⁻¹⁸. Wheeler's sentence is from *Geons, Black
  Holes, and Quantum Foam*, page 235.
- **Act 3.** S. Wolfram's announcement of April 2020; A. Tero and others,
  Science 327, 2010; M. Zimmermann, V. Eguíluz and M. San Miguel, Physical
  Review E 69, 2004; T. Gross and B. Blasius, *Adaptive coevolutionary
  networks: a review*, 2008. Not read in the original: Erdős and Rényi;
  Ilachinski and Halpern (abstract only).
- **The quotations.** Anderson: Science 177, 1972 (title). Aristotle:
  *Metaphysics* VIII 6, in Ross's translation; "greater than the sum of its
  parts" is a later paraphrase. Von Neumann: *Theory of Self-Reproducing
  Automata*, 1966. Darwin: *On the Origin of Species*, 1859, last sentence.
  Turing: *Computing Machinery and Intelligence*, 1950, last sentence.

## The first draft

A first opening was made on 3 December 2026: seven scenes that state the
goal directly (a closed world, a space made by its inhabitants, brains under
pressure, a speed limit). The author found that it did not feel discovered,
and asked for the build above. Two of its scenes carry over: the grid that
becomes a network (act 2) and the news that spreads one ring a step (act 9).
Its scenes are still `research/video/prologue.py`.

## An idea for later: a world that computes

The author's idea of 3 December 2026: force a behaviour on the agents and a
shape on the network, with no evolution, so that the world computes
something, as computers have been built in the Game of Life. It would show
what the algorithm can do in principle. It is not started.

## Where to go next

- [One iteration, step by step](one-iteration.md): the rules of the full
  engine, which the video's script cuts down.
- [A world of equals](a-world-of-equals.md): the notebook's own meeting with
  the agent that grows too rich.
- [Where the search stands](where-the-search-stands.md): what the notebook
  has found.

## How this was made

The pictures are drawn with manim; their look is `research/video/style.py`.
The stages are played by `research/video/life.py` and read by
`research/video/stages.py`. The narration, sentence by sentence with the
time each one starts, is written act by act as the pictures are made.

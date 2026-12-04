# A video: Graph of Life, built step by step

> [!question] Questions of this page
> - What does the video say and show, second by second?
> - What did each stage of the build do when it was run?
> - Where do its facts about other algorithms come from, and how is it made?

## In short

The video tells how an artificial-life algorithm could be invented, as a
search: each act tries something, runs it, and finds what is still missing.
It opens with other people's algorithms and with the one thing they share: a
space that was fixed before anything lived in it. Then it builds Graph of
Life one rule at a time, with a small script, and every run it shows is a
real run of that script.

The first cut is made: twelve acts, about twenty minutes, without sound.
The author speaks the narration over it; this page is the script, with the
time at which each sentence starts. The build went like this: the world
exploded, then froze, then drowned in links, then fell to a single [brain](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.");
with [mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.") it lived in booms and busts round one rich [agent](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions."); a raffle
and brains that keep changing cured that and gave a [hub](measuring-networks.md#stars-and-hubs "An agent joined to far more agents than most; a star is a world held together by a single hub.") of links; and a
link that needs both its ends gave the first world that lived fifteen
hundred iterations with its [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") and links spread out.

Three things are not as tidy as the video's story:

- The order is a reconstruction. The algorithm was not found in this
  order, and the last act says so.
- The last world is one run. A second run with another [seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") also lived
  1,500 iterations, but for a while one agent had 1,579 links in a world
  of 1,837 agents, and one agent held up to 45% of the tokens, before that
  hub fell apart again.
- The last rule (a link needs both its ends) is new. The notebook's [engine](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.")
  does not have it.

## How to read the script

- **Time** is where the sentence starts, in minutes and seconds from the
  start of the video.
- **On the screen** says what you see when you start speaking. Wait for
  it; every scene leaves room.
- **You say** is the narration. Speak at an easy pace, about two words a
  second.

## The script

<!-- script -->
### Act 1: The dream (from 0:00)

| time | on the screen | you say |
|---|---|---|
| 0:00 | A grid of cells, some lit. They flicker, and small shapes fly out of a larger one. | This is a grid of cells. Each cell is on or off, and one small rule says what it will be a moment later. |
| 0:11 | The shapes keep coming, one every thirty steps. | Nobody put these little gliders in. No line of the program says: build a gun that shoots them. They are just what the rule does. |
| 0:22 | The title: Graph of Life. Inventing an artificial life. | This video is about inventing a rule like that yourself. And about how many times it goes wrong on the way. |
| 0:31 | The Game of Life, John Conway, 1970, with its rule and its space. | The Game of Life, by John Conway, 1970. A dead cell with three live [neighbours](the-world.md#the-network "An agent joined to another by a connection.") is born. A live cell with two or three stays alive. That is all, and you can build a computer inside it. |
| 0:47 | Langton's ant makes a mess, and then a road. | Langton's ant. On a white cell it turns right, on a black cell left, flips the cell and steps on. For ten thousand steps it makes a mess. And then it starts to build a road, and nobody has proved that it always must. |
| 1:06 | Spots that grow and divide in two. | Two substances that spread, and one feeds on the other. Alan Turing proposed in 1952 that animals get their patterns like this. With the right two numbers, the spots divide like cells. |
| 1:22 | Coloured streaks gather into flocks. | Craig Reynolds's boids. Every bird follows three rules about its nearest neighbours. No bird knows that there is a flock. |
| 1:38 | Coloured particles gather into small moving clusters. | Particle Life. Each colour pulls or pushes each other colour, by numbers picked at random. Out come things that look like cells, hunting each other. |
| 1:54 | A glowing creature glides across the picture. | And Lenia, by Bert Chan: the Game of Life made smooth. Its creatures glide in any direction, and hundreds of kinds of them have been found. |
| 2:10 | The word: emergence. | This is called emergence. Simple rules below, and above them something the rules never mention. |
| 2:19 | Two short quotations: Aristotle, and Philip Anderson, 1972. | Aristotle said that the whole is something besides its parts. The physicist Philip Anderson needed three words: more is different. |
| 2:30 | Tierra, Tom Ray, 1991: programs that copy themselves, with mistakes. | In 1991 Tom Ray went a step further. His programs copied themselves, with mistakes, in a block of computer memory. Parasites evolved, and then hosts that were immune to them. Evolution, in a computer. |
| 2:46 | And then: nothing new. | And then it ran out. That is the open problem. Life on Earth has been inventing for four billion years. No program has yet been shown to do the same. |
| 2:59 | All six algorithms run side by side. | So look at them once more, side by side. What do they have in common? |
| 3:07 | A grid is drawn over each of them. | Each lives in a space that was there before anything was alive. A grid of cells. A flat plane. The programmer drew it, and nothing that lives there can change it. |
| 3:20 | The pictures fade. The grids stay, as points joined to their neighbours. | But a grid is a special case of something more general. Take the cells as points, and join each one to its neighbours. |
| 3:30 | The points come loose from their rows, and the six nets flow into one. | Nothing says the points must sit in rows. This is a network, a graph. Who is whose neighbour is all the space there is. |
| 3:41 | The question. | What if an artificial life could be defined in this more general kind of space? |

### Act 2: Why not simply a grid? (from 3:49)

| time | on the screen | you say |
|---|---|---|
| 3:49 | A grid; one cell lights up. | Why bother? Because a grid is a poor kind of space. In the Game of Life nothing travels faster than one cell in one step. |
| 4:00 | The light spreads, step by step, as a growing square. | But a step along the diagonal counts as one step too. So after ten steps a signal has reached a square, not a circle. |
| 4:12 | A circle is drawn inside the square. | Along the diagonal it gets forty percent further. This world has favoured directions. |
| 4:22 | A square grid of arrows; then a grid of hexagons. | That is not only ugly. In 1973 physicists built a gas from particles hopping on a square grid. It flowed wrongly: its whirls came out square. |
| 4:35 | 1986: hexagons. In three [dimensions](measuring-space.md#three-ways-to-measure-a-networks-dimension "How fast the number of agents within a distance grows with the distance: as its square in a plane, its cube in space."): a grid in four. | It took a grid of hexagons to repair that. And in three dimensions no regular grid is good enough at all. The repair needed a grid in four. |
| 4:47 | Lenia's creature, and the ring of cells one cell reads. | Lenia finds another way out. It keeps the grid but makes it fine, and lets every cell read a round neighbourhood, thirteen cells out. |
| 4:59 | 8 cells beside 528 cells. | Its creatures really do move the same in every direction, or very nearly. The price: every cell now reads five hundred and twenty-eight others, where the Game of Life reads eight. |
| 5:12 | Still flat. Still fixed. Still given. | And the space is still flat, still fixed, and still given. |
| 5:20 | The same in every direction, to one part in a billion billion. | The one world in which evolution never stopped is not like that. As far as anyone can measure, light travels equally fast in every direction. |
| 5:31 | John Wheeler's sentence about matter and space. | And its space is no fixed stage. Matter tells it how to curve. What lives there shapes the place it lives in. |
| 5:42 | No grid: a network. But which one? | So, no grid. A network. But that only moves the question. Which network? And who decides how it changes? |

### Act 3: Who draws the network? (from 5:52)

| time | on the screen | you say |
|---|---|---|
| 5:52 | 1. It is fixed. A small network whose points blink. | One answer: nobody. The network is drawn once, and stays as it is. That is the grid again, in other clothes. |
| 6:05 | 2. Chance draws it. Points arrive and join the well-connected ones. | A second answer: chance. Throw dice for every link, or let new points arrive and prefer the well-connected ones. Such networks grow, but nothing in them competes. |
| 6:20 | 3. A law from outside rewrites it. One rule, applied again and again; the network grows. | A third: one law, from outside, that rewrites the network piece by piece. That is the idea of the Wolfram Physics Project, where dimension and even a speed limit come out of a single rule. But the researcher picks the rule, and that network grows without end. |
| 6:41 | 4. Those who live on it build it. A slime mould; Tokyo's railways. | And a fourth: let those who live on the network build it. A slime mould does this. Put food where the cities around Tokyo are, and it grows something close to the railway map. |
| 6:59 | The plan: a creature on every node, with the pen in its hand. | That is the answer I wanted. Put a creature on every node, and give it the pen. Then run it, and see what is missing. |

### Act 4: First try: it explodes (from 7:11)

| time | on the screen | you say |
|---|---|---|
| 7:11 | Code: a world of three tables, started as a ring. | The world is three tables. Who is linked to whom. How many tokens each one holds; we will need those later. And a brain for everyone. It starts as a ring of a hundred. |
| 7:26 | Code: the brain, a small neural network. | A brain is a small neural network: numbers in, numbers out. It reads a few numbers about its owner and about one neighbour, and answers. Nobody trains it. It is drawn at random. |
| 7:41 | Code: a child, its links, a cut. Beside it a small network does the same. | Each step, every agent asks its brain three things. Shall I have a child? Then the child is a new node, with a copy of my brain. Shall the child be joined to this neighbour? And shall I cut my link to that one? |
| 8:00 | Run it. | Run it. |
| 8:04 | 100 agents in a ring. | A hundred agents, in a ring. |
| 8:09 | The ring thickens and swells, faster with every step. | After one step there are a hundred and thirty-four. After six, twelve hundred. Every agent whose brain says 'have a child' has one, in every step, and so do its children. |
| 8:31 | After 12 steps: 62,170 agents, 3,565,915 links. | Twelve steps in: sixty-two thousand agents, three and a half million links, and my computer gives up. |
| 8:42 | What is missing? Nothing is scarce. | It explodes. Of course it does. Nothing here is scarce, so nothing ever has to stop. |

### Act 5: Something must be scarce (from 8:50)

| time | on the screen | you say |
|---|---|---|
| 8:50 | Code: 10,000 tokens, shared out. | So something must be scarce. I give the world a fixed pile of tokens: ten thousand. None are ever made, and none destroyed. |
| 9:03 | Code: a child gets a share of its parent's tokens. | A child now costs something. Its parent has to give it tokens, and how many is the brain's choice. Whoever gives nothing has no child. |
| 9:18 | Code: no tokens, no agent. | And an agent with no tokens left is dead. |
| 9:26 | The world grows, and then slows down. | Run it. It grows fast again. And then it slows down: a gift is a share of what the parent has, rounded down, and soon that share is less than one token. |
| 9:41 | 4,104 agents. Nothing changes any more. | At four thousand one hundred and four agents it stops. And then nothing happens. Ever. The same agents, the same links, the same tokens. |
| 9:53 | What is missing? Nobody can lose. | This world can no longer explode. But it cannot do anything else either. Nobody can lose what they have. |

### Act 6: Someone has to lose (from 10:02)

| time | on the screen | you say |
|---|---|---|
| 10:02 | Code: every agent stakes its tokens on its own node and its neighbours'. | So someone has to be able to lose. Here is the game. Every step, every agent takes all its tokens and places them on the nodes around it: its own, and its neighbours'. |
| 10:18 | Code: the highest stake wins the node. Tokens fly, and a colour is copied. | Then every node goes to whoever placed most on it. The winner's brain is copied into that node. And the node keeps every token placed there, the losers' too. |
| 10:35 | A token is health and ammunition. | So a token is two things at once. It is your life: with none, you are dead. And it is your ammunition: to take a neighbour's place, you must move tokens off your own. The game is an old one, Colonel Blotto, and it has no best move. |
| 10:56 | Code: only the largest piece lives; its tokens come back. | One more thing. If a piece of the network is cut off, I follow the larger piece, and deal the lost piece's tokens out among the living. The world stays one world, with ten thousand tokens. |
| 11:10 | Agents die. Colours vanish. | Run it. Now agents die, and brains with them. Of the hundred I started with, thirty-eight are left after seven steps. |
| 11:26 | The picture fills with links. | But look at the links. Every child adds some, and nothing ever takes one away. |
| 11:36 | After 31 steps: 1,232,477 links among 4,053 agents. | A hundred and twenty thousand links after fourteen steps. One point two million after thirty-one. The tokens keep the agents down. Nothing keeps the links down. |

### Act 7: Links must be scarce too (from 11:47)

| time | on the screen | you say |
|---|---|---|
| 11:47 | Code: a link across which no token was staked is cut. | Links have to be scarce too. But I do not want a number, like 'at most ten links each'. So: a link has to be used. If no token was placed across it in a game, it is cut. |
| 12:03 | 10,000 tokens: at most 10,000 links. | That ties the links to the tokens. A link in use needs at least one token, so ten thousand tokens can never hold more than ten thousand links. And the brain no longer decides about cutting. Its stakes do. |
| 12:20 | A sparse network with a shape, changing. | Run it. For the first time this looks like something. Few links, a shape, and things moving. |
| 12:34 | Fewer and fewer colours. From step 99: one. | But watch the colours. Every colour is a brain. Six are left after ten steps, three after twenty. And at step ninety-nine, a single brain owns every node. |
| 12:49 | 202 agents round a single rich one. | Its world shrinks to two hundred agents hanging on one rich one, a star, and stays like that. |
| 13:03 | What is missing? Nothing new can appear. | There is selection now. But nothing to select from. Brains are only ever copied, so their number can only fall. |

### Act 8: Variation (from 13:12)

| time | on the screen | you say |
|---|---|---|
| 13:12 | Code: a copy of a brain, every number changed a little. | The fix is the oldest one there is. Copying makes mistakes. Whenever a brain is copied, to a child or into a node it has won, every one of its numbers is changed a tiny bit. |
| 13:27 | A colour is copied, a shade off each time. | I also give every brain a colour that drifts along with it, so relatives look alike. |
| 13:37 | New colours keep appearing. | Run it. It does not settle any more. New colours keep appearing. |
| 13:53 | The world swells and collapses. At step 260: 17 agents. | But it lives dangerously. Twelve hundred agents, then a hundred, and at step two hundred and sixty, seventeen. One agent held more than two thirds of all the tokens. |
| 14:12 | It recovers. | It recovers, this time. But a world that falls to seventeen agents is one bad step away from its end. |
| 14:23 | Who is the rich one? | So who is that rich one? |

### Act 9: The agent nobody can beat (from 14:31)

| time | on the screen | you say |
|---|---|---|
| 14:31 | One agent puts every token on its own node; its neighbours' stakes flow into it. | I looked. It is an agent whose brain says: put everything on yourself. If the highest stake wins, nobody can ever outbid it on its own node. And every token a neighbour places there, it keeps. |
| 14:46 | It grows and grows, and its colour never changes. | And its brain never changes, because it is never copied. It just sits there, and grows. |
| 14:57 | Code: the winner is drawn; every token staked is a ticket. | Two small changes. First: the highest stake no longer simply wins. Every token placed on a node is a ticket in a raffle for it. Now even the largest pile can be lost. |
| 15:12 | Code: each step, one brain in five is changed a little. | Second: no brain stays as it is for ever. In every step, one brain in five is changed a little, copied or not. |
| 15:24 | Alone, neither works: 85 steps of one agent holding over half; a world dead at step 195. | I tried each one alone. With only the raffle, one agent still held more than half the tokens for eighty-five steps. With only the changing brains, the world died at step one hundred and ninety-five. |
| 15:39 | Together: the tokens stay spread out. | Together they work. The tokens stay spread out. In three hundred steps, no agent holds more than seven percent of them. |
| 15:59 | One agent collects links: 680, 1,070, 1,667. | But now watch the shape. One agent starts to collect links. Six hundred. A thousand. By step seven hundred and fifty, one thousand six hundred and sixty-seven of the two thousand three hundred agents hang on that single node. |
| 16:24 | A hoarder of links. | A hoarder again. But this one hoards links. Two agents in three hang on it. |

### Act 10: A link needs both its ends (from 16:34)

| time | on the screen | you say |
|---|---|---|
| 16:34 | Code: a link lives only if both of its ends staked across it. | Why can it hold so many links? Because a link survives if anyone uses it. Its neighbours pay for its links. So, one last change: a link lives only if both of its ends place a token across it. |
| 16:52 | A hub pays for every one of its links. | Now a hub has to pay for every link itself, in every step, with tokens that it then has at risk. |
| 17:03 | A world of about a thousand agents, changing without end. | Run it. Fifteen hundred steps. Most of the time between eight hundred and fifteen hundred agents. The richest holds about two percent of the tokens, and rarely five. |
| 17:28 | Hubs appear, and fall apart again. | Hubs still appear. They grow for a while, and then they fall apart again. In this run, nothing takes the world over. |
| 17:53 | Eight rules and ten thousand tokens. | Nobody designed this shape. It is what eight rules and ten thousand tokens do. |

### Act 11: The first living world (from 18:11)

| time | on the screen | you say |
|---|---|---|
| 18:11 | Is this a space? | So is this a space? Start at one agent, and count how many others you can reach in one step, in two, in three. |
| 18:23 | News spreads from one agent: one ring of neighbours a step. | On a line that number grows like the distance. On a sheet, like its square. Here it grows roughly like its third power. In that sense this world has about three dimensions, and nobody put them in. |
| 18:39 | One link in one step, and no faster. | And it has a speed limit. An agent sees only its neighbours and reaches only its neighbours. So news, or a token, moves one link in one step, and no faster. |
| 18:55 | The front has the shape of the world. | On the grid that limit was a square. Here it has the shape of the world itself. |

### Act 12: What was found, and what was not (from 19:05)

| time | on the screen | you say |
|---|---|---|
| 19:05 | The eight rules, one below the other. | Eight rules. A brain on every node. A fixed pile of tokens. A game in which a token is life and ammunition. Links that must be used, by both their ends. Copies with mistakes, brains that never stay the same, and a raffle where there was a sure win. |
| 19:25 | Is it alive? Birth, death, inheritance, variation, selection. | Is it alive? It has birth and death, inheritance, variation and selection. In the full version of this world, the brains do get better at their game, for a few hundred steps. And then they stop. Why, I do not know yet. |
| 19:44 | The same wall. But the space is part of the game. | That is the same wall the others ran into. But here the space itself is part of the game. |
| 19:55 | A confession: the rules were not found in this order. | One confession. I did not find these rules in this order. The real search was longer, and had many more dead ends. But every run you saw is a real run of the code you saw. |
| 20:10 | After Alan Turing, 1950. Then the title, and where the code is. | We can only see a short way ahead. But there is plenty there that needs to be done. |
<!-- /script -->

## What the stages did

One world for each stage: 100 agents in a ring, 10,000 tokens from stage 2
on, seed 1. These are single runs: first looks, not findings.

| stage | rule added | played | agents | links | what happened |
|---|---|---|---|---|---|
| 1 | a brain on every node: children, links, cuts | 12 steps, stopped | 62,170 | 3,565,915 | Everything doubles; one agent has 4,095 links. |
| 2 | tokens | 80 | 4,104 | 11,777 | Nothing changes from iteration 49. |
| 3 | the game; only the largest piece lives | 31, stopped | 4,053 | 1,232,477 | Brains fall from 100 to 12; links explode. |
| 4 | unused links are cut | 400 | 202 | 225 | One brain from iteration 99; a star, its centre holding 43% of the tokens. |
| 5 | every copy is changed a little | 400 | 17 to 1,562 | at most 4,651 | Alive, in booms and busts; one agent up to 69% of the tokens. |
| 6 | a raffle instead of the highest bidder | 400 | 563 to 2,332 | at most 5,334 | Steadier; one agent over half of the tokens for 85 iterations. |
| 7 | every brain changes with probability 0.2 in every step | 1,500 | 620 to 2,492 | at most 5,480 | Tokens spread out at first; then one agent with 1,687 links among 2,322 agents (iteration 752), and up to 31% of the tokens. |
| 8 | a link lives only if both its ends staked across it | 1,500 | 523 to 1,551 | at most 3,401 | Never more than 9% of the tokens with one agent; the largest hub 366 links among 1,308 agents (iteration 1,163). |

Agents and links are those at the end of the run for stages 1 to 4, and the
range from iteration 20 on for stages 5 to 8. A world that passes a million
agents or a million links is stopped, because its next step would take the
script hours.

Two more things were tried on the way and are not in the story. Joining the
neighbours of a dead agent to each other did not help: at iteration 270
one agent held 39% of the tokens. And brains that keep changing, without the
raffle, ended the world: two agents were left at iteration 195.

Is the last world a space? The notebook's measure of dimension (how fast
the number of agents within *r* links of an agent grows with *r*) was read
every 75 iterations of stage 8. It lay between 1.5 and 4.1; half of the
twenty readings lay between 2.8 and 3.5, and the last one was 2.7.

> [!example]- How to play the stages again
> The script is `video/life.py`: a world of three tables (links,
> tokens, brains) and one function for an iteration, in which each stage
> switches one more rule on. It is not the notebook's engine; it is the same
> idea with everything left out that the story can do without.
>
> 1. `python3 video/life.py 1-free 20 1` plays stage 1 for at most
>    20 iterations with seed 1. The other stages are `2-tokens` (80
>    iterations), `3-game` (150), `4-cut`, `5-mutation` and `6-raffle` (400
>    each), `7-drift` and `8-both-ends` (1,500 each; the latter also with
>    seed 2), `tried-mend` and `tried-drift`.
> 2. Each run writes what it counted after every iteration to
>    `video/out/stages/<stage>-s<seed>.json`.
> 3. `python3 video/stages.py` prints the numbers of this page
>    from those files, and `python3 video/health.py 8-both-ends
>    1500 1` prints the dimension.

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

## How the video is made

Everything is in `video/`, a project of its own beside the notebook
(`video/README.md` says what each file is), and the whole video can be made
again from it. The author's notes on it go into `video/feedback.md`, which
lists every scene with a line to write under.

- **The script** is `script.py`: every scene, and in every scene its beats
  (seconds, what is on the screen, what is said). The scenes take their
  timing from it, and `page.py` writes the tables of this page from it.
- **The runs.** `film.py` plays a stage and keeps every iteration with a
  place in three dimensions for every agent; `runs.py` paints the films,
  with the rules so far, the numbers and one curve beside the world. An
  agent's size is its tokens, its colour the kind of its brain.
- **The other algorithms** of act 1 are written again from their published
  rules in `others.py`. Lenia's creature is the pattern Bert Chan published
  (`data/lenia_orbium.json`, MIT licence).
- **The scenes of words, code and diagrams** are drawn with manim
  (`act1.py`, `scenes.py`, `codescenes.py`); the look is `style.py` and
  `palette.py`.
- **The code on the screen** is `life.py` with the switches for the other
  stages left out, so that each piece shows one rule.
- The picture of Tierra in act 1 is a sketch of the idea, not Tierra
  itself.
- `build.py render` renders every scene and `build.py join` joins them into
  `out/graph-of-life.mp4`. The rendered files are not kept in the
  repository.

## The first draft

A first opening was made on 3 December 2026: seven scenes that state the
goal directly. The author found that it did not feel discovered, and asked
for the build above, for more colour, and for the scene in which all the
algorithms stand side by side and their grids turn into one network. The
old scenes are still `video/prologue.py`.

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

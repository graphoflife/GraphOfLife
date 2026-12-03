# A video: Graph of Life, built step by step

> [!question] Questions of this page
> - What does the video say, and in what order?
> - What is on the screen while each sentence is spoken?
> - How is the video made, and how can it be made again?

## In short

This page is the script of a video that explains Graph of Life from
nothing: first the goal, then the code, a few lines at a time, with a
picture of what each line does. Its story is the one the notebook found
most clearly: a world can be healthy, and one changed line can let its
rich take it apart.

The author speaks the narration. So the script is laid out for a speaker:
each row gives the time at which a sentence starts, what is on the screen
at that moment, and the words. The prologue is written and its pictures
are rendered. The chapters after it are outlined here and are written as
their pictures are made.

## How to read the script

- **Time** is where the sentence starts, in minutes and seconds from the
  start of the video.
- **On the screen** says what you see when you start speaking. Wait for
  it; the pictures are slow on purpose and every scene leaves room.
- **You say** is the narration. Speak at an easy pace: about two words a
  second. A row that ends a scene is followed by two or three seconds of
  silence while the picture fades.

## Prologue: what the goal is (about five minutes)

### 1. A world turns in the dark

| time | on the screen | you say |
|---|---|---|
| 0:03 | A network of 300 dots and lines fades in, turning slowly. | What you are looking at is a small world. |
| 0:07 | The same, turning. | Every dot is an [agent](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions."). Every line is a link between two of them. |
| 0:13 | The same. | Nobody drew this shape. The agents made it: by being born, by fighting, and by dying. |
| 0:22 | The title *Graph of Life* is written over the world. | This video builds that world from nothing, one line of code at a time. It is called Graph of Life. |

The world in the picture is real: 300 agents of one world of round 3 of
the notebook's screen, as the [lab](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") kept it at iteration 3,000. Two agents
are drawn as far apart as the links between them are many, so the shape
is the world's own.

### 2. The goal

| time | on the screen | you say |
|---|---|---|
| 0:41 | The world moves to the right. On the left: *The goal: artificial life.* | The goal is an old one: artificial life. |
| 0:47 | *Life has been inventing for four billion years.* | Life on Earth has been inventing new things for four billion years, and it has not stopped. No program has yet been shown to do the same. |
| 0:59 | *Can a few rules, left alone, do the same?* | So the question is easy to ask and hard to answer. Can a handful of rules, left alone in a computer, keep producing something new? |
| 1:09 | The same. | To find out, I wanted a world with as few rules as possible. |

### 3. A closed world: tokens

| time | on the screen | you say |
|---|---|---|
| 1:19 | A pile of gold counters: *1,000 [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.")*. | The first idea: the world is closed. It holds a fixed number of tokens. |
| 1:26 | A few agents and their links appear; the counters fly to them, and the agents grow. | They are shared out among the agents. |
| 1:31 | *None are made. None are destroyed.* | None are ever made, and none are ever destroyed. Every rule only moves them from one agent to another. |
| 1:38 | *health and ammunition*; one agent turns gold. | A token is two things at once. It is health: an agent with no tokens is dead. And it is ammunition: to take anything from a [neighbour](the-world.md#the-network "An agent joined to another by a connection."), an agent has to put its own tokens at risk. |
| 1:50 | The gold agent's tokens cross its links to its neighbours, who grow. | So nothing is free. Whatever one agent wins, another has lost. |
| 1:54 | The agent turns red and vanishes with its links. *still 1,000 tokens* | And an agent that loses everything vanishes from the world. The tokens stay. Only their owner is gone. |

### 4. No map: the space is made by those who live in it

| time | on the screen | you say |
|---|---|---|
| 2:08 | A square grid, some of its cells lit. | The second idea: there is no map. |
| 2:11 | *most artificial worlds live on a grid* | Most artificial worlds live on a grid, drawn by the programmer before anything is alive. |
| 2:18 | The lit cells become agents, the grid fades, links are drawn between them. | Here there is no grid. There are only agents, and the links between them. |
| 2:27 | The network, at rest. | Who your neighbours are is the only kind of place there is. |
| 2:34 | A gold child appears beside an agent, with two links. *a child is a new place* | And the agents change it themselves. A child is a new place. |
| 2:41 | One link turns red and is withdrawn. *a link that is not used is cut* | A link that is not used is cut. |
| 2:47 | *the inhabitants build their space* | So the inhabitants do not just live in their space. They build it. |

### 5. Pressure: selection and mutation

| time | on the screen | you say |
|---|---|---|
| 2:55 | Sixteen agents, each a colour of its own. | The third idea: pressure. |
| 2:58 | *every agent carries a small [brain](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.")* | Every agent carries a small brain, a neural network that decides everything it does. Here each colour is a brain. Nobody trains it, and nobody scores it. |
| 3:07 | A ball of one agent's colour crosses a link; the neighbour takes that colour. | But agents compete for each other's places. And when one wins, its brain is copied into the place it took. The loser's brain is gone. |
| 3:16 | It happens again, and the new colour is a shade off. *every copy is changed a little: a [mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.")* | Every copy is changed a little. Small mistakes, called mutations. They are the only source of anything new. |
| 3:25 | The colour spreads from agent to agent, drifting as it goes. | That is the whole selection. Brains that keep their tokens and take places spread. The others disappear. |

### 6. A speed limit

| time | on the screen | you say |
|---|---|---|
| 3:44 | The large world again, dim; one agent gold. *step 0* | One more thing. An agent can only see its neighbours, and can only reach its neighbours. |
| 3:52 | Gold spreads outward from that agent, one ring of neighbours at each step; the count of steps rises. | So nothing in this world jumps. A token, or a piece of news, moves one link in one step, and no faster. |
| 4:05 | *one link in one step, and no faster* | That gives this world a speed limit, like the speed of light in ours. What happens far away takes time to arrive. |

### 7. What comes

| time | on the screen | you say |
|---|---|---|
| 4:20 | The world on the right. *A closed world.* | So: a closed world. |
| 4:23 | *A space built by those who live in it.* | A space built by those who live in it. |
| 4:25 | *Brains under pressure.* | And brains under pressure. |
| 4:31 | *We will write it line by line.* | We will write all of it in plain Python, a few lines at a time, and watch what every line does. |
| 4:37 | *Then we change one line.* The world turns red. | And then we will change a single line, and watch the rich take the whole world apart. |

The last sentence depends on Experiment 79
([The simplest world, and one setting that may end it](the-simplest-world.md)).
If the world it looks for is not found, the sentence and the story's last
chapter change with it.

## The chapters to come

The video is planned at about thirty minutes. After the prologue, each
chapter writes one part of the script and shows what it does:

1. **The world.** A pile of tokens, agents in a ring, a few links redrawn.
2. **The brain.** A small neural network, and what it sees: its own tokens
   and links, and each neighbour's.
3. **Reproduction.** An agent gives tokens to a child; the child is a new
   place.
4. **The game.** Every agent stakes its tokens on its own place and its
   neighbours'. One line decides who takes a place.
5. **Death.** An agent without tokens is gone, and so is every piece cut
   off from the rest. Unused links are cut.
6. **Mutation, and the first run.** A copy is changed a little. The whole
   [loop](measuring-networks.md#loops "A path through the network that comes back to where it started without using a connection twice."), running.
7. **One line changed.** The rich take the world apart.
8. **What it means.** What was found, and what was not.

Which rules are in the script is the author's choice, and is asked before
any chapter is fixed.

## An idea for later: a world that computes

The author's idea of 3 December 2026: force a behaviour on the agents and
a shape on the network, with no evolution, so that the world computes
something, as computers have been built in the Game of Life. It would
show what the algorithm can do in principle. It is not started.

## Where to go next

- [The simplest world, and one setting that may end it](the-simplest-world.md):
  the experiment that looks for the video's world.
- [One iteration, step by step](one-iteration.md): the rules the video
  explains, in full.
- [Where the search stands](where-the-search-stands.md): what the notebook
  has found.

## How this was made

The pictures are drawn with manim. The scenes of the prologue are
`research/video/prologue.py`, one scene for each part above, and their
look is `research/video/style.py`. The large world is cut out of a kept
world by `research/video/make_world.py` and stored in
`research/video/data/`. One scene is rendered by
`.venv/bin/python -m manim render -qm research/video/prologue.py P1Opening`;
the rendered files are not kept in the repository.

# Notes on the video

This file is how you tell Claude what to change in the video. It lists every
scene with its time in the whole video (`video/out/graph-of-life.mp4`), what is
on the screen and what you say.

- Every heading begins with the time in the whole video, and every sentence
  has its own time, so you can find the place you are watching. The index
  below has all of them on one screen.
- Write your note after an `@claude` under the scene it is about. A note may
  run over several lines; an empty line ends it. For a second note on the same
  scene, start another line with `@claude`.
- Or stay in one place while you watch: write every note under "The whole
  video" and begin it with the time, like `@claude 12:40 too slow here`.
  Claude finds the scene and the sentence from the time.
- Notes on the whole video (order, length, look, music) go under the first
  heading, without a time.
- Say it in your own words: "too slow", "cut this", "say instead: ...", "show
  the run longer", "I do not understand the picture".
- Then tell Claude "read my video notes". Each note that is dealt with turns
  into `@done`, with what was changed, so you can see what became of it.

`python3 video/feedback.py` lists the open notes; `python3 video/feedback.py
refresh` writes this file again from the script and keeps every note.

## Where is what

| time | act | scene | it begins with |
|---|---|---|---|
| **0:00** | 1 · The dream | A1Open | A grid of cells, some lit. They flicker, and small shapes fly out of a larger one. |
| **0:31** |  | A1Life | The Game of Life, John Conway, 1970, with its rule and its space. |
| **0:47** |  | A1Ant | Langton's ant makes a mess, and then a road. |
| **1:06** |  | A1Spots | Spots that grow and divide in two. |
| **1:22** |  | A1Flock | Coloured streaks gather into flocks. |
| **1:38** |  | A1Particles | Coloured particles gather into small moving clusters. |
| **1:54** |  | A1Lenia | A glowing creature glides across the picture. |
| **2:10** |  | A1Words | The word: emergence. |
| **3:00** |  | A1Together | All six algorithms run side by side. |
| **3:50** | 2 · Why not simply a grid? | A2Square | A grid; one cell lights up. |
| **4:22** |  | A2Gas | A square grid of arrows; then a grid of hexagons. |
| **4:47** |  | A2Lenia | Lenia's creature, and the ring of cells one cell reads. |
| **5:20** |  | A2Space | The same in every direction, to one part in a billion billion. |
| **5:52** | 3 · Who draws the network? | A3Families | 1. It is fixed. A small network whose points blink. |
| **7:11** | 4 · First try: it explodes | C4 | Code: a world of three tables, started as a ring. |
| **8:04** |  | R4 | 100 agents in a ring. |
| **8:50** | 5 · Something must be scarce | C5 | Code: 10,000 tokens, shared out. |
| **9:26** |  | R5 | The world grows, and then slows down. |
| **10:02** | 6 · Someone has to lose | C6 | Code: every agent stakes its tokens on its own node and its neighbours'. |
| **11:11** |  | R6 | Agents die. Colours vanish. |
| **11:48** | 7 · Links must be scarce too | C7 | Code: a link across which no token was staked is cut. |
| **12:21** |  | R7 | A sparse network with a shape, changing. |
| **13:13** | 8 · Variation | C8 | Code: a copy of a brain, every number changed a little. |
| **13:37** |  | R8 | New colours keep appearing. |
| **14:31** | 9 · The agent nobody can beat | A9Hoarder | One agent puts every token on its own node; its neighbours' stakes flow into it. |
| **14:57** |  | C9 | Code: the winner is drawn; every token staked is a ticket. |
| **15:39** |  | R9 | Together: the tokens stay spread out. |
| **16:34** | 10 · A link needs both its ends | C10 | Code: a link lives only if both of its ends staked across it. |
| **17:03** |  | R10 | A world of about a thousand agents, changing without end. |
| **18:11** | 11 · The first living world | R11 | Is this a space? |
| **19:05** | 12 · What was found, and what was not | A12 | The eight rules, one below the other. |

## The whole video

20:22 long, 31 scenes in 12 acts.

@claude

## 0:00 · Act 1 · The dream

### 0:00 to 0:31 · A1Open

words, code or a diagram; the scene alone: `video/out/scenes/A1Open.mp4`

- **0:00** · *screen:* A grid of cells, some lit. They flicker, and small shapes fly out of a larger one. · *you say:* This is a grid of cells. Each cell is on or off, and one small rule says what it will be a moment later.
- **0:11** · *screen:* The shapes keep coming, one every thirty steps. · *you say:* Nobody put these little gliders in. No line of the program says: build a gun that shoots them. They are just what the rule does.
- **0:22** · *screen:* The title: Graph of Life. Inventing an artificial life. · *you say:* This video is about inventing a rule like that yourself. And about how many times it goes wrong on the way.

@claude

### 0:31 to 0:47 · A1Life

words, code or a diagram; the scene alone: `video/out/scenes/A1Life.mp4`

- **0:31** · *screen:* The Game of Life, John Conway, 1970, with its rule and its space. · *you say:* The Game of Life, by John Conway, 1970. A dead cell with three live neighbours is born. A live cell with two or three stays alive. That is all, and you can build a computer inside it.

@claude

### 0:47 to 1:06 · A1Ant

words, code or a diagram; the scene alone: `video/out/scenes/A1Ant.mp4`

- **0:47** · *screen:* Langton's ant makes a mess, and then a road. · *you say:* Langton's ant. On a white cell it turns right, on a black cell left, flips the cell and steps on. For ten thousand steps it makes a mess. And then it starts to build a road, and nobody has proved that it always must.

@claude

### 1:06 to 1:22 · A1Spots

words, code or a diagram; the scene alone: `video/out/scenes/A1Spots.mp4`

- **1:06** · *screen:* Spots that grow and divide in two. · *you say:* Two substances that spread, and one feeds on the other. Alan Turing proposed in 1952 that animals get their patterns like this. With the right two numbers, the spots divide like cells.

@claude

### 1:22 to 1:38 · A1Flock

words, code or a diagram; the scene alone: `video/out/scenes/A1Flock.mp4`

- **1:22** · *screen:* Coloured streaks gather into flocks. · *you say:* Craig Reynolds's boids. Every bird follows three rules about its nearest neighbours. No bird knows that there is a flock.

@claude

### 1:38 to 1:54 · A1Particles

words, code or a diagram; the scene alone: `video/out/scenes/A1Particles.mp4`

- **1:38** · *screen:* Coloured particles gather into small moving clusters. · *you say:* Particle Life. Each colour pulls or pushes each other colour, by numbers picked at random. Out come things that look like cells, hunting each other.

@claude

### 1:54 to 2:10 · A1Lenia

words, code or a diagram; the scene alone: `video/out/scenes/A1Lenia.mp4`

- **1:54** · *screen:* A glowing creature glides across the picture. · *you say:* And Lenia, by Bert Chan: the Game of Life made smooth. Its creatures glide in any direction, and hundreds of kinds of them have been found.

@claude

### 2:10 to 3:00 · A1Words

words, code or a diagram; the scene alone: `video/out/scenes/A1Words.mp4`

- **2:10** · *screen:* The word: emergence. · *you say:* This is called emergence. Simple rules below, and above them something the rules never mention.
- **2:19** · *screen:* Two short quotations: Aristotle, and Philip Anderson, 1972. · *you say:* Aristotle said that the whole is something besides its parts. The physicist Philip Anderson needed three words: more is different.
- **2:30** · *screen:* Tierra, Tom Ray, 1991: programs that copy themselves, with mistakes. · *you say:* In 1991 Tom Ray went a step further. His programs copied themselves, with mistakes, in a block of computer memory. Parasites evolved, and then hosts that were immune to them. Evolution, in a computer.
- **2:46** · *screen:* And then: nothing new. · *you say:* And then it ran out. That is the open problem. Life on Earth has been inventing for four billion years. No program has yet been shown to do the same.

@claude

### 3:00 to 3:50 · A1Together

words, code or a diagram; the scene alone: `video/out/scenes/A1Together.mp4`

- **3:00** · *screen:* All six algorithms run side by side. · *you say:* So look at them once more, side by side. What do they have in common?
- **3:08** · *screen:* A grid is drawn over each of them. · *you say:* Each lives in a space that was there before anything was alive. A grid of cells. A flat plane. The programmer drew it, and nothing that lives there can change it.
- **3:21** · *screen:* The pictures fade. The grids stay, as points joined to their neighbours. · *you say:* But a grid is a special case of something more general. Take the cells as points, and join each one to its neighbours.
- **3:31** · *screen:* The points come loose from their rows, and the six nets flow into one. · *you say:* Nothing says the points must sit in rows. This is a network, a graph. Who is whose neighbour is all the space there is.
- **3:42** · *screen:* The question. · *you say:* What if an artificial life could be defined in this more general kind of space?

@claude

## 3:50 · Act 2 · Why not simply a grid?

### 3:50 to 4:22 · A2Square

words, code or a diagram; the scene alone: `video/out/scenes/A2Square.mp4`

- **3:50** · *screen:* A grid; one cell lights up. · *you say:* Why bother? Because a grid is a poor kind of space. In the Game of Life nothing travels faster than one cell in one step.
- **4:01** · *screen:* The light spreads, step by step, as a growing square. · *you say:* But a step along the diagonal counts as one step too. So after ten steps a signal has reached a square, not a circle.
- **4:13** · *screen:* A circle is drawn inside the square. · *you say:* Along the diagonal it gets forty percent further. This world has favoured directions.

@claude

### 4:22 to 4:47 · A2Gas

words, code or a diagram; the scene alone: `video/out/scenes/A2Gas.mp4`

- **4:22** · *screen:* A square grid of arrows; then a grid of hexagons. · *you say:* That is not only ugly. In 1973 physicists built a gas from particles hopping on a square grid. It flowed wrongly: its whirls came out square.
- **4:35** · *screen:* 1986: hexagons. In three dimensions: a grid in four. · *you say:* It took a grid of hexagons to repair that. And in three dimensions no regular grid is good enough at all. The repair needed a grid in four.

@claude

### 4:47 to 5:20 · A2Lenia

words, code or a diagram; the scene alone: `video/out/scenes/A2Lenia.mp4`

- **4:47** · *screen:* Lenia's creature, and the ring of cells one cell reads. · *you say:* Lenia finds another way out. It keeps the grid but makes it fine, and lets every cell read a round neighbourhood, thirteen cells out.
- **4:59** · *screen:* 8 cells beside 528 cells. · *you say:* Its creatures really do move the same in every direction, or very nearly. The price: every cell now reads five hundred and twenty-eight others, where the Game of Life reads eight.
- **5:12** · *screen:* Still flat. Still fixed. Still given. · *you say:* And the space is still flat, still fixed, and still given.

@claude

### 5:20 to 5:52 · A2Space

words, code or a diagram; the scene alone: `video/out/scenes/A2Space.mp4`

- **5:20** · *screen:* The same in every direction, to one part in a billion billion. · *you say:* The one world in which evolution never stopped is not like that. As far as anyone can measure, light travels equally fast in every direction.
- **5:31** · *screen:* John Wheeler's sentence about matter and space. · *you say:* And its space is no fixed stage. Matter tells it how to curve. What lives there shapes the place it lives in.
- **5:42** · *screen:* No grid: a network. But which one? · *you say:* So, no grid. A network. But that only moves the question. Which network? And who decides how it changes?

@claude

## 5:52 · Act 3 · Who draws the network?

### 5:52 to 7:11 · A3Families

words, code or a diagram; the scene alone: `video/out/scenes/A3Families.mp4`

- **5:52** · *screen:* 1. It is fixed. A small network whose points blink. · *you say:* One answer: nobody. The network is drawn once, and stays as it is. That is the grid again, in other clothes.
- **6:05** · *screen:* 2. Chance draws it. Points arrive and join the well-connected ones. · *you say:* A second answer: chance. Throw dice for every link, or let new points arrive and prefer the well-connected ones. Such networks grow, but nothing in them competes.
- **6:20** · *screen:* 3. A law from outside rewrites it. One rule, applied again and again; the network grows. · *you say:* A third: one law, from outside, that rewrites the network piece by piece. That is the idea of the Wolfram Physics Project, where dimension and even a speed limit come out of a single rule. But the researcher picks the rule, and that network grows without end.
- **6:41** · *screen:* 4. Those who live on it build it. A slime mould; Tokyo's railways. · *you say:* And a fourth: let those who live on the network build it. A slime mould does this. Put food where the cities around Tokyo are, and it grows something close to the railway map.
- **6:59** · *screen:* The plan: a creature on every node, with the pen in its hand. · *you say:* That is the answer I wanted. Put a creature on every node, and give it the pen. Then run it, and see what is missing.

@claude

## 7:11 · Act 4 · First try: it explodes

### 7:11 to 8:04 · C4

words, code or a diagram; the scene alone: `video/out/scenes/C4.mp4`

- **7:11** · *screen:* Code: a world of three tables, started as a ring. · *you say:* The world is three tables. Who is linked to whom. How many tokens each one holds; we will need those later. And a brain for everyone. It starts as a ring of a hundred.
- **7:26** · *screen:* Code: the brain, a small neural network. · *you say:* A brain is a small neural network: numbers in, numbers out. It reads a few numbers about its owner and about one neighbour, and answers. Nobody trains it. It is drawn at random.
- **7:41** · *screen:* Code: a child, its links, a cut. Beside it a small network does the same. · *you say:* Each step, every agent asks its brain three things. Shall I have a child? Then the child is a new node, with a copy of my brain. Shall the child be joined to this neighbour? And shall I cut my link to that one?
- **8:00** · *screen:* Run it. · *you say:* Run it.

@claude

### 8:04 to 8:50 · R4

a run of the small script; the scene alone: `video/out/scenes/R4.mp4`

- **8:04** · *screen:* 100 agents in a ring. · *you say:* A hundred agents, in a ring.
- **8:09** · *screen:* The ring thickens and swells, faster with every step. · *you say:* After one step there are a hundred and thirty-four. After six, twelve hundred. Every agent whose brain says 'have a child' has one, in every step, and so do its children.
- **8:31** · *screen:* After 12 steps: 62,170 agents, 3,565,915 links. · *you say:* Twelve steps in: sixty-two thousand agents, three and a half million links, and my computer gives up.
- **8:42** · *screen:* What is missing? Nothing is scarce. · *you say:* It explodes. Of course it does. Nothing here is scarce, so nothing ever has to stop.

@claude

## 8:50 · Act 5 · Something must be scarce

### 8:50 to 9:26 · C5

words, code or a diagram; the scene alone: `video/out/scenes/C5.mp4`

- **8:50** · *screen:* Code: 10,000 tokens, shared out. · *you say:* So something must be scarce. I give the world a fixed pile of tokens: ten thousand. None are ever made, and none destroyed.
- **9:03** · *screen:* Code: a child gets a share of its parent's tokens. · *you say:* A child now costs something. Its parent has to give it tokens, and how many is the brain's choice. Whoever gives nothing has no child.
- **9:18** · *screen:* Code: no tokens, no agent. · *you say:* And an agent with no tokens left is dead.

@claude

### 9:26 to 10:02 · R5

a run of the small script; the scene alone: `video/out/scenes/R5.mp4`

- **9:26** · *screen:* The world grows, and then slows down. · *you say:* Run it. It grows fast again. And then it slows down: a gift is a share of what the parent has, rounded down, and soon that share is less than one token.
- **9:41** · *screen:* 4,104 agents. Nothing changes any more. · *you say:* At four thousand one hundred and four agents it stops. And then nothing happens. Ever. The same agents, the same links, the same tokens.
- **9:53** · *screen:* What is missing? Nobody can lose. · *you say:* This world can no longer explode. But it cannot do anything else either. Nobody can lose what they have.

@claude

## 10:02 · Act 6 · Someone has to lose

### 10:02 to 11:11 · C6

words, code or a diagram; the scene alone: `video/out/scenes/C6.mp4`

- **10:02** · *screen:* Code: every agent stakes its tokens on its own node and its neighbours'. · *you say:* So someone has to be able to lose. Here is the game. Every step, every agent takes all its tokens and places them on the nodes around it: its own, and its neighbours'.
- **10:18** · *screen:* Code: the highest stake wins the node. Tokens fly, and a colour is copied. · *you say:* Then every node goes to whoever placed most on it. The winner's brain is copied into that node. And the node keeps every token placed there, the losers' too.
- **10:35** · *screen:* A token is health and ammunition. · *you say:* So a token is two things at once. It is your life: with none, you are dead. And it is your ammunition: to take a neighbour's place, you must move tokens off your own. The game is an old one, Colonel Blotto, and it has no best move.
- **10:56** · *screen:* Code: only the largest piece lives; its tokens come back. · *you say:* One more thing. If a piece of the network is cut off, I follow the larger piece, and deal the lost piece's tokens out among the living. The world stays one world, with ten thousand tokens.

@claude

### 11:11 to 11:48 · R6

a run of the small script; the scene alone: `video/out/scenes/R6.mp4`

- **11:11** · *screen:* Agents die. Colours vanish. · *you say:* Run it. Now agents die, and brains with them. Of the hundred I started with, thirty-eight are left after seven steps.
- **11:27** · *screen:* The picture fills with links. · *you say:* But look at the links. Every child adds some, and nothing ever takes one away.
- **11:37** · *screen:* After 31 steps: 1,232,477 links among 4,053 agents. · *you say:* A hundred and twenty thousand links after fourteen steps. One point two million after thirty-one. The tokens keep the agents down. Nothing keeps the links down.

@claude

## 11:48 · Act 7 · Links must be scarce too

### 11:48 to 12:21 · C7

words, code or a diagram; the scene alone: `video/out/scenes/C7.mp4`

- **11:48** · *screen:* Code: a link across which no token was staked is cut. · *you say:* Links have to be scarce too. But I do not want a number, like 'at most ten links each'. So: a link has to be used. If no token was placed across it in a game, it is cut.
- **12:04** · *screen:* 10,000 tokens: at most 10,000 links. · *you say:* That ties the links to the tokens. A link in use needs at least one token, so ten thousand tokens can never hold more than ten thousand links. And the brain no longer decides about cutting. Its stakes do.

@claude

### 12:21 to 13:13 · R7

a run of the small script; the scene alone: `video/out/scenes/R7.mp4`

- **12:21** · *screen:* A sparse network with a shape, changing. · *you say:* Run it. For the first time this looks like something. Few links, a shape, and things moving.
- **12:35** · *screen:* Fewer and fewer colours. From step 99: one. · *you say:* But watch the colours. Every colour is a brain. Six are left after ten steps, three after twenty. And at step ninety-nine, a single brain owns every node.
- **12:50** · *screen:* 202 agents round a single rich one. · *you say:* Its world shrinks to two hundred agents hanging on one rich one, a star, and stays like that.
- **13:04** · *screen:* What is missing? Nothing new can appear. · *you say:* There is selection now. But nothing to select from. Brains are only ever copied, so their number can only fall.

@claude

## 13:13 · Act 8 · Variation

### 13:13 to 13:37 · C8

words, code or a diagram; the scene alone: `video/out/scenes/C8.mp4`

- **13:13** · *screen:* Code: a copy of a brain, every number changed a little. · *you say:* The fix is the oldest one there is. Copying makes mistakes. Whenever a brain is copied, to a child or into a node it has won, every one of its numbers is changed a tiny bit.
- **13:28** · *screen:* A colour is copied, a shade off each time. · *you say:* I also give every brain a colour that drifts along with it, so relatives look alike.

@claude

### 13:37 to 14:31 · R8

a run of the small script; the scene alone: `video/out/scenes/R8.mp4`

- **13:37** · *screen:* New colours keep appearing. · *you say:* Run it. It does not settle any more. New colours keep appearing.
- **13:53** · *screen:* The world swells and collapses. At step 260: 17 agents. · *you say:* But it lives dangerously. Twelve hundred agents, then a hundred, and at step two hundred and sixty, seventeen. One agent held more than two thirds of all the tokens.
- **14:12** · *screen:* It recovers. · *you say:* It recovers, this time. But a world that falls to seventeen agents is one bad step away from its end.
- **14:23** · *screen:* Who is the rich one? · *you say:* So who is that rich one?

@claude

## 14:31 · Act 9 · The agent nobody can beat

### 14:31 to 14:57 · A9Hoarder

words, code or a diagram; the scene alone: `video/out/scenes/A9Hoarder.mp4`

- **14:31** · *screen:* One agent puts every token on its own node; its neighbours' stakes flow into it. · *you say:* I looked. It is an agent whose brain says: put everything on yourself. If the highest stake wins, nobody can ever outbid it on its own node. And every token a neighbour places there, it keeps.
- **14:46** · *screen:* It grows and grows, and its colour never changes. · *you say:* And its brain never changes, because it is never copied. It just sits there, and grows.

@claude

### 14:57 to 15:39 · C9

words, code or a diagram; the scene alone: `video/out/scenes/C9.mp4`

- **14:57** · *screen:* Code: the winner is drawn; every token staked is a ticket. · *you say:* Two small changes. First: the highest stake no longer simply wins. Every token placed on a node is a ticket in a raffle for it. Now even the largest pile can be lost.
- **15:12** · *screen:* Code: each step, one brain in five is changed a little. · *you say:* Second: no brain stays as it is for ever. In every step, one brain in five is changed a little, copied or not.
- **15:24** · *screen:* Alone, neither works: 85 steps of one agent holding over half; a world dead at step 195. · *you say:* I tried each one alone. With only the raffle, one agent still held more than half the tokens for eighty-five steps. With only the changing brains, the world died at step one hundred and ninety-five.

@claude

### 15:39 to 16:34 · R9

a run of the small script; the scene alone: `video/out/scenes/R9.mp4`

- **15:39** · *screen:* Together: the tokens stay spread out. · *you say:* Together they work. The tokens stay spread out. In three hundred steps, no agent holds more than seven percent of them.
- **15:59** · *screen:* One agent collects links: 680, 1,070, 1,667. · *you say:* But now watch the shape. One agent starts to collect links. Six hundred. A thousand. By step seven hundred and fifty, one thousand six hundred and sixty-seven of the two thousand three hundred agents hang on that single node.
- **16:24** · *screen:* A hoarder of links. · *you say:* A hoarder again. But this one hoards links. Two agents in three hang on it.

@claude

## 16:34 · Act 10 · A link needs both its ends

### 16:34 to 17:03 · C10

words, code or a diagram; the scene alone: `video/out/scenes/C10.mp4`

- **16:34** · *screen:* Code: a link lives only if both of its ends staked across it. · *you say:* Why can it hold so many links? Because a link survives if anyone uses it. Its neighbours pay for its links. So, one last change: a link lives only if both of its ends place a token across it.
- **16:52** · *screen:* A hub pays for every one of its links. · *you say:* Now a hub has to pay for every link itself, in every step, with tokens that it then has at risk.

@claude

### 17:03 to 18:11 · R10

a run of the small script; the scene alone: `video/out/scenes/R10.mp4`

- **17:03** · *screen:* A world of about a thousand agents, changing without end. · *you say:* Run it. Fifteen hundred steps. Most of the time between eight hundred and fifteen hundred agents. The richest holds about two percent of the tokens, and rarely five.
- **17:28** · *screen:* Hubs appear, and fall apart again. · *you say:* Hubs still appear. They grow for a while, and then they fall apart again. In this run, nothing takes the world over.
- **17:53** · *screen:* Eight rules and ten thousand tokens. · *you say:* Nobody designed this shape. It is what eight rules and ten thousand tokens do.

@claude

## 18:11 · Act 11 · The first living world

### 18:11 to 19:05 · R11

a run of the small script; the scene alone: `video/out/scenes/R11.mp4`

- **18:11** · *screen:* Is this a space? · *you say:* So is this a space? Start at one agent, and count how many others you can reach in one step, in two, in three.
- **18:23** · *screen:* News spreads from one agent: one ring of neighbours a step. · *you say:* On a line that number grows like the distance. On a sheet, like its square. Here it grows roughly like its third power. In that sense this world has about three dimensions, and nobody put them in.
- **18:39** · *screen:* One link in one step, and no faster. · *you say:* And it has a speed limit. An agent sees only its neighbours and reaches only its neighbours. So news, or a token, moves one link in one step, and no faster.
- **18:55** · *screen:* The front has the shape of the world. · *you say:* On the grid that limit was a square. Here it has the shape of the world itself.

@claude

## 19:05 · Act 12 · What was found, and what was not

### 19:05 to 20:22 · A12

words, code or a diagram; the scene alone: `video/out/scenes/A12.mp4`

- **19:05** · *screen:* The eight rules, one below the other. · *you say:* Eight rules. A brain on every node. A fixed pile of tokens. A game in which a token is life and ammunition. Links that must be used, by both their ends. Copies with mistakes, brains that never stay the same, and a raffle where there was a sure win.
- **19:25** · *screen:* Is it alive? Birth, death, inheritance, variation, selection. · *you say:* Is it alive? It has birth and death, inheritance, variation and selection. In the full version of this world, the brains do get better at their game, for a few hundred steps. And then they stop. Why, I do not know yet.
- **19:44** · *screen:* The same wall. But the space is part of the game. · *you say:* That is the same wall the others ran into. But here the space itself is part of the game.
- **19:55** · *screen:* A confession: the rules were not found in this order. · *you say:* One confession. I did not find these rules in this order. The real search was longer, and had many more dead ends. But every run you saw is a real run of the code you saw.
- **20:10** · *screen:* After Alan Turing, 1950. Then the title, and where the code is. · *you say:* We can only see a short way ahead. But there is plenty there that needs to be done.

@claude

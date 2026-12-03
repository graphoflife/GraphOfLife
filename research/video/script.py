"""The video's script: every scene in order, and in every scene its beats. A beat is a stretch of seconds, what is
on the screen in it, and the words spoken over it. The scenes take their timing from here, and the notebook's page
takes its tables from here (page.py), so the two cannot drift apart.

A scene is (name, kind, beats); kind says who paints it: "manim" (a class of that name in scenes.py or act1.py) or
"run" (a film of a stage, painted by runs.py; its beats also say which iterations play, in RUNS below).
"""

ACTS = [
    ("1", "The dream"),
    ("2", "Why not simply a grid?"),
    ("3", "Who draws the network?"),
    ("4", "First try: it explodes"),
    ("5", "Something must be scarce"),
    ("6", "Someone has to lose"),
    ("7", "Links must be scarce too"),
    ("8", "Variation"),
    ("9", "The agent nobody can beat"),
    ("10", "A link needs both its ends"),
    ("11", "The first living world"),
    ("12", "What was found, and what was not"),
]

RULES = ["a brain on every node", "tokens: a fixed pile", "the game: stake, win, copy", "a link not used is cut",
         "copies are changed a little", "a raffle, not the highest bid", "no brain stays the same",
         "a link needs both its ends"]

SCENES = [
    # ---------------------------------------------------------------- act 1
    ("A1Open", "manim", "1", [
        (11, "A grid of cells, some lit. They flicker, and small shapes fly out of a larger one.",
         "This is a grid of cells. Each cell is on or off, and one small rule says what it will be a moment later."),
        (11, "The shapes keep coming, one every thirty steps.",
         "Nobody put these little gliders in. No line of the program says: build a gun that shoots them. "
         "They are just what the rule does."),
        (9, "The title: Graph of Life. Inventing an artificial life.",
         "This video is about inventing a rule like that yourself. And about how many times it goes wrong "
         "on the way."),
    ]),
    ("A1Life", "manim", "1", [
        (16, "The Game of Life, John Conway, 1970, with its rule and its space.",
         "The Game of Life, by John Conway, 1970. A dead cell with three live neighbours is born. A live cell "
         "with two or three stays alive. That is all, and you can build a computer inside it."),
    ]),
    ("A1Ant", "manim", "1", [
        (19, "Langton's ant makes a mess, and then a road.",
         "Langton's ant. On a white cell it turns right, on a black cell left, flips the cell and steps on. For "
         "ten thousand steps it makes a mess. And then it starts to build a road, and nobody has proved that it "
         "always must."),
    ]),
    ("A1Spots", "manim", "1", [
        (16, "Spots that grow and divide in two.",
         "Two substances that spread, and one feeds on the other. Alan Turing proposed in 1952 that animals get "
         "their patterns like this. With the right two numbers, the spots divide like cells."),
    ]),
    ("A1Flock", "manim", "1", [
        (16, "Coloured streaks gather into flocks.",
         "Craig Reynolds's boids. Every bird follows three rules about its nearest neighbours. No bird knows "
         "that there is a flock."),
    ]),
    ("A1Particles", "manim", "1", [
        (16, "Coloured particles gather into small moving clusters.",
         "Particle Life. Each colour pulls or pushes each other colour, by numbers picked at random. Out come "
         "things that look like cells, hunting each other."),
    ]),
    ("A1Lenia", "manim", "1", [
        (16, "A glowing creature glides across the picture.",
         "And Lenia, by Bert Chan: the Game of Life made smooth. Its creatures glide in any direction, and "
         "hundreds of kinds of them have been found."),
    ]),
    ("A1Words", "manim", "1", [
        (9, "The word: emergence.",
         "This is called emergence. Simple rules below, and above them something the rules never mention."),
        (11, "Two short quotations: Aristotle, and Philip Anderson, 1972.",
         "Aristotle said that the whole is something besides its parts. The physicist Philip Anderson needed "
         "three words: more is different."),
        (16, "Tierra, Tom Ray, 1991: programs that copy themselves, with mistakes.",
         "In 1991 Tom Ray went a step further. His programs copied themselves, with mistakes, in a block of "
         "computer memory. Parasites evolved, and then hosts that were immune to them. Evolution, in a computer."),
        (14, "And then: nothing new.",
         "And then it ran out. That is the open problem. Life on Earth has been inventing for four billion "
         "years. No program has yet been shown to do the same."),
    ]),
    ("A1Together", "manim", "1", [
        (8, "All six algorithms run side by side.",
         "So look at them once more, side by side. What do they have in common?"),
        (13, "A grid is drawn over each of them.",
         "Each lives in a space that was there before anything was alive. A grid of cells. A flat plane. The "
         "programmer drew it, and nothing that lives there can change it."),
        (10, "The pictures fade. The grids stay, as points joined to their neighbours.",
         "But a grid is a special case of something more general. Take the cells as points, and join each one "
         "to its neighbours."),
        (11, "The points come loose from their rows, and the six nets flow into one.",
         "Nothing says the points must sit in rows. This is a network, a graph. Who is whose neighbour is all "
         "the space there is."),
        (8, "The question.",
         "What if an artificial life could be defined in this more general kind of space?"),
    ]),
    # ---------------------------------------------------------------- act 2
    ("A2Square", "manim", "2", [
        (11, "A grid; one cell lights up.",
         "Why bother? Because a grid is a poor kind of space. In the Game of Life nothing travels faster than "
         "one cell in one step."),
        (12, "The light spreads, step by step, as a growing square.",
         "But a step along the diagonal counts as one step too. So after ten steps a signal has reached a "
         "square, not a circle."),
        (9, "A circle is drawn inside the square.",
         "Along the diagonal it gets forty percent further. This world has favoured directions."),
    ]),
    ("A2Gas", "manim", "2", [
        (13, "A square grid of arrows; then a grid of hexagons.",
         "That is not only ugly. In 1973 physicists built a gas from particles hopping on a square grid. It "
         "flowed wrongly: its whirls came out square."),
        (12, "1986: hexagons. In three dimensions: a grid in four.",
         "It took a grid of hexagons to repair that. And in three dimensions no regular grid is good enough "
         "at all. The repair needed a grid in four."),
    ]),
    ("A2Lenia", "manim", "2", [
        (12, "Lenia's creature, and the ring of cells one cell reads.",
         "Lenia finds another way out. It keeps the grid but makes it fine, and lets every cell read a round "
         "neighbourhood, thirteen cells out."),
        (13, "8 cells beside 528 cells.",
         "Its creatures really do move the same in every direction, or very nearly. The price: every cell now "
         "reads five hundred and twenty-eight others, where the Game of Life reads eight."),
        (8, "Still flat. Still fixed. Still given.",
         "And the space is still flat, still fixed, and still given."),
    ]),
    ("A2Space", "manim", "2", [
        (11, "The same in every direction, to one part in a billion billion.",
         "The one world in which evolution never stopped is not like that. As far as anyone can measure, light "
         "travels equally fast in every direction."),
        (11, "John Wheeler's sentence about matter and space.",
         "And its space is no fixed stage. Matter tells it how to curve. What lives there shapes the place it "
         "lives in."),
        (10, "No grid: a network. But which one?",
         "So, no grid. A network. But that only moves the question. Which network? And who decides how it "
         "changes?"),
    ]),
    # ---------------------------------------------------------------- act 3
    ("A3Families", "manim", "3", [
        (13, "1. It is fixed. A small network whose points blink.",
         "One answer: nobody. The network is drawn once, and stays as it is. That is the grid again, in other "
         "clothes."),
        (15, "2. Chance draws it. Points arrive and join the well-connected ones.",
         "A second answer: chance. Throw dice for every link, or let new points arrive and prefer the "
         "well-connected ones. Such networks grow, but nothing in them competes."),
        (21, "3. A law from outside rewrites it. One rule, applied again and again; the network grows.",
         "A third: one law, from outside, that rewrites the network piece by piece. That is the idea of the "
         "Wolfram Physics Project, where dimension and even a speed limit come out of a single rule. But the "
         "researcher picks the rule, and that network grows without end."),
        (18, "4. Those who live on it build it. A slime mould; Tokyo's railways.",
         "And a fourth: let those who live on the network build it. A slime mould does this. Put food where "
         "the cities around Tokyo are, and it grows something close to the railway map."),
        (12, "The plan: a creature on every node, with the pen in its hand.",
         "That is the answer I wanted. Put a creature on every node, and give it the pen. Then run it, and see "
         "what is missing."),
    ]),
    # ---------------------------------------------------------------- act 4
    ("C4", "manim", "4", [
        (15, "Code: a world of three tables, started as a ring.",
         "The world is three tables. Who is linked to whom. How many tokens each one holds; we will need "
         "those later. And a brain for everyone. It starts as a ring of a hundred."),
        (15, "Code: the brain, a small neural network.",
         "A brain is a small neural network: numbers in, numbers out. It reads a few numbers about its owner "
         "and about one neighbour, and answers. Nobody trains it. It is drawn at random."),
        (19, "Code: a child, its links, a cut. Beside it a small network does the same.",
         "Each step, every agent asks its brain three things. Shall I have a child? Then the child is a new "
         "node, with a copy of my brain. Shall the child be joined to this neighbour? And shall I cut my link "
         "to that one?"),
        (4, "Run it.", "Run it."),
    ]),
    ("R4", "run", "4", [
        (5, "100 agents in a ring.", "A hundred agents, in a ring."),
        (22, "The ring thickens and swells, faster with every step.",
         "After one step there are a hundred and thirty-four. After six, twelve hundred. Every agent whose "
         "brain says 'have a child' has one, in every step, and so do its children."),
        (11, "After 12 steps: 62,170 agents, 3,565,915 links.",
         "Twelve steps in: sixty-two thousand agents, three and a half million links, and my computer gives up."),
        (8, "What is missing? Nothing is scarce.",
         "It explodes. Of course it does. Nothing here is scarce, so nothing ever has to stop."),
    ]),
    # ---------------------------------------------------------------- act 5
    ("C5", "manim", "5", [
        (13, "Code: 10,000 tokens, shared out.",
         "So something must be scarce. I give the world a fixed pile of tokens: ten thousand. None are ever "
         "made, and none destroyed."),
        (15, "Code: a child gets a share of its parent's tokens.",
         "A child now costs something. Its parent has to give it tokens, and how many is the brain's choice. "
         "Whoever gives nothing has no child."),
        (8, "Code: no tokens, no agent.", "And an agent with no tokens left is dead."),
    ]),
    ("R5", "run", "5", [
        (15, "The world grows, and then slows down.",
         "Run it. It grows fast again. And then it slows down: a gift is a share of what the parent has, "
         "rounded down, and soon that share is less than one token."),
        (12, "4,104 agents. Nothing changes any more.",
         "At four thousand one hundred and four agents it stops. And then nothing happens. Ever. The same "
         "agents, the same links, the same tokens."),
        (9, "What is missing? Nobody can lose.",
         "This world can no longer explode. But it cannot do anything else either. Nobody can lose what they "
         "have."),
    ]),
    # ---------------------------------------------------------------- act 6
    ("C6", "manim", "6", [
        (16, "Code: every agent stakes its tokens on its own node and its neighbours'.",
         "So someone has to be able to lose. Here is the game. Every step, every agent takes all its tokens "
         "and places them on the nodes around it: its own, and its neighbours'."),
        (17, "Code: the highest stake wins the node. Tokens fly, and a colour is copied.",
         "Then every node goes to whoever placed most on it. The winner's brain is copied into that node. And "
         "the node keeps every token placed there, the losers' too."),
        (21, "A token is health and ammunition.",
         "So a token is two things at once. It is your life: with none, you are dead. And it is your "
         "ammunition: to take a neighbour's place, you must move tokens off your own. The game is an old one, "
         "Colonel Blotto, and it has no best move."),
        (15, "Code: only the largest piece lives; its tokens come back.",
         "One more thing. If a piece of the network is cut off, I follow the larger piece, and deal the lost "
         "piece's tokens out among the living. The world stays one world, with ten thousand tokens."),
    ]),
    ("R6", "run", "6", [
        (16, "Agents die. Colours vanish.",
         "Run it. Now agents die, and brains with them. Of the hundred I started with, thirty-eight are left "
         "after seven steps."),
        (10, "The picture fills with links.",
         "But look at the links. Every child adds some, and nothing ever takes one away."),
        (11, "After 31 steps: 1,232,477 links among 4,053 agents.",
         "A hundred and twenty thousand links after fourteen steps. One point two million after thirty-one. "
         "The tokens keep the agents down. Nothing keeps the links down."),
    ]),
    # ---------------------------------------------------------------- act 7
    ("C7", "manim", "7", [
        (16, "Code: a link across which no token was staked is cut.",
         "Links have to be scarce too. But I do not want a number, like 'at most ten links each'. So: a link "
         "has to be used. If no token was placed across it in a game, it is cut."),
        (17, "10,000 tokens: at most 10,000 links.",
         "That ties the links to the tokens. A link in use needs at least one token, so ten thousand tokens "
         "can never hold more than ten thousand links. And the brain no longer decides about cutting. Its "
         "stakes do."),
    ]),
    ("R7", "run", "7", [
        (14, "A sparse network with a shape, changing.",
         "Run it. For the first time this looks like something. Few links, a shape, and things moving."),
        (15, "Fewer and fewer colours. From step 99: one.",
         "But watch the colours. Every colour is a brain. Six are left after ten steps, three after twenty. "
         "And at step ninety-nine, a single brain owns every node."),
        (14, "202 agents round a single rich one.",
         "Its world shrinks to two hundred agents hanging on one rich one, a star, and stays like that."),
        (9, "What is missing? Nothing new can appear.",
         "There is selection now. But nothing to select from. Brains are only ever copied, so their number can "
         "only fall."),
    ]),
    # ---------------------------------------------------------------- act 8
    ("C8", "manim", "8", [
        (15, "Code: a copy of a brain, every number changed a little.",
         "The fix is the oldest one there is. Copying makes mistakes. Whenever a brain is copied, to a child or "
         "into a node it has won, every one of its numbers is changed a tiny bit."),
        (9, "A colour is copied, a shade off each time.",
         "I also give every brain a colour that drifts along with it, so relatives look alike."),
    ]),
    ("R8", "run", "8", [
        (16, "New colours keep appearing.",
         "Run it. It does not settle any more. New colours keep appearing."),
        (19, "The world swells and collapses. At step 260: 17 agents.",
         "But it lives dangerously. Twelve hundred agents, then a hundred, and at step two hundred and sixty, "
         "seventeen. One agent held more than two thirds of all the tokens."),
        (11, "It recovers.",
         "It recovers, this time. But a world that falls to seventeen agents is one bad step away from its "
         "end."),
        (8, "Who is the rich one?", "So who is that rich one?"),
    ]),
    # ---------------------------------------------------------------- act 9
    ("A9Hoarder", "manim", "9", [
        (15, "One agent puts every token on its own node; its neighbours' stakes flow into it.",
         "I looked. It is an agent whose brain says: put everything on yourself. If the highest stake wins, "
         "nobody can ever outbid it on its own node. And every token a neighbour places there, it keeps."),
        (11, "It grows and grows, and its colour never changes.",
         "And its brain never changes, because it is never copied. It just sits there, and grows."),
    ]),
    ("C9", "manim", "9", [
        (15, "Code: the winner is drawn; every token staked is a ticket.",
         "Two small changes. First: the highest stake no longer simply wins. Every token placed on a node is a "
         "ticket in a raffle for it. Now even the largest pile can be lost."),
        (12, "Code: each step, one brain in five is changed a little.",
         "Second: no brain stays as it is for ever. In every step, one brain in five is changed a little, "
         "copied or not."),
        (15, "Alone, neither works: 85 steps of one agent holding over half; a world dead at step 195.",
         "I tried each one alone. With only the raffle, one agent still held more than half the tokens for "
         "eighty-five steps. With only the changing brains, the world died at step one hundred and ninety-five."),
    ]),
    ("R9", "run", "9", [
        (20, "Together: the tokens stay spread out.",
         "Together they work. The tokens stay spread out. In three hundred steps, no agent holds more than seven "
         "percent of them."),
        (25, "One agent collects links: 680, 1,070, 1,667.",
         "But now watch the shape. One agent starts to collect links. Six hundred. A thousand. By step seven "
         "hundred and fifty, one thousand six hundred and sixty-seven of the two thousand three hundred agents "
         "hang on that single node."),
        (10, "A hoarder of links.",
         "A hoarder again. But this one hoards links. Two agents in three hang on it."),
    ]),
    # ---------------------------------------------------------------- act 10
    ("C10", "manim", "10", [
        (18, "Code: a link lives only if both of its ends staked across it.",
         "Why can it hold so many links? Because a link survives if anyone uses it. Its neighbours pay for its "
         "links. So, one last change: a link lives only if both of its ends place a token across it."),
        (11, "A hub pays for every one of its links.",
         "Now a hub has to pay for every link itself, in every step, with tokens that it then has at risk."),
    ]),
    ("R10", "run", "10", [
        (25, "A world of about a thousand agents, changing without end.",
         "Run it. Fifteen hundred steps. Most of the time between eight hundred and fifteen hundred agents. The "
         "richest holds about two percent of the tokens, and rarely five."),
        (25, "Hubs appear, and fall apart again.",
         "Hubs still appear. They grow for a while, and then they fall apart again. In this run, nothing takes "
         "the world over."),
        (18, "Eight rules and ten thousand tokens.",
         "Nobody designed this shape. It is what eight rules and ten thousand tokens do."),
    ]),
    # ---------------------------------------------------------------- act 11
    ("R11", "run", "11", [
        (12, "The world alone, turning slowly.",
         "So is this a space? Start at one agent, and count how many others you can reach in one step, in two, "
         "in three."),
        (16, "Rings of colour spread from one agent, one ring of neighbours a step.",
         "On a line that number grows like the distance. On a sheet, like its square. Here it grows roughly "
         "like its third power. In that sense this world has about three dimensions, and nobody put them in."),
        (16, "One link in one step, and no faster.",
         "And it has a speed limit. An agent sees only its neighbours and reaches only its neighbours. So news, "
         "or a token, moves one link in one step, and no faster."),
        (10, "The front is not a square. It is the shape of the world.",
         "On the grid that limit was a square. Here it has the shape of the world itself."),
    ]),
    # ---------------------------------------------------------------- act 12
    ("A12", "manim", "12", [
        (20, "The eight rules, one below the other.",
         "Eight rules. A brain on every node. A fixed pile of tokens. A game in which a token is life and "
         "ammunition. Links that must be used, by both their ends. Copies with mistakes, brains that never "
         "stay the same, and a raffle where there was a sure win."),
        (19, "Is it alive? Birth, death, inheritance, variation, selection.",
         "Is it alive? It has birth and death, inheritance, variation and selection. In the full version of "
         "this world, the brains do get better at their game, for a few hundred steps. And then they stop. Why, "
         "I do not know yet."),
        (11, "The same wall. But the space is part of the game.",
         "That is the same wall the others ran into. But here the space itself is part of the game."),
        (15, "A confession: the rules were not found in this order.",
         "One confession. I did not find these rules in this order. The real search was longer, and had many "
         "more dead ends. But every run you saw is a real run of the code you saw."),
        (12, "After Alan Turing, 1950. Then the title, and where the code is.",
         "We can only see a short way ahead. But there is plenty there that needs to be done."),
    ]),
]

# Which film a run scene plays, the rules on its card (how many, and which are new), what its chart shows, and for
# each beat the iterations that play in it (from, to). A beat may run past the film: then the picture stays and the
# numbers go on (they come from the counts of the whole run).
RUNS = {
    "R4": {"film": "1-free-s1", "rules": 1, "new": [0], "chart": ("agents", True, "agents (each line ten times more)"),
           "rows": ["agents", "links", "most_links"], "plays": [(0, 0), (0, 8), (8, 12), (12, 12)], "between": True},
    "R5": {"film": "2-tokens-s1", "rules": 2, "new": [1], "chart": ("agents", False, "agents"),
           "rows": ["agents", "links", "most_links"], "plays": [(0, 16), (16, 60), (60, 60)], "between": True},
    "R6": {"film": "3-game-s1", "rules": 3, "new": [2], "chart": ("links", True, "links (each line ten times more)"),
           "rows": ["agents", "links", "most_links", "brains"], "plays": [(0, 10), (10, 16), (16, 31)],
           "between": True},
    "R7": {"film": "4-cut-s1", "rules": 4, "new": [3], "chart": ("brains", False, "different brains"),
           "rows": ["agents", "links", "richest", "brains"], "plays": [(0, 40), (40, 110), (110, 400), (400, 400)]},
    "R8": {"film": "5-mutation-s1", "rules": 5, "new": [4], "chart": ("agents", False, "agents"),
           "rows": ["agents", "links", "most_links", "richest"],
           "plays": [(0, 100), (100, 262), (262, 400), (245, 245)]},
    "R9": {"film": "7-drift-s1", "rules": 7, "new": [5, 6], "chart": ("most_links", False, "most links of one agent"),
           "rows": ["agents", "links", "most_links", "richest"], "plays": [(0, 300), (300, 760), (760, 760)]},
    "R10": {"film": "8-both-ends-s1", "rules": 8, "new": [7], "chart": ("agents", False, "agents"),
            "rows": ["agents", "links", "most_links", "richest"], "plays": [(0, 500), (500, 1300), (1300, 1500)]},
    "R11": {"film": "8-both-ends-s1", "rules": 8, "new": [], "portrait": 1500,
            "plays": [(1500, 1500)] * 4},
}


def seconds(name):
    return sum(beat[0] for scene in SCENES if scene[0] == name for beat in scene[3])


def beats(name):
    return next(scene[3] for scene in SCENES if scene[0] == name)


if __name__ == "__main__":
    total = sum(seconds(scene[0]) for scene in SCENES)
    print(f"{len(SCENES)} scenes, {total} seconds = {total // 60}:{total % 60:02d}")
    for number, title in ACTS:
        act = sum(seconds(s[0]) for s in SCENES if s[2] == number)
        said = sum(len(b[2].split()) for s in SCENES if s[2] == number for b in s[3])
        print(f"  act {number:>2}  {act:4d} s  {said / act:4.2f} words a second   {title}")

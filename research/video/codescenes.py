"""The code scenes of the video: on the left a piece of the script as it stands at that stage, on the right a
little network that does what the lines say. The pieces are life.py with the switches for the other stages left
out; the timing and the words are script.py.

    .venv/bin/python -m manim render -qm research/video/codescenes.py C4      (C5 ... C10, A9Hoarder)
"""
import os
import sys
import numpy as np
from manim import DOWN, LEFT, RIGHT, UP, Circle, FadeIn, FadeOut, Text, VGroup, Write, interpolate_color

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import script                                                # noqa: E402
from bits import RING, RING_LINKS, TOWN, TOWN_LINKS, Beats, Mini, label, lines      # noqa: E402
from style import (ACCENT, GOLD, INK, MINT, MONO, PINK, SERIF, SOFT, VIOLET, WARN, code_panel)      # noqa: E402

SNIPPETS = {
    "world": '''class World:
    def __init__(self, agents, tokens):
        self.links = {i: {(i - 1) % agents, (i + 1) % agents}
                      for i in range(agents)}        # a ring
        self.tokens = {i: tokens // agents
                       for i in range(agents)}
        self.brain = {i: Brain() for i in range(agents)}''',
    "brain": '''class Brain:
    def __init__(self):
        sizes = [5, 8, 8, 5]          # in, two layers, out
        self.weights = [random(b, a + 1)
                        for a, b in zip(sizes, sizes[1:])]

    def __call__(self, x):
        for w in self.weights[:-1]:
            x = tanh(x @ w[:, :-1].T + w[:, -1])
        w = self.weights[-1]
        return x @ w[:, :-1].T + w[:, -1]''',
    "reproduce": '''def reproduce(self):
    for u in list(self.links):
        candidates, says = self.look(u)
        if says[:, CHILD].mean() > says[:, KEEP].mean():
            child = self.new_node(brain=self.brain[u])
            for v, joins in zip(candidates, says[:, JOIN] > 0):
                if joins:
                    self.link(child, v)
        for v, cuts in zip(candidates[1:], says[1:, CUT] > 0):
            if cuts:
                self.unlink(u, v)''',
    "pile": '''world = World(agents=100, tokens=10_000)

# every agent starts with 100 tokens,
# and no rule ever makes or destroys one''',
    "gift": '''yes, no = says[:, CHILD].mean(), says[:, KEEP].mean()
gift = int(self.tokens[u] * yes / (yes + no))
if gift:
    child = self.new_node(brain=self.brain[u])
    self.tokens[u] -= gift
    self.tokens[child] = gift''',
    "death": '''for u in list(self.tokens):
    if self.tokens[u] == 0:
        self.remove(u)''',
    "stake": '''def play(self):
    stakes = {u: [] for u in self.links}
    for u in self.links:
        candidates, says = self.look(u)   # itself, its neighbours
        split = self.split(self.tokens[u], says[:, STAKE])
        for v, stake in zip(candidates, split):
            if stake:
                stakes[v].append((stake, u))''',
    "win": '''    for v, placed in stakes.items():
        self.tokens[v] = sum(stake for stake, _ in placed)
        stake, winner = max(placed)       # the highest stake
        self.brain[v] = self.brain[winner]''',
    "piece": '''def keep_the_largest_piece(self):
    pieces = self.pieces()
    largest = max(pieces, key=len)
    for piece in pieces:
        if piece is not largest:
            for u in piece:
                estate = self.remove(u)
                for heir in choices(largest, k=estate):
                    self.tokens[heir] += 1''',
    "cut": '''# in play():  remember who staked across which link
            if stake:
                stakes[v].append((stake, u))
                used.add((u, v))

# and after the game:
for u, v in self.all_links():
    if (u, v) not in used and (v, u) not in used:
        self.unlink(u, v)''',
    "copy": '''def copy(self, mutation=0.05):
    weights = [w + normal(0, mutation, w.shape)
               for w in self.weights]
    kind = self.kind + normal(0, mutation, 3)   # its colour
    return Brain(weights, kind)''',
    "raffle": '''amounts = [stake for stake, _ in placed]

# before:  the highest stake wins
# now:     every token staked is a ticket
winner = choices(placed, weights=amounts)[0]''',
    "drift": '''for u in self.brain:
    if random() < 0.2:
        self.brain[u] = self.brain[u].copy()''',
    "both": '''for u, v in self.all_links():
    # before:  cut, if neither end staked across it
    # now:     cut, unless both ends did
    if (u, v) not in used or (v, u) not in used:
        self.unlink(u, v)''',
}


class CodeScene(Beats):
    """The act's name on top, the code on the left, a little network on the right."""

    def start(self):
        act = next(scene[2] for scene in script.SCENES if scene[0] == type(self).__name__)
        heading = Text(next(title for number, title in script.ACTS if number == act), font=SERIF, font_size=30,
                       color=INK).to_corner(UP + LEFT, buff=0.45)
        self.add(heading)
        self.panel = None

    def code(self, key, run_time=1.0):
        panel = code_panel(SNIPPETS[key], width=7.3)
        if panel.width < 6.2:                                # a short piece: larger letters
            panel.scale(min(1.3, 6.2 / panel.width))
        panel.move_to([-3.1, -0.15, 0])
        if self.panel is None:
            self.act(FadeIn(panel), run_time=run_time)
        else:
            self.act(FadeOut(self.panel), FadeIn(panel), run_time=run_time)
        self.panel = panel

    def note(self, words, colour=SOFT, below=-3.1, size=24):
        note = Text(words, font=SERIF, font_size=size, color=colour)
        if note.width > 5.6:
            note.scale_to_fit_width(5.6)
        note.move_to([4.0, below, 0])
        self.act(FadeIn(note), run_time=0.8)
        return note

    def fly(self, mini, pairs, run_time=1.4, colour=GOLD, count=3):
        sets = [mini.send(u, v, count, colour) for u, v in pairs]
        self.add(*[flyers for flyers, _ in sets])
        self.act(*[move for _, moves in sets for move in moves], run_time=run_time)
        self.act(*[FadeOut(flyers) for flyers, _ in sets], run_time=0.3)


class C4(CodeScene):
    def construct(self):
        self.start()
        mini = Mini(RING, RING_LINKS, colours={i: [ACCENT, VIOLET, PINK, MINT][i % 4] for i in RING})
        self.code("world")
        self.act(*mini.appear(), run_time=1.5)
        self.rest(0)
        self.code("brain")
        note = self.note("every agent has a brain of its own")
        self.act(*[mini.dots[i].animate.scale(1.5) for i in (2,)], run_time=0.8)
        self.act(*[mini.dots[i].animate.scale(1 / 1.5) for i in (2,)], run_time=0.8)
        self.rest(1)
        self.code("reproduce")
        self.act(FadeOut(note), run_time=0.5)
        out = {i: (1.45 * RING[i][0], 1.45 * RING[i][1]) for i in RING}
        self.act(*mini.child("a", 2, out[2], [2, 3]), run_time=1.8)
        first = self.note("a child: a new node, joined to its parent and a neighbour")
        self.act(*mini.child("b", 7, out[7], [7]), run_time=1.6)
        self.wait(1.0)
        self.used += 1.0
        self.act(FadeOut(first), *mini.cut(5, 6), run_time=1.2)
        second = self.note("a link, cut")
        self.act(*mini.child("c", 0, out[0], [0, 9, 1]), run_time=1.6)
        self.rest(2)
        run = Text("Run it.", font=MONO, font_size=44, color=GOLD)
        self.act(FadeOut(mini.group), FadeOut(self.panel), FadeOut(second), FadeIn(run), run_time=1.0)
        self.close()


class C5(CodeScene):
    def construct(self):
        self.start()
        mini = Mini(RING, RING_LINKS, tokens={i: 16 for i in RING},
                    colours={i: [ACCENT, VIOLET, PINK, MINT][i % 4] for i in RING})
        self.code("pile")
        self.act(*mini.appear(), run_time=1.5)
        pile = self.note("10,000 tokens, and never one more or less", GOLD)
        self.rest(0)
        self.code("gift")
        self.act(FadeOut(pile), run_time=0.5)
        out = {i: (1.5 * RING[i][0], 1.5 * RING[i][1]) for i in RING}
        self.act(*mini.child("a", 2, out[2], [2, 3], tokens=6), *mini.hold(2, 10), run_time=1.8)
        note = self.note("the child's tokens come from its parent")
        self.act(*mini.child("b", 6, out[6], [6], tokens=9), *mini.hold(6, 7), run_time=1.8)
        self.act(*mini.child("c", 6, (out[6][0] + 0.5, out[6][1] - 0.6), [6, "b"], tokens=5), *mini.hold(6, 2),
                 run_time=1.8)
        self.rest(1)
        self.code("death")
        self.act(FadeOut(note), *mini.hold(6, 0), *mini.paint(6, WARN), run_time=1.2)
        gone = [mini.lines[k] for k in list(mini.lines) if 6 in k]
        self.act(FadeOut(mini.dots[6]), *[FadeOut(line) for line in gone], run_time=1.2)
        self.note("no tokens, no agent", WARN)
        self.close()


def town(tokens=None):
    hues = [ACCENT, VIOLET, PINK, MINT, GOLD]
    return Mini(TOWN, TOWN_LINKS, tokens=tokens or {i: 4 + 3 * (i % 3) for i in TOWN},
                colours={i: hues[i % 5] for i in TOWN})


class C6(CodeScene):
    def construct(self):
        self.start()
        mini = town({**{i: 5 for i in TOWN}, 5: 20, 6: 6})
        self.code("stake")
        self.act(*mini.appear(), run_time=1.5)
        note = self.note("every agent places all its tokens: at home, and next door")
        self.fly(mini, [(5, 4), (5, 6), (5, 8), (5, 2)], colour=mini.colour[5], count=4, run_time=2.0)
        self.fly(mini, [(0, 6), (1, 6), (7, 6), (3, 2), (9, 8)], colour=SOFT, count=2, run_time=1.6)
        self.rest(0)
        self.code("win")
        self.act(FadeOut(note), run_time=0.5)
        self.fly(mini, [(5, 6)], colour=mini.colour[5], count=6, run_time=1.6)
        self.act(*mini.paint(6, mini.colour[5]), *mini.hold(6, 16), *mini.hold(5, 6), run_time=1.6)
        note = self.note("the node goes to the highest stake, and keeps every token on it")
        self.rest(1)
        two = lines(("a token is health:", INK), ("with none, an agent is dead", SOFT), ("", SOFT),
                    ("a token is ammunition:", INK), ("to take a place, leave your own", SOFT), size=26)
        two.move_to([-3.1, -0.15, 0])
        self.act(FadeOut(self.panel), FadeOut(note), FadeIn(two, lag_ratio=0.2), run_time=2.0)
        self.panel = two
        self.act(*mini.hold(5, 2), run_time=1.0)
        self.act(*mini.paint(5, mini.colour[4]), *mini.hold(5, 9), *mini.hold(4, 2), run_time=1.6)
        self.rest(2)
        self.code("piece")
        self.act(*mini.cut(6, 7), *mini.cut(8, 5), *mini.cut(9, 4), run_time=1.4)
        self.act(*[move for u in (7, 8, 9) for move in mini.paint(u, WARN)], run_time=1.0)
        self.fly(mini, [(8, 5), (7, 6), (9, 4)], colour=GOLD, count=3, run_time=1.8)
        lost = [mini.dots[u] for u in (7, 8, 9)] + [mini.lines[k] for k in list(mini.lines) if k & {7, 8, 9}]
        self.act(*[FadeOut(thing) for thing in lost], run_time=1.0)
        self.note("the tokens stay: 10,000", GOLD)
        self.close()


class C7(CodeScene):
    def construct(self):
        self.start()
        mini = town()
        self.code("cut")
        self.act(*mini.appear(), run_time=1.5)
        used = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 0), (6, 7), (7, 8), (8, 9), (9, 4), (8, 5)]
        self.fly(mini, used, colour=GOLD, count=2, run_time=2.4)
        self.act(*[mini.lines[frozenset(pair)].animate.set_color(ACCENT) for pair in used], run_time=1.0)
        idle = [frozenset((1, 6)), frozenset((2, 5))]
        self.act(*[mini.lines[k].animate.set_color(WARN).set_stroke(opacity=1.0) for k in idle], run_time=1.0)
        note = self.note("no token crossed these two: they are cut", WARN)
        self.act(*mini.cut(1, 6), *mini.cut(2, 5), run_time=1.4)
        self.rest(0)
        bound = lines(("a link in use needs a token", INK), ("10,000 tokens", GOLD), ("at most 10,000 links", GOLD),
                      size=28).move_to([-3.1, -0.15, 0])
        self.act(FadeOut(self.panel), FadeOut(note), FadeIn(bound, lag_ratio=0.3), run_time=2.0)
        self.close()


def shades(start, end, steps):
    return [interpolate_color(start, end, k / max(steps - 1, 1)) for k in range(steps)]


class C8(CodeScene):
    def construct(self):
        self.start()
        mini = town({i: 6 for i in TOWN})
        for u in TOWN:
            mini.dots[u].set_color(SOFT)
            mini.colour[u] = SOFT
        self.code("copy")
        self.act(*mini.appear(), run_time=1.2)
        self.act(*mini.paint(5, ACCENT), run_time=0.8)
        path = [5, 6, 0, 1, 2, 3, 4, 9, 8, 7]
        hues = shades(ACCENT, PINK, len(path))
        note = self.note("a copy, and each copy a shade off")
        for k in range(1, 4):
            self.fly(mini, [(path[k - 1], path[k])], colour=hues[k - 1], count=1, run_time=0.9)
            self.act(*mini.paint(path[k], hues[k]), run_time=0.7)
        self.rest(0)
        for k in range(4, len(path)):
            self.fly(mini, [(path[k - 1], path[k])], colour=hues[k - 1], count=1, run_time=0.45)
            self.act(*mini.paint(path[k], hues[k]), run_time=0.35)
        self.act(FadeOut(note), run_time=0.4)
        self.note("relatives look alike", INK)
        self.close()


class A9Hoarder(CodeScene):
    def construct(self):
        self.start()
        mini = Mini(TOWN, TOWN_LINKS, tokens={**{i: 6 for i in TOWN}, 5: 30},
                    colours={**{i: [ACCENT, VIOLET, MINT][i % 3] for i in TOWN}, 5: GOLD}, centre=(0.0, 0.2),
                    scale=1.35)
        self.act(*mini.appear(), run_time=1.5)
        ring = Circle(radius=0.75, color=GOLD, stroke_width=3).move_to(mini.at[5])
        say = Text("everything on its own node", font=SERIF, font_size=26, color=GOLD).move_to([0, -3.2, 0])
        self.act(FadeIn(ring), FadeIn(say), run_time=1.0)
        size = 30
        for wave in range(3):
            self.fly(mini, [(v, 5) for v in (4, 6, 8, 2)], colour=SOFT, count=2, run_time=1.5)
            size += 14
            self.act(*mini.hold(5, size), *[move for v in (4, 6, 8, 2) for move in mini.hold(v, 5 - wave)],
                     ring.animate.scale(1.12), run_time=0.9)
        self.rest(0)
        never = Text("never copied, so never changed", font=SERIF, font_size=26, color=INK).move_to([0, -3.2, 0])
        self.act(FadeOut(say), FadeIn(never), run_time=1.0)
        for wave in range(2):
            self.fly(mini, [(v, 5) for v in (4, 6, 8, 2)], colour=SOFT, count=2, run_time=1.5)
            size += 16
            self.act(*mini.hold(5, size), ring.animate.scale(1.1), run_time=0.9)
        self.close()


class C9(CodeScene):
    def construct(self):
        self.start()
        mini = town({**{i: 5 for i in TOWN}, 5: 40})
        self.act(*mini.paint(5, GOLD), run_time=0.01)
        self.code("raffle")
        self.act(*mini.appear(), run_time=1.2)
        self.fly(mini, [(4, 5), (6, 5), (8, 5), (2, 5)], colour=SOFT, count=2, run_time=1.6)
        note = self.note("every token on the node is a ticket")
        ring = Circle(radius=0.22, color=INK, stroke_width=3).move_to(mini.at[8])
        self.act(FadeIn(ring), run_time=0.8)
        self.act(*mini.paint(5, mini.colour[8]), run_time=1.4)
        won = self.note("this time, a small stake wins the large node", INK, below=-3.55, size=22)
        self.rest(0)
        self.code("drift")
        self.act(FadeOut(note), FadeOut(won), FadeOut(ring), run_time=0.5)
        note = self.note("one brain in five is changed a little, in every step")
        for u, hue in ((1, PINK), (7, MINT), (3, VIOLET), (0, ACCENT), (9, GOLD)):
            self.act(*mini.paint(u, interpolate_color(mini.colour[u], hue, 0.5)), run_time=0.7)
        self.rest(1)
        alone = lines(("only the raffle:", INK), ("one agent held over half of", SOFT),
                      ("all tokens for 85 steps", SOFT), ("", SOFT), ("only the changing brains:", INK),
                      ("the world died at step 195", SOFT), size=26).move_to([-3.1, -0.15, 0])
        self.act(FadeOut(self.panel), FadeOut(note), FadeIn(alone, lag_ratio=0.2), run_time=2.0)
        self.close()


class C10(CodeScene):
    def construct(self):
        self.start()
        places = {0: (0.0, 0.0)}
        for i in range(1, 12):
            places[i] = (1.9 * np.cos(2 * np.pi * i / 11), 1.9 * np.sin(2 * np.pi * i / 11))
        links = [(0, i) for i in range(1, 12)] + [(1, 2), (5, 6), (8, 9)]
        mini = Mini(places, links, tokens={**{i: 5 for i in places}, 0: 9},
                    colours={**{i: [ACCENT, VIOLET, MINT, PINK][i % 4] for i in places}, 0: GOLD})
        self.code("both")
        self.act(*mini.appear(), run_time=1.5)
        self.fly(mini, [(i, 0) for i in range(1, 12)], colour=SOFT, count=1, run_time=1.8)
        note = self.note("every neighbour stakes on the hub")
        self.fly(mini, [(0, 2), (0, 6), (0, 9)], colour=GOLD, count=1, run_time=1.6)
        self.act(FadeOut(note), run_time=0.4)
        note = self.note("the hub stakes back on three of them")
        kept = {2, 6, 9}
        idle = [i for i in range(1, 12) if i not in kept]
        self.act(*[mini.lines[frozenset((0, i))].animate.set_color(WARN).set_stroke(opacity=1.0) for i in idle],
                 run_time=1.2)
        self.act(*[move for i in idle for move in mini.cut(0, i)], run_time=1.6)
        self.rest(0)
        self.act(FadeOut(note), run_time=0.4)
        self.note("a hub pays for every one of its links", GOLD)
        self.close()

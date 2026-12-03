"""The scenes of words and diagrams: the opening and the end of act 1, acts 2 and 3, and the last act. Their
timing and their spoken words are script.py.

    .venv/bin/python -m manim render -qm research/video/scenes.py A1Open
    (A1Words, A1Together, A2Square, A2Gas, A2Lenia, A2Space, A3Families, A12)
"""
import os
import sys
import numpy as np
import networkx as nx
from manim import (DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, Dot, FadeIn, FadeOut, Group, Line, Rectangle, Square,
                   Text, VGroup, Write)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import act1                                                  # noqa: E402
import others                                                # noqa: E402
from bits import Beats, glow, lines, picture, running        # noqa: E402
from style import (ACCENT, BLUE, GOLD, INK, MINT, MONO, PALETTE, PINK, SERIF, SOFT, STAGE, VIOLET, WARN,
                   ramp)                                     # noqa: E402


def still(mobjects):
    for mob in mobjects:
        mob.clear_updaters()


class A1Open(Beats):
    def construct(self):
        cells = others.life(height=75, width=110, at=(18, 16))
        first = next(cells)
        state = {"now": first, "age": first.astype(float)}

        def draw(frame):
            if frame and frame % 3 == 0:
                state["now"] = next(cells)
                state["age"] = (state["age"] + 1) * state["now"]
            seen = np.where(state["now"] == 1, 1 / (1 + state["age"] / 6) * 0.65 + 0.35, 0)
            return glow(seen[12:57, 12:92], "ice")           # a window on a larger grid: the gliders fly out of it
        grid = running(draw, 7.0)
        self.act(FadeIn(grid), run_time=1.5)
        self.rest(0)
        self.rest(1)
        veil = Rectangle(width=15, height=9, fill_color=STAGE, fill_opacity=0.72, stroke_width=0)
        name = Text("Graph of Life", font=SERIF, font_size=72, color=INK)
        under = Text("inventing an artificial life", font=SERIF, font_size=32, color=ACCENT)
        VGroup(name, under).arrange(DOWN, buff=0.4)
        self.act(FadeIn(veil), run_time=1.0)
        self.act(Write(name), run_time=2.0)
        self.act(FadeIn(under), run_time=1.0)
        still([grid])
        self.close()


def memory(rows=14, columns=72, seed=4):
    """A sketch of what Tierra was (not Tierra itself): programs as strips in a block of memory that copy
    themselves, with mistakes in their length and colour. Returns a function that draws the next picture."""
    rng = np.random.default_rng(seed)
    block = np.zeros((rows, columns, 3))
    block[rows // 2, 4:16] = PALETTE[0].to_rgb()
    strips = [(rows // 2, 4, 12, np.array(PALETTE[0].to_rgb()))]

    def draw(frame):
        if frame % 5 == 0 and len(strips) < 60:
            row, start, length, colour = strips[rng.integers(len(strips))]
            length = int(np.clip(length + rng.integers(-2, 2), 3, 14))
            colour = np.clip(colour + rng.normal(0, 0.1, 3), 0.15, 1)
            for _ in range(20):
                r, c = rng.integers(rows), rng.integers(columns - length)
                if not block[r, max(c - 1, 0):c + length + 1].any():
                    block[r, c:c + length] = colour
                    strips.append((r, c, length, colour))
                    break
        back = np.array(STAGE.to_rgb())
        return picture(np.where(block.any(axis=2, keepdims=True), block, back + 0.035))
    return draw


class A1Words(Beats):
    def construct(self):
        word = Text("emergence", font=SERIF, font_size=68, color=ACCENT)
        under = lines(("simple rules below,", SOFT), ("and above them something the rules never mention", SOFT),
                      size=28)
        under.arrange(DOWN, buff=0.2)
        VGroup(word, under).arrange(DOWN, buff=0.7)
        self.act(Write(word), run_time=1.5)
        self.act(FadeIn(under), run_time=1.5)
        self.rest(0)
        one = VGroup(Text("“the whole is something besides the parts”", font=SERIF, font_size=34, color=INK),
                     Text("Aristotle, Metaphysics", font=SERIF, font_size=24, color=SOFT)).arrange(DOWN, buff=0.25)
        two = VGroup(Text("“More is different.”", font=SERIF, font_size=40, color=INK),
                     Text("Philip Anderson, 1972", font=SERIF, font_size=24, color=SOFT)).arrange(DOWN, buff=0.25)
        VGroup(one, two).arrange(DOWN, buff=1.1)
        self.act(FadeOut(word), FadeOut(under), run_time=0.8)
        self.act(FadeIn(one), run_time=1.5)
        self.wait(2.5)
        self.used += 2.5
        self.act(FadeIn(two), run_time=1.5)
        self.rest(1)
        head = VGroup(Text("Tierra", font=SERIF, font_size=44, color=INK),
                      Text("Tom Ray, 1991", font=SERIF, font_size=24, color=SOFT)).arrange(DOWN, buff=0.2)
        head.to_edge(UP, buff=0.6)
        strip = running(memory(), 2.4).move_to([0, 0.5, 0])
        told = lines("programs that copy themselves, with mistakes", "parasites evolved",
                     "then hosts that were immune to them", size=26, colour=SOFT)
        told.arrange(DOWN, buff=0.22).move_to([0, -2.2, 0])
        self.act(FadeOut(one), FadeOut(two), run_time=0.8)
        self.act(FadeIn(head), FadeIn(strip), run_time=1.2)
        for line in told:
            self.act(FadeIn(line), run_time=0.8)
            self.wait(2.6)
            self.used += 2.6
        self.rest(2)
        still([strip])
        end = lines(("and then: nothing new", INK, 40), ("", SOFT, 14),
                    ("life on Earth: four billion years, and still inventing", SOFT),
                    ("no program has yet been shown to do the same", SOFT), size=28)
        end.arrange(DOWN, buff=0.3)
        self.act(FadeOut(head), FadeOut(strip), FadeOut(told), run_time=0.8)
        self.act(FadeIn(end[0]), run_time=1.2)
        self.wait(3.0)
        self.used += 3.0
        self.act(FadeIn(end[2:], lag_ratio=0.5), run_time=2.5)
        self.close()


class A1Together(Beats):
    """All six side by side; the space each was given; the spaces as nets of points; the nets come loose."""

    def construct(self):
        cards = [act1.A1Life, act1.A1Ant, act1.A1Spots, act1.A1Flock, act1.A1Particles, act1.A1Lenia]
        spaces = ["a grid", "a grid", "a grid", "a plane", "a plane", "a fine grid"]
        centres = [np.array([x, y, 0.0]) for y in (1.6, -1.55) for x in (-4.4, 0.0, 4.4)]
        side = 2.5
        screens = [running(card.pictures(None), side).move_to(centre) for card, centre in zip(cards, centres)]
        self.act(*[FadeIn(screen) for screen in screens], run_time=1.5)
        self.rest(0)
        cells, nodes = 8, 6
        grids = VGroup()
        for centre in centres:
            grid = VGroup()
            for k in range(cells + 1):
                at = -side / 2 + side * k / cells
                grid.add(Line(centre + [at, -side / 2, 0], centre + [at, side / 2, 0]),
                         Line(centre + [-side / 2, at, 0], centre + [side / 2, at, 0]))
            grids.add(grid.set_stroke(color=GOLD, width=1.6, opacity=0.9))
        names = VGroup(*[Text(space, font=MONO, font_size=22, color=GOLD).move_to(centre + [0, -side / 2 - 0.22, 0])
                         for space, centre in zip(spaces, centres)])
        self.act(*[Create(grid, lag_ratio=0.05) for grid in grids], run_time=3.0)
        self.act(FadeIn(names), run_time=1.0)
        told = Text("drawn by the programmer, before anything was alive", font=SERIF, font_size=26, color=INK)
        told.move_to([0, 3.5, 0])
        self.act(FadeIn(told), run_time=1.0)
        self.rest(1)
        still(screens)
        rng = np.random.default_rng(5)
        graph, dots, home = nx.Graph(), {}, {}
        for p, centre in enumerate(centres):
            for i in range(nodes):
                for j in range(nodes):
                    key = (p, i, j)
                    home[key] = centre + [side * (i / (nodes - 1) - 0.5), side * (j / (nodes - 1) - 0.5), 0]
                    dots[key] = Dot(home[key], radius=0.055, color=PALETTE[p])
                    graph.add_node(key)
                    if i:
                        graph.add_edge(key, (p, i - 1, j))
                    if j:
                        graph.add_edge(key, (p, i, j - 1))
        links = {edge: Line(home[edge[0]], home[edge[1]], color=SOFT, stroke_width=1.6).set_stroke(opacity=0.7)
                 for edge in graph.edges}
        self.act(FadeOut(told), *[FadeOut(screen) for screen in screens], FadeOut(grids), FadeOut(names),
                 *[FadeIn(link) for link in links.values()], *[FadeIn(dot) for dot in dots.values()], run_time=2.5)
        self.rest(2)
        gone = []
        for edge in list(graph.edges):                           # some links go, but no point is left alone
            if rng.random() < 0.3:
                graph.remove_edge(*edge)
                if nx.has_path(graph, *edge):
                    gone.append(edge)
                else:
                    graph.add_edge(*edge)
        for p in range(6):                                       # the six nets are joined to their neighbours
            for q in (p + 1, p + 3):
                if q < 6 and (q % 3 != 0 or q == p + 3):
                    for _ in range(3):
                        a, b = (p, *rng.integers(0, nodes, 2)), (q, *rng.integers(0, nodes, 2))
                        graph.add_edge(tuple(int(x) for x in a), tuple(int(x) for x in b))
        new = [edge for edge in graph.edges if edge not in links and (edge[1], edge[0]) not in links]
        spread = nx.spring_layout(graph, pos={k: v[:2] for k, v in home.items()}, iterations=40, seed=2, k=0.35)
        xy = np.array(list(spread.values()))
        middle, size = xy.mean(0), np.abs(xy - xy.mean(0)).max(0)
        place = {k: np.array([5.8 * (v[0] - middle[0]) / size[0], 3.1 * (v[1] - middle[1]) / size[1], 0])
                 for k, v in spread.items()}
        for edge, link in links.items():
            link.add_updater(lambda l, e=edge: l.put_start_and_end_on(dots[e[0]].get_center(),
                                                                      dots[e[1]].get_center()))
        self.act(*[FadeOut(links[edge]) for edge in gone if edge in links],
                 *[dots[k].animate.shift([*rng.normal(0, 0.12, 2), 0]) for k in dots], run_time=2.5)
        for edge in gone:
            links.pop(edge, None)
        fresh = {edge: Line(place[edge[0]], place[edge[1]], color=SOFT, stroke_width=1.6).set_stroke(opacity=0.7)
                 for edge in new}
        self.act(*[dots[k].animate.move_to(place[k]) for k in dots], run_time=4.5)
        self.act(*[FadeIn(link) for link in fresh.values()], run_time=1.5)
        self.rest(3)
        still(links.values())
        ask = lines("What if an artificial life could be defined", "in this more general kind of space?", size=38)
        ask.arrange(DOWN, buff=0.3)
        veil = Rectangle(width=15, height=9, fill_color=STAGE, fill_opacity=0.78, stroke_width=0)
        self.act(FadeIn(veil), run_time=1.0)
        self.act(FadeIn(ask, lag_ratio=0.3), run_time=2.0)
        self.close()


class A2Square(Beats):
    def construct(self):
        size, state = 41, {"reach": 0.0}

        def draw(frame):
            y, x = np.ogrid[-(size // 2):size // 2 + 1, -(size // 2):size // 2 + 1]
            far = np.maximum(np.abs(x), np.abs(y))                # a diagonal step counts as one step
            lit = np.where(far <= state["reach"], 0.3 + 0.7 * np.exp(-(state["reach"] - far) / 3), 0.035)
            return glow(lit, "ice")
        grid = running(draw, 6.2).to_edge(LEFT, buff=0.8)
        head = Text("Why not simply a grid?", font=SERIF, font_size=30, color=INK).to_corner(UP + LEFT, buff=0.45)
        grid.shift(0.25 * DOWN)
        told = lines("In the Game of Life", "nothing travels faster", "than one cell in one step.", size=30)
        told.next_to(grid, RIGHT, buff=0.8).align_to(grid, UP).shift(0.5 * DOWN)
        self.add(head)
        self.act(FadeIn(grid), run_time=1.0)
        self.act(FadeIn(told, lag_ratio=0.3), run_time=2.0)
        state["reach"] = 0.3
        self.rest(0)
        steps = Text("step 0", font=MONO, font_size=28, color=GOLD).next_to(told, DOWN, buff=0.7, aligned_edge=LEFT)
        self.act(FadeIn(steps), run_time=0.5)
        for step in range(1, 11):
            state["reach"] = step
            again = Text(f"step {step}", font=MONO, font_size=28, color=GOLD).move_to(steps, aligned_edge=LEFT)
            self.remove(steps)
            self.add(again)
            steps = again
            self.wait(0.75)
            self.used += 0.75
        square = lines(("after ten steps:", SOFT), ("a square, not a circle", INK), size=30)
        square.next_to(steps, DOWN, buff=0.5, aligned_edge=LEFT)
        self.act(FadeIn(square, lag_ratio=0.3), run_time=1.5)
        self.rest(1)
        cell = grid.height / size
        ring = Circle(radius=10.5 * cell, color=GOLD, stroke_width=3).move_to(grid)
        self.act(Create(ring), run_time=2.0)
        more = lines(("along the diagonal:", SOFT), ("1.41 times as far", GOLD), size=30)
        more.next_to(square, DOWN, buff=0.5, aligned_edge=LEFT)
        self.act(FadeIn(more, lag_ratio=0.3), run_time=1.5)
        still([grid])
        self.close()


def lattice(kind, centre, step=0.52, reach=3):
    """Points of a square grid or of a grid of triangles, about the centre."""
    points = []
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1):
            p = np.array([i + (0.5 * j if kind == "hexagons" else 0), j * (np.sqrt(3) / 2 if kind == "hexagons" else 1), 0])
            if np.linalg.norm(p) <= reach + 0.01:
                points.append(np.array(centre) + step * p)
    return VGroup(*[Dot(p, radius=0.04, color=SOFT) for p in points])


class A2Gas(Beats):
    def construct(self):
        head = Text("Why not simply a grid?", font=SERIF, font_size=30, color=INK).to_corner(UP + LEFT, buff=0.45)
        self.add(head)
        left, right = [-3.6, 0.2, 0], [3.6, 0.2, 0]
        squares = lattice("squares", left)
        four = VGroup(*[Arrow(left, np.array(left) + 1.0 * np.array([np.cos(a), np.sin(a), 0]), buff=0, color=ACCENT,
                              stroke_width=5, max_tip_length_to_length_ratio=0.25)
                        for a in np.arange(4) * np.pi / 2])
        whirl = Square(side_length=2.3, color=GOLD, stroke_width=3).move_to(left)
        under = lines(("1973: a gas on a square grid", INK), ("its whirls come out square", GOLD), size=26)
        under.arrange(DOWN, buff=0.18).move_to([left[0], -2.7, 0])
        self.act(FadeIn(squares), run_time=1.2)
        self.act(*[Create(arrow) for arrow in four], run_time=1.5)
        self.act(FadeIn(under[0]), run_time=1.0)
        self.wait(2.0)
        self.used += 2.0
        self.act(Create(whirl), FadeIn(under[1]), run_time=2.0)
        self.rest(0)
        hexagons = lattice("hexagons", right)
        six = VGroup(*[Arrow(right, np.array(right) + 1.0 * np.array([np.cos(a), np.sin(a), 0]), buff=0, color=ACCENT,
                             stroke_width=5, max_tip_length_to_length_ratio=0.25)
                       for a in np.arange(6) * np.pi / 3])
        round_ = Circle(radius=1.2, color=GOLD, stroke_width=3).move_to(right)
        beside = lines(("1986: a grid of hexagons", INK), ("the whirls are round", GOLD), size=26)
        beside.arrange(DOWN, buff=0.18).move_to([right[0], -2.7, 0])
        self.act(FadeIn(hexagons), run_time=1.0)
        self.act(*[Create(arrow) for arrow in six], FadeIn(beside[0]), run_time=1.5)
        self.act(Create(round_), FadeIn(beside[1]), run_time=1.5)
        three = Text("in three dimensions: no regular grid is enough. It took a grid in four.", font=SERIF,
                     font_size=26, color=INK).move_to([0, 2.5, 0])
        self.wait(1.5)
        self.used += 1.5
        self.act(FadeIn(three), run_time=1.5)
        self.close()


def kernel(reach, size):
    """Lenia's ring, as weights on a grid of cells: the cells within `reach` of the middle one."""
    y, x = np.ogrid[-(size // 2):size // 2 + 1, -(size // 2):size // 2 + 1]
    r = np.sqrt(x * x + y * y) / reach
    inside = (r > 0) & (r < 1)
    weight = np.where(inside, np.exp(4 - 1 / np.where(inside, r * (1 - r), 1)), 0)
    return weight, int(((x * x + y * y <= reach * reach) & ((x != 0) | (y != 0))).sum())


class A2Lenia(Beats):
    def construct(self):
        head = Text("Why not simply a grid?", font=SERIF, font_size=30, color=INK).to_corner(UP + LEFT, buff=0.45)
        self.add(head)
        creature = running(act1.A1Lenia.pictures(None), 3.3).move_to([-4.4, 0.6, 0])
        name = Text("Lenia", font=MONO, font_size=22, color=SOFT).next_to(creature, DOWN, buff=0.3)
        weight, count = kernel(13, 31)
        ring = running(lambda frame: glow(0.06 + 0.94 * weight, "ember", 0.7), 3.3).move_to([4.4, 0.6, 0])
        reads = Text(f"Lenia: one cell reads {count}", font=MONO, font_size=22, color=GOLD)
        reads.next_to(ring, DOWN, buff=0.3)
        self.act(FadeIn(creature), FadeIn(name), run_time=1.2)
        self.wait(3.5)
        self.used += 3.5
        self.act(FadeIn(ring), FadeIn(reads), run_time=1.5)
        self.rest(0)
        eight = np.full((31, 31), 0.0)
        eight[14:17, 14:17] = 1.0
        eight[15, 15] = 0.0
        small = running(lambda frame: glow(0.06 + 0.94 * eight, "ice"), 3.3).move_to([0.0, 0.6, 0])
        was = Text("Game of Life: 8", font=MONO, font_size=22, color=ACCENT).next_to(small, DOWN, buff=0.3)
        self.act(FadeIn(small), FadeIn(was), run_time=1.5)
        self.rest(1)
        three = VGroup(*[Text(word, font=SERIF, font_size=36, color=INK)
                         for word in ("still flat", "still fixed", "still given")]).arrange(RIGHT, buff=1.0)
        three.move_to([0, -2.9, 0])
        self.act(FadeIn(three, lag_ratio=0.6), run_time=3.0)
        still([creature, ring, small])
        self.close()


class A2Space(Beats):
    def construct(self):
        head = Text("Why not simply a grid?", font=SERIF, font_size=30, color=INK).to_corner(UP + LEFT, buff=0.45)
        self.add(head)
        rays = VGroup(*[Line([0, 0, 0], 1.6 * np.array([np.cos(a), np.sin(a), 0]), color=GOLD, stroke_width=2.5)
                        for a in np.arange(24) * np.pi / 12]).move_to([0, 1.2, 0])
        told = lines(("light: equally fast in every direction", INK),
                     ("measured to one part in a billion billion", SOFT), size=30)
        told.arrange(DOWN, buff=0.25).move_to([0, -1.5, 0])
        self.act(Create(rays, lag_ratio=0.03), run_time=2.5)
        self.act(FadeIn(told, lag_ratio=0.4), run_time=2.0)
        self.rest(0)
        quote = VGroup(Text("“Spacetime tells matter how to move;", font=SERIF, font_size=36, color=INK),
                       Text("matter tells spacetime how to curve.”", font=SERIF, font_size=36, color=INK),
                       Text("John Wheeler", font=SERIF, font_size=24, color=SOFT)).arrange(DOWN, buff=0.3)
        self.act(FadeOut(rays), FadeOut(told), run_time=0.8)
        self.act(FadeIn(quote, lag_ratio=0.3), run_time=2.5)
        self.rest(1)
        rng = np.random.default_rng(8)
        graph = nx.random_geometric_graph(26, 0.3, seed=3)
        where = {k: np.array([5.0 * (v[0] - 0.5), 3.0 * (v[1] - 0.5) + 0.8, 0]) for k, v in
                 nx.get_node_attributes(graph, "pos").items()}
        net = VGroup(*[Line(where[a], where[b], color=SOFT, stroke_width=2).set_stroke(opacity=0.6)
                       for a, b in graph.edges],
                     *[Dot(where[k], radius=0.08, color=PALETTE[int(rng.integers(6))]) for k in graph.nodes])
        ask = lines(("No grid: a network.", INK, 36), ("Which one? And who decides how it changes?", GOLD, 30))
        ask.arrange(DOWN, buff=0.3).move_to([0, -2.6, 0])
        self.act(FadeOut(quote), run_time=0.8)
        self.act(FadeIn(net), run_time=1.5)
        self.act(FadeIn(ask, lag_ratio=0.5), run_time=2.5)
        self.close()


class A3Families(Beats):
    def construct(self):
        head = Text("Who draws the network?", font=SERIF, font_size=30, color=INK).to_corner(UP + LEFT, buff=0.45)
        self.add(head)
        columns = [-5.25, -1.75, 1.75, 5.25]
        titles = ["1  It is fixed", "2  Chance draws it", "3  A law rewrites it", "4  Its inhabitants"]
        notes = [("a cellular automaton", "on a given network"), ("random networks,", "1959 and 1999"),
                 ("Wolfram Physics", "Project, 2020"), ("a slime mould;", "Tero and others, 2010")]
        rng = np.random.default_rng(3)

        def frame(k):
            title = Text(titles[k], font=MONO, font_size=17, color=ACCENT).move_to([columns[k], 2.45, 0])
            note = lines(*notes[k], size=20, colour=SOFT, gap=0.12)
            note.arrange(DOWN, buff=0.12).move_to([columns[k], -2.2, 0])
            return title, note

        def net(graph, where, colour=ACCENT, radius=0.07):
            return ({edge: Line(where[edge[0]], where[edge[1]], color=SOFT, stroke_width=2).set_stroke(opacity=0.65)
                     for edge in graph.edges},
                    {k: Dot(where[k], radius=radius, color=colour) for k in graph.nodes})

        def placed(graph, k, seed=1, size=1.35):
            spread = nx.spring_layout(graph, seed=seed)
            xy = np.array(list(spread.values()))
            scale = size / np.abs(xy).max()
            return {node: np.array([columns[k] + scale * p[0], 0.2 + scale * p[1], 0]) for node, p in spread.items()}

        # 1: fixed
        title, note = frame(0)
        graph = nx.connected_watts_strogatz_graph(12, 4, 0.3, seed=2)
        edges, dots = net(graph, placed(graph, 0))
        self.act(FadeIn(title), *[FadeIn(m) for m in list(edges.values()) + list(dots.values())], run_time=1.5)
        for _ in range(4):
            self.act(*[dots[k].animate.set_color(PALETTE[int(rng.integers(6))]) for k in dots], run_time=0.8)
            self.wait(0.6)
            self.used += 0.6
        self.act(FadeIn(note), run_time=0.8)
        self.rest(0)
        # 2: chance
        title, note = frame(1)
        graph = nx.barabasi_albert_graph(14, 1, seed=4)
        where = placed(graph, 1, seed=3)
        edges, dots = net(graph, where, PINK)
        self.act(FadeIn(title), FadeIn(dots[0]), FadeIn(dots[1]), FadeIn(edges[(0, 1)]), run_time=1.2)
        for node in range(2, 14):
            mine = [edge for edge in edges if node in edge and max(edge) == node]
            self.act(FadeIn(dots[node]), *[Create(edges[edge]) for edge in mine], run_time=0.6)
        self.act(FadeIn(note), run_time=0.8)
        self.rest(1)
        # 3: a law from outside: every tip gets two more, again and again
        title, note = frame(2)
        tree = nx.balanced_tree(2, 4)
        where = placed(tree, 2, seed=5, size=1.45)
        edges, dots = net(tree, where, VIOLET, 0.055)
        depth = nx.shortest_path_length(tree, 0)
        self.act(FadeIn(title), FadeIn(dots[0]), run_time=1.2)
        for level in range(1, 5):
            grown = [n for n in tree.nodes if depth[n] == level]
            self.act(*[FadeIn(dots[n]) for n in grown],
                     *[Create(edges[edge]) for edge in edges if max(depth[edge[0]], depth[edge[1]]) == level],
                     run_time=1.6)
            self.wait(0.8)
            self.used += 0.8
        self.act(FadeIn(note), run_time=0.8)
        self.rest(2)
        # 4: those who live on it: many thin threads, of which the useful ones are kept
        title, note = frame(3)
        food = {k: np.array([columns[3] + 1.3 * x, 0.2 + 1.3 * y, 0]) for k, (x, y) in enumerate(
            [(-0.9, 0.7), (-0.2, 0.95), (0.7, 0.8), (0.95, 0.0), (0.5, -0.8), (-0.3, -0.9), (-0.95, -0.3), (0.0, 0.1),
             (-0.45, 0.3)])}
        mesh = nx.Graph()
        mesh.add_weighted_edges_from([(a, b, float(np.linalg.norm(food[a] - food[b])))
                                      for a in food for b in food if a < b
                                      and np.linalg.norm(food[a] - food[b]) < 1.75])
        kept = set(nx.minimum_spanning_tree(mesh).edges) | {(0, 8), (3, 7)}
        threads = {edge: Line(food[edge[0]], food[edge[1]], color=MINT, stroke_width=1.5).set_stroke(opacity=0.5)
                   for edge in mesh.edges}
        cities = VGroup(*[Dot(p, radius=0.09, color=GOLD) for p in food.values()])
        self.act(FadeIn(title), FadeIn(cities), run_time=1.2)
        self.act(*[Create(thread) for thread in threads.values()], run_time=3.0)
        self.wait(1.5)
        self.used += 1.5
        self.act(*[thread.animate.set_stroke(width=5, opacity=1.0) if edge in kept or edge[::-1] in kept
                   else FadeOut(thread) for edge, thread in threads.items()], run_time=3.0)
        self.act(FadeIn(note), run_time=0.8)
        self.rest(3)
        plan = lines(("A creature on every node,", INK), ("with the pen in its hand.", GOLD), size=36)
        plan.arrange(DOWN, buff=0.2).scale(0.9).move_to([0, -3.3, 0])
        veil = Rectangle(width=15, height=1.3, fill_color=STAGE, fill_opacity=0.9, stroke_width=0).move_to(plan)
        self.act(FadeIn(veil), FadeIn(plan, lag_ratio=0.4), run_time=2.5)
        self.close()


class A12(Beats):
    def construct(self):
        import script
        head = Text("What was found, and what was not", font=SERIF, font_size=30, color=INK)
        head.to_corner(UP + LEFT, buff=0.45)
        self.add(head)
        rules = VGroup(*[Text(f"{k + 1}  {rule}", font=MONO, font_size=28, color=INK)
                         for k, rule in enumerate(script.RULES)]).arrange(DOWN, aligned_edge=LEFT, buff=0.26)
        for rule in rules:
            self.act(FadeIn(rule), run_time=0.7)
            self.wait(1.3)
            self.used += 1.3
        self.rest(0)
        ask = Text("Is it alive?", font=SERIF, font_size=48, color=INK).move_to([0, 2.0, 0])
        has = VGroup(*[Text(word, font=SERIF, font_size=30, color=ACCENT)
                       for word in ("birth", "death", "inheritance", "variation", "selection")])
        has.arrange(RIGHT, buff=0.55).move_to([0, 0.6, 0])
        then = lines(("its brains get better at their game for a few hundred steps", SOFT),
                     ("and then they stop", GOLD, 34), size=28)
        then.arrange(DOWN, buff=0.3).move_to([0, -1.4, 0])
        self.act(FadeOut(rules), run_time=0.8)
        self.act(FadeIn(ask), run_time=1.0)
        self.act(FadeIn(has, lag_ratio=0.5), run_time=4.0)
        self.wait(2.0)
        self.used += 2.0
        self.act(FadeIn(then[0]), run_time=1.5)
        self.wait(3.0)
        self.used += 3.0
        self.act(FadeIn(then[1]), run_time=1.5)
        self.rest(1)
        wall = lines(("the same wall the others ran into", SOFT, 30),
                     ("but here, the space is part of the game", INK, 36))
        wall.arrange(DOWN, buff=0.4)
        self.act(FadeOut(ask), FadeOut(has), FadeOut(then), run_time=0.8)
        self.act(FadeIn(wall, lag_ratio=0.6), run_time=3.0)
        self.rest(2)
        true = lines(("the rules were not found in this order", SOFT),
                     ("the real search was longer, with many more dead ends", SOFT), ("", SOFT, 12),
                     ("every run you saw is a real run of the code you saw", INK, 32), size=28)
        true.arrange(DOWN, buff=0.3)
        self.act(FadeOut(wall), run_time=0.8)
        self.act(FadeIn(true[:2], lag_ratio=0.5), run_time=3.0)
        self.wait(4.0)
        self.used += 4.0
        self.act(FadeIn(true[3]), run_time=1.5)
        self.rest(3)
        quote = VGroup(Text("“We can only see a short distance ahead, but we", font=SERIF, font_size=32, color=INK),
                       Text("can see plenty there that needs to be done.”", font=SERIF, font_size=32, color=INK),
                       Text("Alan Turing, 1950", font=SERIF, font_size=24, color=SOFT)).arrange(DOWN, buff=0.28)
        name = VGroup(Text("Graph of Life", font=SERIF, font_size=64, color=INK),
                      Text("github.com/graphoflife/GraphOfLife", font=MONO, font_size=24, color=ACCENT))
        name.arrange(DOWN, buff=0.45)
        self.act(FadeOut(true), FadeOut(head), run_time=0.8)
        self.act(FadeIn(quote, lag_ratio=0.3), run_time=2.0)
        self.wait(4.2)
        self.used += 4.2
        self.act(FadeOut(quote), run_time=0.8)
        self.act(FadeIn(name, lag_ratio=0.4), run_time=1.5)
        self.close()

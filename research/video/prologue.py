"""The prologue of the video: what the goal is, before any code. Seven scenes, each as long as its narration
(book/pages/the-video-script.md), slow on purpose.

    .venv/bin/python -m manim render -qm research/video/prologue.py P1Opening     (and P2Goal ... P7Plan)

Every length below is in seconds and is the narration's, read at an easy pace."""
import colorsys, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import networkx as nx
from manim import (DOWN, LEFT, ORIGIN, RIGHT, UP, Circle, Create, Dot, FadeIn, FadeOut, GrowFromCenter, LaggedStart,
                   Line, ManimColor, Scene, Square, Text, Transform, Uncreate, ValueTracker, VGroup, Write, linear,
                   smooth)
from style import (ACCENT, GOLD, INK, MONO, SERIF, SOFT, STAGE, WARN, World, caption, in_space, kept_world, title)


def words(text, size=34, colour=INK):
    return Text(text, font=SERIF, font_size=size, color=colour)


def hue(h, s=0.75, v=1.0):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return ManimColor.from_rgb((r, g, b))


_LAID = {}


def living_world(scene, centre=(0, 0, 0), size=3.0, speed=0.12):
    """A piece of a real world on the stage, turning: 300 agents of round 3's world s3026 as the lab kept it at
    iteration 3,000 (research/video/make_world.py)."""
    n, edges, tokens, start = kept_world()
    if "P" not in _LAID:
        _LAID["P"] = in_space(n, edges, seed=5)
    world = World(_LAID["P"], edges, tokens=tokens, centre=centre, size=size)
    world.start = start
    scene.add(world.spin(speed), world.group)
    return world


class P1Opening(Scene):
    """38 s. A world turns in the dark; the title comes late."""

    def construct(self):
        world = living_world(self)
        world.fade.set_value(0.0)
        self.play(world.fade.animate.set_value(1.0), run_time=5.0, rate_func=smooth)
        self.wait(17.0)                                   # every dot is an agent ... nobody drew this shape
        head = title("Graph of Life", 64).to_edge(DOWN, buff=1.0)
        back = head.copy().set_color(STAGE).set_stroke(STAGE, width=14, opacity=0.85)
        self.play(FadeIn(back, run_time=0.6), Write(head), run_time=2.4)
        self.wait(9.6)
        self.play(FadeOut(head), FadeOut(back), world.fade.animate.set_value(0.0), run_time=3.0)
        self.wait(1.0)


class P2Goal(Scene):
    """40 s. The goal: artificial life. Three lines, one at a time, beside the turning world."""

    def construct(self):
        world = living_world(self, centre=(3.3, 0, 0), size=2.5)
        world.fade.set_value(0.0)
        self.play(world.fade.animate.set_value(0.8), run_time=3.0)
        lines = [words("The goal: artificial life.", 40),
                 words("Life has been inventing", 32, SOFT), words("for four billion years.", 32, SOFT),
                 words("Can a few rules,", 32, SOFT), words("left alone, do the same?", 32, SOFT)]
        VGroup(*lines).arrange(DOWN, aligned_edge=LEFT, buff=0.32).to_edge(LEFT, buff=0.8)
        lines[3].shift(DOWN * 0.3); lines[4].shift(DOWN * 0.3)
        self.play(Write(lines[0]), run_time=2.0)
        self.wait(4.0)
        self.play(FadeIn(lines[1], shift=UP * 0.15), run_time=1.2)
        self.play(FadeIn(lines[2], shift=UP * 0.15), run_time=1.2)
        self.wait(10.0)                                   # ... no program has been shown to do the same
        self.play(FadeIn(lines[3], shift=UP * 0.15), run_time=1.2)
        self.play(FadeIn(lines[4], shift=UP * 0.15), run_time=1.2)
        self.wait(12.2)
        self.play(*[FadeOut(l) for l in lines], world.fade.animate.set_value(0.0), run_time=3.0)
        self.wait(1.0)


def small_network(n=11, seed=2, centre=(2.6, -0.1), reach=2.9):
    """A few agents on a plane, for the scenes that show one rule: positions and links."""
    g = nx.connected_watts_strogatz_graph(n, 4, 0.35, seed=seed)
    pos = nx.spring_layout(g, seed=seed, iterations=300)
    P = np.array([pos[i] for i in range(n)]); P -= P.mean(axis=0); P /= np.abs(P).max()
    points = np.stack([centre[0] + P[:, 0] * reach, centre[1] + P[:, 1] * reach * 0.82, np.zeros(n)], axis=1)
    return points, list(g.edges())


def size_of(tokens):
    return 0.07 + 0.021 * np.sqrt(max(0.0, tokens))


class P3Tokens(Scene):
    """50 s. A closed world: a fixed pile of tokens, shared out; health and ammunition; an agent that loses
    everything is gone."""

    def construct(self):
        points, edges = small_network()
        n = len(points)
        links = {e: Line(points[e[0]], points[e[1]], color=ACCENT, stroke_width=2).set_stroke(opacity=0.45) for e in edges}
        agents = [Dot(points[i], radius=0.06, color=ACCENT) for i in range(n)]
        # the pile: a hundred counters, each standing for ten tokens
        pile = VGroup(*[Dot(radius=0.055, color=GOLD) for _ in range(100)]).arrange_in_grid(10, 10, buff=0.07)
        pile.move_to([-4.3, 0.2, 0])
        total = Text("1,000 tokens", font=MONO, font_size=30, color=GOLD).next_to(pile, UP, buff=0.35)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in pile], lag_ratio=0.01), run_time=2.5)
        self.play(FadeIn(total, shift=UP * 0.1))
        self.wait(2.5)                                    # the world is closed. It holds a fixed number of tokens
        self.play(LaggedStart(*[Create(l) for l in links.values()], lag_ratio=0.04),
                  LaggedStart(*[GrowFromCenter(a) for a in agents], lag_ratio=0.05), run_time=2.5)

        # shared out: unevenly, as chance has it
        rng = np.random.default_rng(7)
        share = rng.multinomial(100, np.ones(n) / n)
        tokens = share * 10.0
        owner = np.repeat(np.arange(n), share)
        rng.shuffle(owner)
        self.play(LaggedStart(*[d.animate.move_to(points[o]).set_opacity(0.0) for d, o in zip(pile, owner)], lag_ratio=0.012),
                  *[a.animate.set_width(2 * size_of(t)) for a, t in zip(agents, tokens)], run_time=4.5)
        self.remove(*pile)
        closed = caption("None are made.\nNone are destroyed.", 30).move_to([-4.3, -0.5, 0])
        self.play(total.animate.move_to([-4.3, 0.7, 0]), FadeIn(closed, shift=UP * 0.1))
        self.wait(6.0)                                    # every rule only moves them from one agent to another

        # one agent puts its tokens at risk, and loses them
        deg = {i: [b if a == i else a for a, b in edges if i in (a, b)] for i in range(n)}
        loser = min(range(n), key=lambda i: (abs(len(deg[i]) - 3), tokens[i]))
        two = caption("health\nand ammunition", 30).move_to([-4.3, -0.5, 0])
        self.play(Transform(closed, two), agents[loser].animate.set_color(GOLD))
        self.wait(7.0)                                    # health: no tokens, dead. Ammunition: to take, risk your own

        def fly(src, dst, count, colour=GOLD):
            dots = VGroup(*[Dot(points[src], radius=0.045, color=colour) for _ in range(count)])
            return dots, LaggedStart(*[d.animate.move_to(points[dst]) for d in dots], lag_ratio=0.12)

        moves, flown = [], []
        out = int(tokens[loser] // 10)
        nb = deg[loser]
        for k, v in enumerate(nb):
            count = max(1, out // len(nb))
            dots, anim = fly(loser, v, count); flown.append(dots); moves.append(anim)
            tokens[v] += count * 10
        tokens[loser] = 0
        self.play(*moves, agents[loser].animate.set_width(2 * size_of(0)), run_time=3.0)
        self.play(*[FadeOut(d) for d in flown], *[agents[v].animate.set_width(2 * size_of(tokens[v])) for v in nb], run_time=1.2)
        self.wait(2.0)                                    # whatever one agent wins, another has lost
        gone = [links[e] for e in edges if loser in e]
        self.play(agents[loser].animate.set_color(WARN), *[l.animate.set_color(WARN) for l in gone], run_time=1.0)
        self.wait(1.5)
        self.play(FadeOut(agents[loser], scale=0.2), *[Uncreate(l) for l in gone], run_time=2.0)
        still = Text("still 1,000 tokens", font=MONO, font_size=30, color=GOLD).move_to(total)
        self.play(Transform(total, still))
        self.wait(6.3)                                    # an agent that loses everything vanishes from the world
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=2.0)
        self.wait(1.0)


class P4Space(Scene):
    """45 s. No map: a grid dissolves into a network; a child is a new place; an unused link is cut."""

    def construct(self):
        # a grid, as most artificial worlds have
        side, cell = 7, 0.62
        grid = VGroup(*[Square(cell, color=SOFT, stroke_width=1.5).move_to([(c - 3) * cell, (r - 3) * cell, 0])
                        for r in range(side) for c in range(side)])
        rng = np.random.default_rng(3)
        alive = rng.choice(side * side, 14, replace=False)
        cells = VGroup(*[Square(cell * 0.82, color=ACCENT, fill_opacity=0.8, stroke_width=0).move_to(grid[i]) for i in alive])
        label = caption("most artificial worlds live on a grid", 30).to_edge(DOWN, buff=0.7)
        self.play(Create(grid, lag_ratio=0.01), run_time=2.5)
        self.play(FadeIn(cells, lag_ratio=0.05), FadeIn(label, shift=UP * 0.1), run_time=1.5)
        self.wait(7.0)                                    # ... drawn by the programmer before anything is alive

        # the cells become agents, the grid goes, links come
        start = np.array([grid[i].get_center() for i in alive])
        g = nx.random_geometric_graph(14, 0.42, seed=6, pos={i: (start[i][0] / 4, start[i][1] / 4) for i in range(14)})
        if not nx.is_connected(g):
            comps = [list(c) for c in nx.connected_components(g)]
            for a, b in zip(comps, comps[1:]):
                g.add_edge(a[0], b[0])
        pos = nx.spring_layout(g, seed=4, iterations=300, pos={i: (start[i][0] / 4, start[i][1] / 4) for i in range(14)})
        P = np.array([pos[i] for i in range(14)]); P -= P.mean(axis=0); P /= np.abs(P).max()
        target = np.stack([P[:, 0] * 3.6, P[:, 1] * 2.5, np.zeros(14)], axis=1)
        agents = [Dot(start[i], radius=0.14, color=ACCENT) for i in range(14)]
        here = caption("here there is no grid: only agents and links", 30).to_edge(DOWN, buff=0.7)
        self.play(*[Transform(c, a) for c, a in zip(cells, agents)], FadeOut(grid), Transform(label, here), run_time=2.5)
        self.remove(*cells); self.add(*agents)
        links = {e: Line(target[e[0]], target[e[1]], color=ACCENT, stroke_width=2).set_stroke(opacity=0.5) for e in g.edges()}
        self.play(*[a.animate.move_to(target[i]) for i, a in enumerate(agents)], run_time=2.5)
        self.play(LaggedStart(*[Create(l) for l in links.values()], lag_ratio=0.06), run_time=2.5)
        self.wait(8.0)                                    # who your neighbours are is the only kind of place there is

        # a child is a new place
        parent = max(range(14), key=lambda i: target[i][0])
        spot = target[parent] + np.array([0.95, 0.75, 0])
        child = Dot(target[parent], radius=0.11, color=GOLD)
        birth = Line(target[parent], spot, color=GOLD, stroke_width=2.5)
        made = caption("a child is a new place", 30).to_edge(DOWN, buff=0.7)
        self.play(Transform(label, made), child.animate.move_to(spot), Create(birth), run_time=2.0)
        other = min((i for i in g.neighbors(parent)), key=lambda i: np.linalg.norm(target[i] - spot))
        second = Line(spot, target[other], color=GOLD, stroke_width=2.5)
        self.play(Create(second), run_time=1.2)
        self.wait(3.5)
        # an unused link is cut
        spare = max(links, key=lambda e: np.linalg.norm(target[e[0]] - target[e[1]]) if g.degree(e[0]) > 2 and g.degree(e[1]) > 2 else 0)
        cut = caption("a link that is not used is cut", 30).to_edge(DOWN, buff=0.7)
        self.play(Transform(label, cut), links[spare].animate.set_color(WARN).set_stroke(opacity=1.0), run_time=1.2)
        self.play(Uncreate(links[spare]), run_time=1.5)
        self.wait(3.0)
        built = caption("the inhabitants build their space", 32).to_edge(DOWN, buff=0.7).set_color(INK)
        self.play(Transform(label, built))
        self.wait(3.6)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=2.0)
        self.wait(1.0)


class P5Pressure(Scene):
    """50 s. Brains as colours; a place is taken and the winner's brain copied into it; every copy a little
    changed; many takings, and the colours drift apart."""

    def construct(self):
        points, edges = small_network(n=16, seed=5, centre=(0.0, 0.25), reach=3.4)
        n = len(points)
        rng = np.random.default_rng(11)
        colour = list(rng.random(n))                       # a brain is a hue
        links = {e: Line(points[e[0]], points[e[1]], color=SOFT, stroke_width=2).set_stroke(opacity=0.4) for e in edges}
        agents = [Dot(points[i], radius=0.2, color=hue(colour[i])) for i in range(n)]
        label = caption("every agent carries a small brain", 30).to_edge(DOWN, buff=0.55)
        self.play(LaggedStart(*[Create(l) for l in links.values()], lag_ratio=0.03),
                  LaggedStart(*[GrowFromCenter(a) for a in agents], lag_ratio=0.05), run_time=3.0)
        self.play(FadeIn(label, shift=UP * 0.1))
        self.wait(8.0)                                    # nobody trains it, and nobody scores it

        def take(winner, place, run_time=2.2, jitter=0.045):
            """The winner's brain crosses the link into the place it took, and arrives a little changed."""
            new = colour[winner] + rng.normal(0, jitter)
            ball = Dot(points[winner], radius=0.12, color=hue(colour[winner]))
            self.play(ball.animate.move_to(points[place]), run_time=run_time * 0.6)
            self.play(agents[place].animate.set_color(hue(new)), FadeOut(ball), run_time=run_time * 0.4)
            colour[place] = new

        nb = {i: [b if a == i else a for a, b in edges if i in (a, b)] for i in range(n)}
        first = max(range(n), key=lambda i: len(nb[i]))
        copied = caption("the winner's brain is copied into the place it took", 30).to_edge(DOWN, buff=0.55)
        self.play(Transform(label, copied))
        take(first, nb[first][0], run_time=3.0, jitter=0.0)
        self.wait(5.0)                                    # the loser's brain is gone. That is the selection
        changed = caption("every copy is changed a little: a mutation", 30).to_edge(DOWN, buff=0.55)
        self.play(Transform(label, changed))
        take(first, nb[first][1], run_time=3.0, jitter=0.07)
        self.wait(4.0)
        # many takings: one line of colour spreads, and drifts as it goes
        spread = caption("brains that win spread; the others disappear", 30).to_edge(DOWN, buff=0.55)
        self.play(Transform(label, spread))
        held = {first, nb[first][0], nb[first][1]}
        for _ in range(11):
            edge = [(a, b) for a in held for b in nb[a] if b not in held]
            if not edge:
                break
            a, b = edge[rng.integers(len(edge))]
            take(a, b, run_time=1.15)
            held.add(b)
        self.wait(3.2)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=2.0)
        self.wait(1.0)


class P6Speed(Scene):
    """35 s. News spreads one link in one step: a wave from one agent, ring after ring."""

    def construct(self):
        world = living_world(self, centre=(0, -0.15, 0), size=2.7, speed=0.07)
        n, edges = len(world.P), world.edges
        world.fade.set_value(0.0)
        self.play(world.fade.animate.set_value(1.0), run_time=2.5)
        g = nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(edges)
        source = world.start
        dist = nx.single_source_shortest_path_length(g, source)
        label = Text("step 0", font=MONO, font_size=30, color=GOLD).to_edge(DOWN, buff=0.6)
        dim = ManimColor("#2f6b4a")
        world.colours = [dim] * n
        world.line_colours = [dim] * len(edges)
        world.colours[source] = GOLD
        world.swell[source] = 3.0
        self.play(FadeIn(label))
        self.wait(6.0)                                    # an agent can only see, and only reach, its neighbours
        for step in range(1, max(dist.values()) + 1):
            for i, d in dist.items():
                if d == step:
                    world.colours[i] = GOLD
                    world.swell[i] = 1.9
            # a link is lit once the news has passed along it
            for k, (a, b) in enumerate(edges):
                if dist.get(a, 99) <= step and dist.get(b, 99) <= step:
                    world.line_colours[k] = GOLD
            new = Text(f"step {step}", font=MONO, font_size=30, color=GOLD).move_to(label)
            self.play(Transform(label, new), run_time=0.4)
            self.wait(1.5)
        limit = caption("one link in one step, and no faster", 32).to_edge(UP, buff=0.45).set_color(INK)
        self.play(FadeIn(limit, shift=UP * 0.1))
        used = 2.5 + 1.0 + 6.0 + 1.9 * max(dist.values()) + 1.0
        self.wait(max(2.0, 32.0 - used))
        self.play(FadeOut(label), FadeOut(limit), world.fade.animate.set_value(0.0), run_time=2.0)
        self.wait(1.0)


class P7Plan(Scene):
    """30 s. What comes: the world written line by line, and then one line changed."""

    def construct(self):
        world = living_world(self, centre=(4.2, 0, 0), size=2.1)
        world.fade.set_value(0.0)
        self.play(world.fade.animate.set_value(1.0), run_time=2.5)
        lines = [words("A closed world.", 32), words("A space built by those who live in it.", 32),
                 words("Brains under pressure.", 32)]
        VGroup(*lines).arrange(DOWN, aligned_edge=LEFT, buff=0.4).to_edge(LEFT, buff=0.7).shift(UP * 0.6)
        for line in lines:
            self.play(FadeIn(line, shift=UP * 0.15), run_time=1.2)
            self.wait(1.3)
        self.wait(3.0)
        plan = words("We will write it line by line.", 30, SOFT).next_to(lines[-1], DOWN, aligned_edge=LEFT, buff=0.8)
        self.play(FadeIn(plan, shift=UP * 0.15))
        self.wait(5.0)
        twist = words("Then we change one line.", 30, WARN).next_to(plan, DOWN, aligned_edge=LEFT, buff=0.3)
        self.play(FadeIn(twist, shift=UP * 0.15))
        # the world loses its colour, as a hint of what is to come
        world.colours = [WARN] * len(world.P)
        world.line_colours = [WARN] * len(world.edges)
        self.wait(7.5)
        self.play(*[FadeOut(m) for m in lines + [plan, twist]], world.fade.animate.set_value(0.0), run_time=2.5)
        self.wait(1.0)

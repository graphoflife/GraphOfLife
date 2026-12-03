"""A pilot of the video's look: the first half minute of the first chapter. A pile of tokens, agents in a ring,
a few links redrawn, the tokens shared out, and the ring let go into a world that turns.
    .venv/bin/python -m manim render -qm research/video/pilot.py Pilot"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Create, FadeIn, FadeOut, LaggedStart, Scene, ShowIncreasingSubsets, Text,
                   Transform, ValueTracker, VGroup, Write, linear, smooth)
from style import ACCENT, GOLD, INK, MONO, SOFT, World, caption, code_panel, in_space, light, on_ring, ring, title

AGENTS, TOKENS = 60, 600

SOURCE = '''TOKENS = 600
AGENTS = 60

# every agent is linked to its nearest few
links = {(u, (u + d) % AGENTS)
         for u in range(AGENTS) for d in (1, 2)}

# a fifth of the links are redrawn at random
links = {redraw(link) if random() < 0.2 else link
         for link in links}

# the tokens are shared out, one at a time
tokens = [0] * AGENTS
for _ in range(TOKENS):
    tokens[randrange(AGENTS)] += 1'''


class Pilot(Scene):
    def construct(self):
        head = title("Graph of Life")
        sub = caption("an artificial life algorithm, built step by step").next_to(head, DOWN, buff=0.3)
        self.play(Write(head), run_time=1.6)
        self.play(FadeIn(sub, shift=UP * 0.2))
        self.wait(0.8)
        self.play(FadeOut(sub), head.animate.scale(0.5).to_corner(UP + LEFT, buff=0.4))

        panel = code_panel(SOURCE).to_edge(LEFT, buff=0.45).shift(DOWN * 0.3)
        lines = panel.code_lines
        self.play(FadeIn(panel.background))

        def type_in(first, last, run_time):
            self.play(LaggedStart(*[ShowIncreasingSubsets(lines[i], rate_func=linear) for i in range(first, last + 1)
                                    if len(lines[i])], lag_ratio=0.9), run_time=run_time)

        rng = np.random.default_rng(4)
        plain, redrawn = ring(AGENTS)
        world = World(on_ring(AGENTS), plain, tokens=np.ones(AGENTS), centre=(3.4, -0.2, 0), size=2.5)
        world.group.clear_updaters()

        # ---- the agents ----
        type_in(0, 1, 1.6)
        self.play(LaggedStart(*[FadeIn(d, scale=0.3) for d in world.dots], lag_ratio=0.03), run_time=1.6)

        # ---- the ring ----
        type_in(3, 5, 2.6)
        box = light(VGroup(lines[4], lines[5]))
        self.play(Create(box), LaggedStart(*[Create(l) for l in world.lines], lag_ratio=0.01), run_time=2.2)
        self.wait(0.4)

        # ---- the shortcuts ----
        type_in(7, 9, 2.6)
        points, _, _ = world.project()
        moves = []
        for line, (a, b), (c, d) in zip(world.lines, plain, redrawn):
            if (a, b) != (c, d):
                target = line.copy().put_start_and_end_on(points[c], points[d]).set_color(GOLD).set_stroke(width=2.2)
                moves.append(Transform(line, target))
        self.play(Transform(box, light(VGroup(lines[8], lines[9]))), LaggedStart(*moves, lag_ratio=0.08), run_time=2.6)
        world.edges = redrawn
        self.wait(0.4)

        # ---- the tokens ----
        type_in(11, 14, 3.0)
        self.play(Transform(box, light(VGroup(lines[13], lines[14]))))
        counter = Text("0 tokens", font=MONO, font_size=26, color=ACCENT).move_to([3.4, 3.1, 0])
        self.add(counter)
        tokens = np.zeros(AGENTS)
        world.tokens = tokens + 1e-9
        steps = 24
        for k in range(steps):
            for _ in range(TOKENS // steps):
                tokens[rng.integers(AGENTS)] += 1
            world.tokens = tokens.copy()
            grown = [d.animate.set_width(2 * world.radius(i)) for i, d in enumerate(world.dots)]
            new = Text(f"{int(tokens.sum())} tokens", font=MONO, font_size=26, color=ACCENT).move_to(counter)
            self.play(*grown, Transform(counter, new), run_time=0.11, rate_func=linear)
        self.wait(0.5)

        # ---- the ring let go: a world in three dimensions, turning ----
        self.play(FadeOut(box), world.lines.animate.set_color(ACCENT).set_stroke(width=1.5))
        start, end = world.P.copy(), in_space(AGENTS, redrawn)
        t = ValueTracker(0.0)

        def move(_):
            world.P = start + (end - start) * smooth(t.get_value())
            world.place()
        # The group itself has to be on the stage for its updater to run.
        self.add(world.group)
        world.group.add_updater(move)
        note = caption("the network is the only space there is").move_to([3.4, -3.45, 0])
        self.play(t.animate.set_value(1.0), world.yaw.animate.set_value(0.9), run_time=3.2, rate_func=linear)
        self.play(FadeIn(note, shift=UP * 0.15), world.yaw.animate.set_value(2.6), run_time=6.0, rate_func=linear)
        self.wait(0.3)

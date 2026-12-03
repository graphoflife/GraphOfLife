"""Act 1 of the video, "The dream": other people's algorithms, each running for a quarter of a minute beside its
name, its rule in one sentence and the space it lives in. The algorithms themselves are others.py.

    .venv/bin/python -m manim render -qm research/video/act1.py A1Life     (A1Ant, A1Spots, A1Flock,
                                                                             A1Particles, A1Lenia)
"""
import os
import sys
import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, FadeIn, FadeOut, ImageMobject, Scene, SurroundingRectangle, Text, VGroup,
                   Write)
from manim.constants import RESAMPLING_ALGORITHMS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import others                                                # noqa: E402
from style import ACCENT, GOLD, INK, MONO, PALETTE, SERIF, SOFT, STAGE, ramp      # noqa: E402

DARK = np.array(STAGE.to_rgb())
HUES = np.array([c.to_rgb() for c in PALETTE])


def picture(rgb):
    """Red, green and blue between 0 and 1 as the bytes a picture is made of."""
    return np.dstack([np.uint8(255 * np.clip(rgb, 0, 1)), np.full(rgb.shape[:2], 255, dtype=np.uint8)])


def glow(values, name="ice", gamma=1.0):
    return picture(ramp(values, name, gamma))


class Card(Scene):
    """One algorithm: the picture on the left, what it is on the right."""
    name = by = rule = space = ""
    seconds = 15.0

    def pictures(self):
        """A function that takes the frame number and returns the next picture (an array of colours)."""
        raise NotImplementedError

    def construct(self):
        draw = self.pictures()
        screen = ImageMobject(draw(0))
        screen.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        screen.height = 6.2
        screen.to_edge(LEFT, buff=0.6)
        words = VGroup(Text(self.name, font=SERIF, font_size=40, color=INK),
                       Text(self.by, font=SERIF, font_size=24, color=SOFT),
                       *[Text(line, font=SERIF, font_size=24, color=INK) for line in self.rule.split("\n")],
                       Text(self.space, font=MONO, font_size=20, color=ACCENT))
        words.arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        words[2].shift(0.25 * DOWN)
        words[3:].shift(0.25 * DOWN)
        words[-1].shift(0.3 * DOWN)
        words.next_to(screen, RIGHT, buff=0.6).align_to(screen, UP).shift(0.4 * DOWN)
        clock, frame = [0.0], [0]

        def advance(image, dt):                             # thirty pictures a second, whatever the video's rate
            clock[0] += dt
            while frame[0] < int(30 * clock[0]):
                frame[0] += 1
                image.pixel_array = draw(frame[0])

        edge = SurroundingRectangle(screen, color=SOFT, buff=0.04, stroke_width=1, stroke_opacity=0.5)
        self.play(FadeIn(screen), FadeIn(edge), run_time=1.0)
        screen.add_updater(advance)
        self.play(Write(words[0]), FadeIn(words[1]), run_time=1.5)
        self.wait(1.5)
        self.play(FadeIn(words[2:-1], lag_ratio=0.3), run_time=2.0)
        self.wait(self.seconds - 9.5)
        self.play(FadeIn(words[-1]), run_time=1.0)
        self.wait(2.5)
        screen.remove_updater(advance)
        self.play(FadeOut(screen), FadeOut(edge), FadeOut(words), run_time=1.0)


class A1Life(Card):
    name, by = "The Game of Life", "John Conway, 1970"
    rule = "A dead cell with three live\nneighbours is born. A live cell\nwith two or three stays alive."
    space = "lives on: a square grid"

    def pictures(self):
        cells = others.life(height=54, width=54, at=(3, 3))
        first = next(cells)
        state = {"now": first, "age": first.astype(float)}

        def draw(frame):
            if frame and frame % 3 == 0:                    # ten steps a second
                state["now"] = next(cells)
                state["age"] = (state["age"] + 1) * state["now"]
            # a newborn cell is bright; one that has lived long fades to a deep blue
            return glow(np.where(state["now"] == 1, 1 / (1 + state["age"] / 6) * 0.65 + 0.35, 0), "ice")
        return draw


class A1Ant(Card):
    name, by = "Langton's ant", "Chris Langton, 1986"
    rule = "On a white cell turn right, on a\nblack cell turn left. Flip the\ncell, and step forward."
    space = "lives on: a square grid"
    seconds = 18.0

    def pictures(self):
        walk = others.ant(size=120, start=(42, 78))
        state = {"now": next(walk), "steps": 0, "last": np.zeros((120, 120))}

        def draw(frame):
            # slowly at first, then fast through the mess, then slower again to watch the road being built
            pace = 14 if state["steps"] > 10_300 else min(1 + frame * frame // 400, 60)
            for _ in range(pace):
                state["now"] = next(walk, state["now"])
            state["steps"] += pace
            grid, (y, x) = state["now"]
            state["last"] = np.where(grid == 1, np.where(state["last"] == 0, state["steps"], state["last"]), 0)
            # a black cell is coloured by how long it has been black: the newest are brightest
            newness = np.where(grid == 1, 0.35 + 0.65 * np.exp(-(state["steps"] - state["last"]) / 2500), 0)
            shown = glow(newness, "ember")
            shown[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2, :3] = np.uint8(255 * np.array(GOLD.to_rgb()))
            return shown
        return draw


class A1Spots(Card):
    name, by = "Reaction and diffusion", "Gray and Scott, after Alan Turing (1952)"
    rule = "Two substances spread out,\nand one of them feeds\non the other."
    space = "lives on: a square grid"

    def pictures(self):
        field = others.spots()
        state = {"now": next(field)}

        def draw(frame):
            for _ in range(8):
                state["now"] = next(field)
            return glow(state["now"] / 0.35, "aurora")
        return draw


def trails(points, size=200, fade=0.86):
    """Points on the unit square as dots that leave a fading trail: `points()` gives places and a colour each."""
    canvas = np.zeros((size, size, 3))

    def draw(frame):
        nonlocal canvas
        place, colour = points()
        canvas *= fade
        at = np.minimum((place * size).astype(int), size - 1)
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):                 # each point two cells wide
            canvas[np.minimum(at[:, 1] + dy, size - 1), np.minimum(at[:, 0] + dx, size - 1)] = colour
        return picture(DARK + canvas * (1 - DARK))
    return draw


class A1Flock(Card):
    name, by = "Boids", "Craig Reynolds, 1987"
    rule = "Keep apart. Fly the way your\nneighbours fly. Stay close\nto them."
    space = "lives in: a plane, given"

    def pictures(self):
        birds = others.flock()

        def points():
            place, heading = next(birds)
            # a bird's colour is the way it flies, so a flock is of one colour
            turn = (np.arctan2(heading[:, 1], heading[:, 0]) / (2 * np.pi)) % 1 * len(HUES)
            low, part = turn.astype(int) % len(HUES), (turn % 1)[:, None]
            return place, HUES[low] * (1 - part) + HUES[(low + 1) % len(HUES)] * part
        return trails(points)


class A1Particles(Card):
    name, by = "Particle Life", "Jeffrey Ventrella's Clusters"
    rule = "Every kind of particle pulls or\npushes every other kind,\neach pair by its own number."
    space = "lives in: a plane, given"

    def pictures(self):
        swarm = others.particles()

        def points():
            place, kind = next(swarm)
            return place, HUES[kind]
        return trails(points, fade=0.6)


class A1Lenia(Card):
    name, by = "Lenia", "Bert Chan, 2018"
    rule = "The Game of Life made smooth:\na cell reads a round ring of cells\nabout it, and grows or fades a little."
    space = "lives on: a fine square grid"

    def pictures(self):
        world = others.lenia(size=96, at=(8, 8))
        state = {"now": next(world)}

        def draw(frame):
            if frame % 2 == 0:
                state["now"] = next(world)
            return glow(state["now"], "ember", gamma=0.6)
        return draw

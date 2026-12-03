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
from style import ACCENT, GOLD, INK, MONO, SERIF, SOFT, STAGE, WARN      # noqa: E402

DARK, LIGHT = np.array(STAGE.to_rgb()), np.array(ACCENT.to_rgb())
HUES = np.array([c.to_rgb() for c in (ACCENT, GOLD, WARN, INK, SOFT)])


def glow(values):
    """Numbers between 0 and 1 as the theme's green on its black."""
    v = np.clip(values, 0, 1)[..., None]
    rgb = DARK * (1 - v) + LIGHT * v
    return np.dstack([np.uint8(255 * rgb), np.full(values.shape, 255, dtype=np.uint8)])


def tinted(rgb):
    return np.dstack([np.uint8(255 * np.clip(rgb, 0, 1)), np.full(rgb.shape[:2], 255, dtype=np.uint8)])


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
        state = {"now": next(cells)}

        def draw(frame):
            if frame and frame % 3 == 0:                    # ten steps a second
                state["now"] = next(cells)
            return glow(state["now"].astype(float))
        return draw


class A1Ant(Card):
    name, by = "Langton's ant", "Chris Langton, 1986"
    rule = "On a white cell turn right, on a\nblack cell turn left. Flip the\ncell, and step forward."
    space = "lives on: a square grid"
    seconds = 18.0

    def pictures(self):
        walk = others.ant(size=100)
        state = {"now": next(walk)}

        def draw(frame):
            for _ in range(min(1 + frame * frame // 900, 40)):          # slowly at first, then fast
                state["now"] = next(walk, state["now"])
            grid, (y, x) = state["now"]
            picture = glow(0.75 * grid.astype(float))
            picture[y, x, :3] = np.uint8(255 * np.array(GOLD.to_rgb()))
            return picture
        return draw


class A1Spots(Card):
    name, by = "Reaction and diffusion", "Gray and Scott; the idea is Alan Turing's, 1952"
    rule = "Two substances spread out,\nand one of them feeds\non the other."
    space = "lives on: a square grid"

    def pictures(self):
        field = others.spots()
        state = {"now": next(field)}

        def draw(frame):
            for _ in range(14):
                state["now"] = next(field)
            return glow(state["now"] / 0.35)
        return draw


def trails(points, size=240, fade=0.86):
    """Points on the unit square as dots that leave a fading trail: `points()` gives places and a colour each."""
    canvas = np.zeros((size, size, 3))

    def draw(frame):
        nonlocal canvas
        place, colour = points()
        canvas *= fade
        at = np.minimum((place * size).astype(int), size - 1)
        canvas[at[:, 1], at[:, 0]] = colour
        return tinted(DARK + canvas * (1 - DARK))
    return draw


class A1Flock(Card):
    name, by = "Boids", "Craig Reynolds, 1987"
    rule = "Keep apart. Fly the way your\nneighbours fly. Stay close\nto them."
    space = "lives in: a plane, given"

    def pictures(self):
        birds = others.flock()
        return trails(lambda: (next(birds)[0], LIGHT))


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
        world = others.lenia(size=140, at=(10, 10))
        state = {"now": next(world)}

        def draw(frame):
            if frame % 2 == 0:
                state["now"] = next(world)
            return glow(state["now"])
        return draw

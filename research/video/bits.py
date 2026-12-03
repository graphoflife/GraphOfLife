"""Small parts the manim scenes share: a scene that keeps the script's time, lines of text, a picture that runs,
and a little network whose agents can have children, lose links, send tokens and change colour."""
import os
import sys
import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Dot, FadeIn, FadeOut, ImageMobject, Line, Rectangle, Scene, Text, VGroup)
from manim.constants import RESAMPLING_ALGORITHMS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import script                                                # noqa: E402
from style import ACCENT, GOLD, INK, MONO, SERIF, SOFT, STAGE, ramp      # noqa: E402

DARK = np.array(STAGE.to_rgb())


class Beats(Scene):
    """A scene whose length is its beats in script.py. `act` plays and counts the seconds; `rest(k)` waits until
    beat k is over."""
    name = None

    def setup(self):
        self.beats = script.beats(self.name or type(self).__name__)
        self.used = 0.0

    def act(self, *animations, run_time=1.0, **more):
        self.play(*animations, run_time=run_time, **more)
        self.used += run_time

    def rest(self, k):
        over = sum(beat[0] for beat in self.beats[:k + 1])
        if over - self.used < -0.02:
            raise ValueError(f"{type(self).__name__}: beat {k} is {self.used - over:.1f} s too full")
        if over - self.used > 0.01:
            self.wait(over - self.used)
        self.used = over

    def close(self, *things, run_time=0.8):
        """Fade everything out in the scene's last moments (call it in place of the last rest)."""
        over = sum(beat[0] for beat in self.beats)
        if over - self.used - run_time > 0.01:
            self.wait(over - self.used - run_time)
        self.play(*[FadeOut(thing) for thing in (things or self.mobjects)], run_time=run_time)


def lines(*texts, size=30, colour=INK, font=SERIF, gap=0.22):
    """Lines of text below each other, flush left. A line may be (text, colour) or (text, colour, size)."""
    out = VGroup()
    for line in texts:
        line = (line,) if isinstance(line, str) else line
        if not line[0]:                                      # an empty line: a little room
            out.add(Rectangle(width=0.1, height=0.12, stroke_width=0, fill_opacity=0))
            continue
        out.add(Text(line[0], font=font, font_size=line[2] if len(line) > 2 else size,
                     color=line[1] if len(line) > 1 else colour))
    return out.arrange(DOWN, aligned_edge=LEFT, buff=gap)


def picture(rgb):
    return np.dstack([np.uint8(255 * np.clip(rgb, 0, 1)), np.full(rgb.shape[:2], 255, dtype=np.uint8)])


def glow(values, name="ice", gamma=1.0):
    return picture(ramp(values, name, gamma))


def running(draw, height):
    """A picture that draws itself anew thirty times a second: `draw(frame)` gives its colours."""
    image = ImageMobject(draw(0))
    image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    image.height = height
    clock, frame = [0.0], [0]

    def advance(mob, dt):
        clock[0] += dt
        while frame[0] < int(30 * clock[0]):
            frame[0] += 1
            mob.pixel_array = draw(frame[0])
    image.add_updater(advance)
    return image


class Mini:
    """A little network for explaining one rule: agents as dots as large as their tokens, links as lines."""

    def __init__(self, places, links, tokens=None, colours=None, centre=(4.0, 0.1), scale=0.9):
        self.centre, self.scale = np.array([*centre, 0.0]), scale
        self.at = {u: self.point(p) for u, p in places.items()}
        self.tokens = {u: (tokens or {}).get(u, 4) for u in places}
        self.colour = {u: (colours or {}).get(u, ACCENT) for u in places}
        self.dots = {u: Dot(self.at[u], radius=self.radius(self.tokens[u]), color=self.colour[u]) for u in places}
        self.lines = {}
        for u, v in links:
            self.lines[frozenset((u, v))] = self.line(u, v)
        self.group = VGroup(*self.lines.values(), *self.dots.values())

    def point(self, p):
        return self.centre + self.scale * np.array([p[0], p[1], 0.0])

    @staticmethod
    def radius(tokens):
        return 0.06 + 0.035 * np.sqrt(max(tokens, 0))

    def line(self, u, v, colour=SOFT):
        return Line(self.at[u], self.at[v], color=colour, stroke_width=2.2).set_stroke(opacity=0.7).set_z_index(-1)

    def appear(self):
        return [FadeIn(self.group)]

    def child(self, name, parent, place, joins, tokens=2, colour=None):
        """A child of `parent` at `place`, joined to `joins`: returns the animations."""
        self.at[name] = self.point(place)
        self.tokens[name], self.colour[name] = tokens, colour or self.colour[parent]
        dot = Dot(self.at[parent], radius=self.radius(tokens), color=self.colour[name])
        self.dots[name] = dot
        self.group.add(dot)
        moves = [dot.animate.move_to(self.at[name])]
        for v in joins:
            line = self.line(name, v, GOLD)
            self.lines[frozenset((name, v))] = line
            self.group.add(line)
            moves.append(FadeIn(line))
        return moves

    def cut(self, u, v):
        line = self.lines.pop(frozenset((u, v)))
        self.group.remove(line)
        return [FadeOut(line)]

    def hold(self, u, tokens):
        """The agent now holds this many tokens: its dot changes size."""
        self.tokens[u] = tokens
        return [self.dots[u].animate.scale_to_fit_width(2 * self.radius(tokens))]

    def paint(self, u, colour):
        self.colour[u] = colour
        return [self.dots[u].animate.set_color(colour)]

    def send(self, u, v, count=3, colour=GOLD):
        """Tokens fly from u to v: returns the small dots and their animations (fade the dots out afterwards)."""
        flyers = VGroup(*[Dot(self.at[u], radius=0.045, color=colour) for _ in range(count)])
        moves = [flyer.animate(rate_func=lambda t, k=k: np.clip(1.25 * t - 0.25 * k / max(count - 1, 1), 0, 1))
                 .move_to(self.at[v]) for k, flyer in enumerate(flyers)]
        return flyers, moves


def label(words, size=22, colour=SOFT, font=MONO):
    return Text(words, font=font, font_size=size, color=colour)


RING = {i: (1.9 * np.cos(2 * np.pi * i / 10 + 0.3), 1.9 * np.sin(2 * np.pi * i / 10 + 0.3)) for i in range(10)}
RING_LINKS = [(i, (i + 1) % 10) for i in range(10)]
TOWN = {0: (-1.7, 0.9), 1: (-0.6, 1.6), 2: (0.7, 1.4), 3: (1.8, 0.6), 4: (1.3, -0.7), 5: (0.1, -0.2), 6: (-1.0, 0.1),
        7: (-1.6, -1.1), 8: (-0.2, -1.6), 9: (1.0, -1.8)}
TOWN_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 0), (6, 7), (7, 8), (8, 5), (8, 9), (9, 4), (1, 6),
              (2, 5)]

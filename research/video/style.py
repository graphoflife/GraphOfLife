"""The look of the video, in one place: its colours (a blue night with violet, pink, gold and mint), the fonts,
and the few moving parts every scene uses. A code panel whose lines are typed in and lit up, and a network that can stand as a ring
or as a world in three dimensions, turning.   Used by the scenes beside it (manim, in the project's .venv)."""
import numpy as np
import networkx as nx
from manim import (BLACK, DOWN, LEFT, RIGHT, UP, Code, Dot, Line, ManimColor, Rectangle, SurroundingRectangle, Text,
                   ValueTracker, VGroup, config)

import palette

STAGE, PANEL, INK, SOFT, ACCENT, BLUE, VIOLET, PINK, MINT, WARN, GOLD = (
    ManimColor(getattr(palette, name)) for name in ("STAGE", "PANEL", "INK", "SOFT", "ACCENT", "BLUE", "VIOLET",
                                                    "PINK", "MINT", "WARN", "GOLD"))
PALETTE = [ACCENT, VIOLET, PINK, GOLD, MINT, BLUE]
RAMPS, MONO, SERIF = palette.RAMPS, palette.MONO, palette.SERIF

config.background_color = STAGE


def ramp(values, name="ice", gamma=1.0):
    """Numbers between 0 and 1 as colours along one of the RAMPS: an array of red, green, blue between 0 and 1."""
    stops = np.array([ManimColor(c).to_rgb() for c in RAMPS[name]])
    at = np.clip(values, 0, 1) ** gamma * (len(stops) - 1)
    low = np.minimum(at.astype(int), len(stops) - 2)
    part = (at - low)[..., None]
    return stops[low] * (1 - part) + stops[low + 1] * part


def title(words, size=54):
    return Text(words, font=SERIF, font_size=size, color=INK)


def caption(words, size=26):
    return Text(words, font=SERIF, font_size=size, color=SOFT)


def code_panel(source, width=6.2):
    """A piece of the script as it will be typed: the lines are `panel.code_lines`."""
    panel = Code(code_string=source, language="python", formatter_style="monokai", background="rectangle",
                 add_line_numbers=False,
                 background_config={"fill_color": PANEL, "stroke_color": ACCENT, "stroke_width": 1, "stroke_opacity": 0.5,
                                    "buff": 0.25, "corner_radius": 0.08},
                 paragraph_config={"font": MONO, "font_size": 22, "line_spacing": 0.9})
    if panel.width > width:
        panel.scale_to_fit_width(width)
    return panel


def light(line, colour=ACCENT):
    """A frame round one line of code, for the moment the picture shows what it does."""
    return SurroundingRectangle(line, color=colour, buff=0.06, stroke_width=2, corner_radius=0.05)


class World:
    """Agents and links drawn from positions in three dimensions, seen from in front and turned about the upright
    axis by `yaw`. Nearer agents are larger and brighter, as in the app's Explanation."""

    def __init__(self, positions, edges, tokens=None, centre=(3.3, 0.0, 0.0), size=2.6, depth=3.4):
        self.P = np.array(positions, dtype=float)           # n x 3, about the origin, reach about 1
        self.edges = [tuple(e) for e in edges]
        self.tokens = np.array(tokens if tokens is not None else np.ones(len(self.P)), dtype=float)
        self.centre, self.size, self.depth = np.array(centre, dtype=float), size, depth
        self.yaw = ValueTracker(0.0)
        self.fade = ValueTracker(1.0)                       # the whole world's opacity, for fading it in and out
        self.colours = [ACCENT] * len(self.P)
        self.line_colours = [ACCENT] * len(self.edges)
        self.swell = np.ones(len(self.P))                   # each agent's size, times this
        self.dots = VGroup(*[Dot(radius=0.05, color=ACCENT) for _ in self.P])
        self.lines = VGroup(*[Line(LEFT * 0.01, RIGHT * 0.01, color=ACCENT, stroke_width=1.5) for _ in self.edges])
        self.group = VGroup(self.lines, self.dots)
        self.place()
        self.group.add_updater(lambda _: self.place())

    def radius(self, i):
        # smaller in a larger world, so that three hundred agents do not run into one blot
        few = min(1.0, (60.0 / len(self.P)) ** 0.35)
        return few * (0.03 + 0.085 * np.sqrt(max(0.0, self.tokens[i]) / max(1.0, self.tokens.max())))

    def project(self):
        yaw = self.yaw.get_value()
        x = self.P[:, 0] * np.cos(yaw) - self.P[:, 2] * np.sin(yaw)
        z = self.P[:, 0] * np.sin(yaw) + self.P[:, 2] * np.cos(yaw)        # towards the eye is positive
        grow = self.depth / (self.depth - z)
        points = np.stack([self.centre[0] + x * grow * self.size, self.centre[1] + self.P[:, 1] * grow * self.size,
                           np.zeros(len(x))], axis=1)
        return points, grow, z

    def place(self):
        points, grow, z = self.project()
        front = np.clip((z + 1) / 2, 0, 1)
        fade = self.fade.get_value()
        for i, dot in enumerate(self.dots):
            dot.set_width(max(0.02, 2 * self.radius(i) * grow[i] * self.swell[i])).move_to(points[i])
            dot.set_fill(self.colours[i], opacity=fade * (0.45 + 0.55 * front[i]))
        for k, ((a, b), line) in enumerate(zip(self.edges, self.lines)):
            line.put_start_and_end_on(points[a], points[b] + np.array([1e-6, 0, 0]))
            line.set_stroke(self.line_colours[k], opacity=fade * (0.18 + 0.4 * (front[a] + front[b]) / 2))

    def spin(self, speed=0.12):
        """Turn without end, `speed` radians a second. The tracker has to be added to the scene."""
        self.yaw.add_updater(lambda m, dt: m.increment_value(speed * dt))
        return self.yaw


def ring(n, neighbours=4, shortcuts=0.2, seed=1):
    """The starting network: a ring in which each agent is linked to its nearest few, and a share of the links
    redrawn at random. Returns the plain ring's links and the links after the redrawing."""
    rng = np.random.default_rng(seed)
    plain = [(i, (i + d) % n) for i in range(n) for d in range(1, neighbours // 2 + 1)]
    redrawn = []
    for a, b in plain:
        if rng.random() < shortcuts:
            b = int(rng.integers(n))
            while b == a:
                b = int(rng.integers(n))
        redrawn.append((a, b))
    return plain, redrawn


def on_ring(n):
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([np.cos(angle), np.sin(angle), np.zeros(n)], axis=1)


def in_space(n, edges, seed=3):
    """Where the agents stand in three dimensions, scaled to reach about 1 from the middle. Two agents are put as
    far apart as the links between them are many (Kamada and Kawai's layout), so that the picture is the world's
    own geometry and not an artist's: what is near in the network is near on the screen."""
    g = nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(edges)
    start = nx.spring_layout(g, dim=3, seed=seed, iterations=50)
    pos = nx.kamada_kawai_layout(g, dim=3, pos=start) if nx.is_connected(g) else nx.spring_layout(g, dim=3, seed=seed, iterations=300)
    P = np.array([pos[i] for i in range(n)])
    P -= P.mean(axis=0)
    return P / np.abs(P).max()


def recorded_world(step="repro.observe", which=0):
    """A stage of the run the app's Explanation shows (the real engine, about 110 agents): its links as pairs of
    indices, and each agent's tokens."""
    import json, os
    here = os.path.dirname(os.path.abspath(__file__))
    run = json.load(open(os.path.join(here, "..", "..", "web", "data", "explain-run.json")))
    stage = [s for s in run["stages"] if s["step"] == step][which]
    at = {u: i for i, u in enumerate(stage["ids"])}
    edges = [(at[a], at[b]) for a, b in stage["edges"] if a in at and b in at]
    return len(stage["ids"]), edges, stage["tokens"]


def kept_world(name="B1-30000-d6955f-s3026-3000"):
    """A ball of agents cut out of a world the lab kept (research/video/make_world.py): how many, their links as
    pairs of indices, their tokens, and the agent the ball was grown from."""
    import json, os
    here = os.path.dirname(os.path.abspath(__file__))
    data = json.load(open(os.path.join(here, "data", name + ".json")))
    return len(data["tokens"]), [tuple(e) for e in data["edges"]], data["tokens"], data["start"]

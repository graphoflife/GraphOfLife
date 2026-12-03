"""Frames painted with cairo and written straight into a video file: the painter of the run scenes, where a world
of thousands of agents changes in every frame (manim draws the scenes of words, code and diagrams).

A Movie hands out a frame to paint and writes it; `world` paints a film frame (or a moment between two) seen from
a slowly turning camera; `numbers`, `chart`, `rules` and `words` paint what stands beside it.
"""
import subprocess
import cairo
import numpy as np
import palette
from palette import rgb

W, H, FPS = 1280, 720, 30
DEPTH = 3.4                                  # how far the camera stands from a world of reach 1
MOST_LINES = 30_000                          # no picture needs more lines than this


class Movie:
    def __init__(self, path):
        self.surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        self.pipe = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r",
             str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", path],
            stdin=subprocess.PIPE)
        self.frames = 0

    def frame(self):
        c = cairo.Context(self.surface)
        c.set_source_rgb(*rgb(palette.STAGE))
        c.paint()
        return c

    def write(self):
        self.surface.flush()
        self.pipe.stdin.write(bytes(self.surface.get_data()))
        self.frames += 1

    def close(self):
        self.pipe.stdin.close()
        self.pipe.wait()
        return self.frames / FPS


def words(c, text, x, y, size=26, colour=palette.INK, font=palette.SERIF, alpha=1.0, anchor="left", bold=False):
    """One line of text; `anchor` says which point of it sits at (x, y): left, center or right, on the baseline."""
    c.select_font_face(font, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(size)
    wide = c.text_extents(text).x_advance
    c.move_to(x - {"left": 0, "center": wide / 2, "right": wide}[anchor], y)
    c.set_source_rgba(*rgb(colour), alpha)
    c.show_text(text)
    return wide


def kind_colours(kinds):
    """A brain's kind (three numbers between 0 and 1) as a colour: from cyan over blue and violet to pink, with a
    little gold; relatives have nearly the same colour."""
    hue = (0.48 + 0.52 * kinds[:, 0]) % 1.0
    rich = 0.45 + 0.5 * kinds[:, 1]
    i = np.floor(hue * 6).astype(int) % 6
    f = hue * 6 - np.floor(hue * 6)
    p, q, t = 1 - rich, 1 - rich * f, 1 - rich * (1 - f)
    one = np.ones_like(hue)
    table = np.array([[one, t, p], [q, one, p], [p, one, t], [p, q, one], [t, p, one], [one, p, q]])
    return table[i, :, np.arange(len(hue))]


def reach(frame):
    """How far a world reaches from its middle (most of it; a few stragglers may leave the picture)."""
    X = frame["place"] - frame["place"].mean(0)
    return max(float(np.percentile(np.linalg.norm(X, axis=1), 93)), 2.0)


def between(a, b, u):
    """The world a part u of the way from film frame a to the next one, b: agents in both move, a newcomer
    grows, one that left shrinks. Returns places, tokens, kinds, how present each agent is, and the links of both
    frames as rows of that list."""
    if b is None or u <= 0:
        n = len(a["ids"])
        return a["place"], a["tokens"].astype(float), a["kinds"], np.ones(n), a["links"], np.zeros((0, 2), int)
    ids = np.union1d(a["ids"], b["ids"])
    ia, ib = np.searchsorted(ids, a["ids"]), np.searchsorted(ids, b["ids"])
    n = len(ids)
    in_a, in_b = np.zeros(n, bool), np.zeros(n, bool)
    in_a[ia], in_b[ib] = True, True
    pa, pb = np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32)
    pa[ia], pb[ib] = a["place"], b["place"]
    pa[~in_a], pb[~in_b] = pb[~in_a], pa[~in_b]
    ta, tb = np.zeros(n), np.zeros(n)
    ta[ia], tb[ib] = a["tokens"], b["tokens"]
    kinds = np.zeros((n, 3), np.float32)
    kinds[ia] = a["kinds"]
    kinds[ib] = b["kinds"]
    present = np.where(in_a & in_b, 1.0, np.where(in_b, u, 1 - u))
    return (pa * (1 - u) + pb * u, np.where(in_a & in_b, ta * (1 - u) + tb * u, np.maximum(ta, tb)), kinds, present,
            ia[a["links"]] if len(a["links"]) else np.zeros((0, 2), int),
            ib[b["links"]] if len(b["links"]) else np.zeros((0, 2), int))


def world(c, a, b=None, u=0.0, centre=(430, 366), size=300, yaw=0.0, scale=None, alpha=1.0, lit=None, dot=1.0,
          window=(30, 84, 850, 656)):
    """Paint a film frame (or the moment a part u of the way to the next). `scale` is the world's reach (None:
    its own); `lit` may give some agents another colour (a dict of row -> colour text)."""
    place, tokens, kinds, present, links_a, links_b = between(a, b, u)
    X = (place - place.mean(0)) / (scale or reach(a))
    x = X[:, 0] * np.cos(yaw) + X[:, 2] * np.sin(yaw)
    depth = -X[:, 0] * np.sin(yaw) + X[:, 2] * np.cos(yaw)
    near = DEPTH / np.maximum(DEPTH - depth, 0.6)
    px, py = centre[0] + size * x * near, centre[1] - size * X[:, 1] * near
    n = len(px)
    c.save()
    c.rectangle(window[0], window[1], window[2] - window[0], window[3] - window[1])    # nothing outside it
    c.clip()
    c.set_line_width(0.8)
    for links, part in ((links_a, 1 - u if b is not None else 1.0), (links_b, u)):
        if len(links) and part > 0.02:
            if len(links) > MOST_LINES:                                   # a hairball: every k-th link shows it
                links = links[::int(np.ceil(len(links) / MOST_LINES))]
            thin = float(np.clip(0.9 * n / len(links), 0.07, 0.42))        # many links: each one fainter
            c.set_source_rgba(*rgb(palette.ACCENT), thin * part * alpha)
            for x1, y1, x2, y2 in zip(px[links[:, 0]].tolist(), py[links[:, 0]].tolist(),
                                      px[links[:, 1]].tolist(), py[links[:, 1]].tolist()):
                c.move_to(x1, y1)
                c.line_to(x2, y2)
            c.stroke()
    colours = kind_colours(kinds)
    shade = np.clip(0.5 + 0.5 * (depth + 1) / 2, 0.35, 1.0)
    radius = dot * (1.3 + 0.55 * np.sqrt(np.maximum(tokens, 0))) * near * np.sqrt(present)
    radius *= min(1.0, 9.0 / np.sqrt(n / 60 + 1) + 0.35)                    # a crowded world: smaller dots
    order = np.argsort(depth)
    tint = (colours * shade[:, None])[order].tolist()
    see = (alpha * (0.35 + 0.65 * present))[order].tolist()
    full = 2 * np.pi
    for i, x, y, r, (red, green, blue), a in zip(order.tolist(), px[order].tolist(), py[order].tolist(),
                                                 np.maximum(radius, 0.7)[order].tolist(), tint, see):
        if lit is not None and i in lit:
            c.set_source_rgba(*rgb(lit[i]), alpha)
        else:
            c.set_source_rgba(red, green, blue, a)
        c.arc(x, y, r, 0, full)
        c.fill()
    c.restore()
    return px, py


def numbers(c, rows, x=880, y=372, alpha=1.0):
    """The dashboard: rows of (label, value, colour of the value)."""
    for k, (label, value, colour) in enumerate(rows):
        words(c, label, x, y + 34 * k, 21, palette.SOFT, palette.MONO, alpha)
        words(c, value, x + 350, y + 34 * k, 21, colour, palette.MONO, alpha, anchor="right")


def chart(c, series, upto, box=(880, 560, 350, 110), colour=palette.ACCENT, log=False, top=None, label="",
          alpha=1.0, span=None):
    """A line of `series` (one number for each iteration) drawn as far as iteration `upto` (it may be between
    two); the whole run fits the box."""
    x0, y0, wide, high = box
    values = np.array(series, dtype=float)
    span = span or len(values) - 1
    if log:
        values = np.log10(np.maximum(values, 1))
    top = (np.log10(top) if log else top) if top else values.max() * 1.05
    low = values.min() if log else 0.0
    c.set_line_width(1)
    c.set_source_rgba(*rgb(palette.SOFT), 0.35 * alpha)
    c.move_to(x0, y0)
    c.line_to(x0, y0 + high)
    c.line_to(x0 + wide, y0 + high)
    c.stroke()
    last = int(np.floor(min(upto, len(values) - 1)))
    c.set_line_width(2)
    c.set_source_rgba(*rgb(colour), alpha)
    for t in range(last + 1):
        point = (x0 + wide * t / max(span, 1), y0 + high * (1 - (values[t] - low) / max(top - low, 1e-9)))
        c.line_to(*point) if t else c.move_to(*point)
    c.stroke()
    c.arc(*point, 3.5, 0, 2 * np.pi)
    c.fill()
    if label:
        words(c, label, x0, y0 - 10, 16, palette.SOFT, palette.MONO, alpha)


def rules(c, lines, new=None, x=880, y=96, alpha=1.0, fresh=1.0):
    """The card of the rules so far; the newest one (row `new`) is bright, and `fresh` fades it in."""
    words(c, "the rules so far", x, y, 16, palette.SOFT, palette.MONO, alpha)
    for k, line in enumerate(lines):
        is_new = k == new
        words(c, f"{k + 1}  {line}", x, y + 30 + 27 * k, 18, palette.GOLD if is_new else palette.INK, palette.MONO,
              alpha * (fresh if is_new else 0.85))


def caption(c, text, alpha=1.0, y=688, x=430, size=27, colour=palette.INK):
    if text and alpha > 0.01:
        words(c, text, x, y, size, colour, palette.SERIF, alpha, anchor="center")


def fade(t, start, end, ramp=0.6):
    """1 between start and end, rising and falling over `ramp` seconds at the two ends."""
    return float(np.clip(min((t - start) / ramp, (end - t) / ramp), 0, 1))

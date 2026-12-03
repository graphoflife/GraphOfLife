"""The run scenes of the video: a stage's world playing, with the rules so far, the dashboard and one curve beside
it. What plays when is script.py (RUNS and the scene's beats); the films are made by film.py, the numbers are the
counts life.py kept of the whole run (out/stages/<stage>-s1.json).

    .venv/bin/python research/video/runs.py R7 [more scenes]      writes out/scenes/R7.mp4
    .venv/bin/python research/video/runs.py R7 --still 31.5       one frame, at that second, as out/scenes/R7.png
"""
import json
import os
import sys
from collections import deque
import numpy as np
import cairo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import film                                  # noqa: E402
import palette                               # noqa: E402
import screen                                # noqa: E402
import script                                # noqa: E402

TURN = 0.2                                   # the camera's turning, in radians a second
ROWS = {"agents": ("agents", lambda c: f"{c['agents']:,}"), "links": ("links", lambda c: f"{c['links']:,}"),
        "most_links": ("most links of one", lambda c: f"{c['most_links']:,}"),
        "richest": ("richest agent holds", lambda c: f"{100 * c['richest']:.1f} %"),
        "brains": ("different brains", lambda c: f"{c['brains']:,}")}


def smooth_reach(frames):
    """Every frame's reach, following the world's size slowly, so that the camera does not jump."""
    out, now = [], screen.reach(frames[0])
    for frame in frames:
        now = 0.9 * now + 0.1 * screen.reach(frame)
        out.append(now)
    return out


def position(beats, plays, t):
    """Which beat second t falls in, how far through it, and the iteration playing then."""
    start = 0.0
    for k, beat in enumerate(beats):
        if t < start + beat[0] or k == len(beats) - 1:
            part = min((t - start) / beat[0], 1.0)
            return k, start, plays[k][0] + (plays[k][1] - plays[k][0]) * part
        start += beat[0]


def rings(frame, source):
    """How many links each agent is from the source (rows of the frame); -1 if it cannot be reached."""
    n = len(frame["ids"])
    near = [[] for _ in range(n)]
    for i, j in frame["links"]:
        near[i].append(j), near[j].append(i)
    far = np.full(n, -1)
    far[source] = 0
    queue = deque([source])
    while queue:
        i = queue.popleft()
        for j in near[i]:
            if far[j] < 0:
                far[j] = far[i] + 1
                queue.append(j)
    return far


def paint(c, name, t, frames, counts, reaches, extra):
    spec, beats = script.RUNS[name], script.beats(name)
    total = script.seconds(name)
    k, start, at = position(beats, spec["plays"], t)
    i = int(min(np.floor(at), len(frames) - 1))
    j = min(i + 1, len(frames) - 1)
    u = float(at - np.floor(at)) if (at < len(frames) - 1 and j > i) else 0.0
    scale = reaches[i] * (1 - u) + reaches[j] * u
    count = counts[int(min(round(at), len(counts) - 1))]
    act = next(scene[2] for scene in script.SCENES if scene[0] == name)
    heading = next(title for number, title in script.ACTS if number == act)
    if "portrait" in spec:
        far, order = extra["far"], extra["steps"]
        wave = max(0.0, (t - beats[0][0]) / extra["pace"])          # how many steps the news has travelled
        lit = {}
        if wave > 0:
            for row in np.flatnonzero((far >= 0) & (far <= wave)):
                lit[int(row)] = palette.INK if far[row] > wave - 1 else palette.GOLD
        screen.world(c, frames[i], centre=(640, 350), size=320, yaw=TURN * t, scale=scale, lit=lit or None, dot=1.15,
                     window=(0, 84, 1280, 610))
        if wave > 0:
            step = int(min(np.floor(wave), order[-1][0]))
            reached = next(count_ for s, count_ in order if s == step)
            screen.words(c, f"step {step}", 64, 130, 30, palette.GOLD, palette.MONO)
            screen.words(c, f"{reached:,} of {len(far):,} agents reached", 64, 166, 22, palette.SOFT, palette.MONO)
    else:
        screen.world(c, frames[i], frames[j], u, yaw=TURN * t, scale=scale, size=270)
        fresh = float(np.clip((t - 1.0) / 1.5, 0, 1))
        lines = script.RULES[:spec["rules"]]
        screen.words(c, "the rules so far", 880, 96, 16, palette.SOFT, palette.MONO)
        for row, line in enumerate(lines):
            new = row in spec["new"]
            screen.words(c, f"{row + 1}  {line}", 880, 126 + 27 * row, 18, palette.GOLD if new else palette.INK,
                         palette.MONO, fresh if new else 0.85)
        rows = [("iteration", f"{int(round(at)):,}", palette.INK)]
        rows += [(ROWS[key][0], ROWS[key][1](count), palette.PINK if key == "richest" else palette.INK)
                 for key in spec["rows"]]
        screen.numbers(c, rows, y=372)
        key, log, label = spec["chart"]
        last = max(play[1] for play in spec["plays"])
        screen.chart(c, [x[key] for x in counts[:last + 1]], min(at, last), log=log, label=label, span=last,
                     colour=palette.PINK if key in ("most_links", "richest") else palette.ACCENT)
    screen.words(c, heading, 48, 58, 30, palette.INK)
    screen.caption(c, beats[k][1] if "portrait" not in spec else beats[k][1], x=430 if "portrait" not in spec else 640,
                   alpha=screen.fade(t, start + 0.3, start + beats[k][0] - 0.2), y=690)
    dark = 1 - screen.fade(t, 0, total, 0.5)
    if dark > 0:
        c.set_source_rgba(*screen.rgb(palette.STAGE), dark)
        c.paint()


def prepare(name):
    spec = script.RUNS[name]
    frames = film.load(spec["film"])
    with open(os.path.join(HERE, "out", "stages", spec["film"] + ".json")) as f:
        counts = json.load(f)["counts"]
    extra = {}
    if "portrait" in spec:
        frames = [frames[spec["portrait"]]]
        frame = frames[0]
        rng = np.random.default_rng(1)
        best = None
        for source in rng.choice(len(frame["ids"]), 40, replace=False):       # start where the world is deep
            far = rings(frame, int(source))
            if best is None or far.max() < best[1].max():
                best = (int(source), far)
        far = best[1]
        beats = script.beats(name)
        extra = {"far": far, "steps": [(s, int(((far >= 0) & (far <= s)).sum())) for s in range(far.max() + 1)],
                 "pace": (script.seconds(name) - beats[0][0] - 6) / (far.max() + 1)}
        print("news from one agent reaches", extra["steps"])
    return frames, counts, smooth_reach(frames), extra


def render(name, still=None):
    frames, counts, reaches, extra = prepare(name)
    os.makedirs(os.path.join(HERE, "out", "scenes"), exist_ok=True)
    if still is not None:
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, screen.W, screen.H)
        c = cairo.Context(surface)
        c.set_source_rgb(*screen.rgb(palette.STAGE))
        c.paint()
        paint(c, name, still, frames, counts, reaches, extra)
        surface.write_to_png(os.path.join(HERE, "out", "scenes", f"{name}.png"))
        return
    movie = screen.Movie(os.path.join(HERE, "out", "scenes", f"{name}.mp4"))
    for n in range(int(script.seconds(name) * screen.FPS)):
        paint(movie.frame(), name, n / screen.FPS, frames, counts, reaches, extra)
        movie.write()
    print(name, movie.close(), "seconds")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--still" in args:
        render(args[0], float(args[args.index("--still") + 1]))
    else:
        for name in args:
            render(name)

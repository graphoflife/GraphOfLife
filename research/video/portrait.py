"""A still picture of a stage's world, to look at before a scene is made of it: the agents laid out in three
dimensions by their links, each as large as its tokens and in the colour of its brain's kind.

    .venv/bin/python research/video/portrait.py <stage> <seed> <iteration> [out.png]
reads research/video/out/stages/<stage>-s<seed>.json (made by life.py with that iteration among its pictures)
"""
import json
import os
import sys
import numpy as np
import networkx as nx
import cairo                                                 # with manim, in the project's .venv

HERE = os.path.dirname(os.path.abspath(__file__))
NIGHT, LINK = (0.020, 0.035, 0.090), (0.30, 0.79, 0.94)


def portrait(stage, seed, iteration, out):
    with open(os.path.join(HERE, "out", "stages", f"{stage}-s{seed}.json")) as f:
        picture = json.load(f)["pictures"][str(iteration)]
    g = nx.Graph()
    g.add_nodes_from(picture["agents"])
    g.add_edges_from(picture["links"])
    place = nx.spring_layout(g, dim=3, seed=1, iterations=150)
    P = np.array([place[u] for u in picture["agents"]])
    P -= P.mean(0)
    P /= np.percentile(np.linalg.norm(P, axis=1), 97)        # a few stragglers may leave the picture
    turn = np.radians(25)
    x = P[:, 0] * np.cos(turn) + P[:, 2] * np.sin(turn)
    depth = -P[:, 0] * np.sin(turn) + P[:, 2] * np.cos(turn)
    near = 3.4 / (3.4 - depth)                               # nearer agents are larger and brighter
    X, Y = x * near, P[:, 1] * near
    index = {u: i for i, u in enumerate(picture["agents"])}
    tokens = np.array(picture["tokens"], dtype=float)
    kinds = np.array(picture["kinds"])
    size = 1000
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
    c = cairo.Context(surface)
    c.set_source_rgb(*NIGHT)
    c.paint()
    c.translate(size / 2, size / 2)
    c.scale(size / 3.2, -size / 3.2)
    c.set_line_width(0.002)
    c.set_source_rgba(*LINK, 0.22)
    for u, v in picture["links"]:
        c.move_to(X[index[u]], Y[index[u]])
        c.line_to(X[index[v]], Y[index[v]])
    c.stroke()
    reach = np.ptp(depth) or 1
    for i in np.argsort(depth):
        shade = 0.45 + 0.55 * (depth[i] - depth.min()) / reach
        c.set_source_rgb(*(np.clip(0.25 + 0.75 * kinds[i], 0, 1) * shade))
        c.arc(X[i], Y[i], 0.004 * (1 + np.sqrt(tokens[i])) * near[i], 0, 2 * np.pi)
        c.fill()
    surface.write_to_png(out)
    return len(picture["agents"]), len(picture["links"])


if __name__ == "__main__":
    stage, seed, iteration = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, "out", f"{stage}-s{seed}-{iteration}.png")
    print(portrait(stage, seed, iteration, out), out)

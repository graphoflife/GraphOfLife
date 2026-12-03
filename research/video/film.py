"""A film of a stage: every iteration of a world of life.py, with a place in three dimensions for every agent
that moves only a little from one iteration to the next, so that the run scenes can show the world changing.

    python3 research/video/film.py <stage> <iterations> [seed]      writes out/films/<stage>-s<seed>.pkl

A film is a list of frames, one for each iteration from 0 on. A frame holds the agents' ids, their places, tokens
and brain kinds, the links (as positions in the list of ids), and what life.py's census counted.
"""
import os
import pickle
import sys
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import life                                  # noqa: E402

REACH = 3.0                                  # agents nearer than this many link lengths push each other apart


def relax(X, links, steps):
    """A few steps of a spring layout: a link pulls its ends to length 1, near agents push apart, and everything
    is drawn a little to the middle. `links` are pairs of rows of X."""
    n = len(X)
    for _ in range(steps):
        move = -0.02 * X
        if len(links):
            a, b = links[:, 0], links[:, 1]
            gap = X[b] - X[a]
            far = np.linalg.norm(gap, axis=1, keepdims=True) + 1e-9
            pull = 0.25 * (far - 1) * gap / far
            many = np.bincount(np.concatenate([a, b]), minlength=n)[:, None]        # a hub is not torn apart
            for k in range(3):
                move[:, k] += (np.bincount(a, pull[:, k], n) - np.bincount(b, pull[:, k], n)) / np.sqrt(many[:, 0]
                                                                                                         + 1)
        if n > 1:
            pairs = cKDTree(X).query_pairs(REACH, output_type="ndarray")
            if len(pairs) > 3_000_000:                                              # a ball too dense to matter
                pairs = pairs[np.random.default_rng(0).choice(len(pairs), 3_000_000, replace=False)]
            if len(pairs):
                a, b = pairs[:, 0], pairs[:, 1]
                gap = X[b] - X[a]
                far = np.linalg.norm(gap, axis=1, keepdims=True) + 1e-3
                push = 0.12 * (1 / far - 1 / REACH) * gap / far
                for k in range(3):
                    move[:, k] += np.bincount(b, push[:, k], n) - np.bincount(a, push[:, k], n)
        size = np.linalg.norm(move, axis=1, keepdims=True)
        X = X + move * np.minimum(1, 0.8 / (size + 1e-9))
    return X


def record(stage, iterations, seed=1, limit=9000, say=print):
    rules = life.STAGES[stage]
    world = life.World(agents=100, tokens=10_000, seed=seed)
    rng = np.random.default_rng(seed)
    n = len(world.links)
    turn = 2 * np.pi * np.arange(n) / n
    place = {u: np.array([np.cos(turn[u]), np.sin(turn[u]), 0.0]) * n / (2 * np.pi) for u in range(n)}
    frames = []
    for t in range(iterations + 1):
        if t:
            world.step(rules)
        ids = sorted(world.links)
        if len(ids) > limit or len(ids) < 3:
            break
        for u in ids:                                       # a newcomer starts where its neighbours are
            if u not in place:
                known = [place[v] for v in world.links[u] if v in place]
                place[u] = (np.mean(known, axis=0) if known else np.zeros(3)) + rng.normal(0, 0.4, 3)
        row = {u: i for i, u in enumerate(ids)}
        links = np.array([(row[u], row[v]) for u in ids for v in world.links[u] if u < v], dtype=np.int32)
        links = links.reshape(-1, 2)
        X = relax(np.array([place[u] for u in ids]), links, 0 if t == 0 else 6)
        place = {u: X[i] for i, u in enumerate(ids)}
        frames.append({"t": t, "ids": np.array(ids, dtype=np.int32), "place": X.astype(np.float32), "links": links,
                       "tokens": np.array([world.tokens[u] for u in ids], dtype=np.int32),
                       "kinds": np.array([world.brain[u].kind for u in ids], dtype=np.float32),
                       "counts": world.census()})
        if t % max(1, iterations // 10) == 0:
            say(f"{stage} iteration {t}: {len(ids)} agents, {len(links)} links", flush=True)
    return frames


def load(name):
    with open(os.path.join(HERE, "out", "films", name + ".pkl"), "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    stage, iterations = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    frames = record(stage, iterations, seed)
    os.makedirs(os.path.join(HERE, "out", "films"), exist_ok=True)
    with open(os.path.join(HERE, "out", "films", f"{stage}-s{seed}.pkl"), "wb") as f:
        pickle.dump(frames, f, protocol=4)
    print("kept", len(frames), "frames")

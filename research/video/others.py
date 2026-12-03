"""Other people's algorithms, written again from their published rules for the first act of the video. Each is a
generator of pictures (arrays of numbers between 0 and 1, or points), so that a scene can show it running.

    life()         Conway's Game of Life with Gosper's glider gun
    ant()          Langton's ant
    spots()        Gray and Scott's reaction and diffusion, with spots that divide
    flock()        Reynolds's boids
    particles()    Particle Life (Ventrella's Clusters, in the form made popular later)
    lenia()        Chan's Lenia with the creature Orbium (its pattern: data/lenia_orbium.json, MIT licence)

    python3 research/video/others.py      checks that each does the thing it is famous for
"""
import json
import os
import re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

GUN = [(24, 0), (22, 1), (24, 1), (12, 2), (13, 2), (20, 2), (21, 2), (34, 2), (35, 2), (11, 3), (15, 3), (20, 3),
       (21, 3), (34, 3), (35, 3), (0, 4), (1, 4), (10, 4), (16, 4), (20, 4), (21, 4), (0, 5), (1, 5), (10, 5),
       (14, 5), (16, 5), (17, 5), (22, 5), (24, 5), (10, 6), (16, 6), (24, 6), (11, 7), (15, 7), (12, 8), (13, 8)]


def neighbours(a):
    """How many of its eight neighbours are alive, for every cell at once (the grid has an edge, no wrap)."""
    p = np.pad(a, 1)
    return sum(p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx]
               for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))


def life(height=60, width=90, cells=GUN, at=(4, 4)):
    a = np.zeros((height, width), dtype=int)
    for x, y in cells:
        a[at[1] + y, at[0] + x] = 1
    while True:
        yield a
        n = neighbours(a)
        a = ((n == 3) | ((a == 1) & (n == 2))).astype(int)


def ant(size=90, start=None):
    """Yields the grid and the ant's place after every step, until the ant walks off the grid."""
    a = np.zeros((size, size), dtype=int)
    y, x = start or (size // 2, size // 2)
    dy, dx = -1, 0
    while 0 <= y < size and 0 <= x < size:
        yield a, (y, x)
        dy, dx = (dx, -dy) if a[y, x] == 0 else (-dx, dy)        # white: turn right; black: turn left
        a[y, x] ^= 1
        y, x = y + dy, x + dx


def spots(size=128, feed=0.026, kill=0.061, seed=1):
    """Two substances: u is fed in, v eats u and decays. These two numbers give spots that divide."""
    rng = np.random.default_rng(seed)
    u, v = np.ones((size, size)), np.zeros((size, size))
    m = size // 2
    u[m - 6:m + 6, m - 6:m + 6], v[m - 6:m + 6, m - 6:m + 6] = 0.5, 0.25
    v += 0.02 * rng.random((size, size))

    def spread(a):
        return (0.2 * (np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1))
                + 0.05 * (np.roll(np.roll(a, 1, 0), 1, 1) + np.roll(np.roll(a, 1, 0), -1, 1)
                          + np.roll(np.roll(a, -1, 0), 1, 1) + np.roll(np.roll(a, -1, 0), -1, 1)) - a)
    while True:
        yield v
        uvv = u * v * v
        u, v = u + spread(u) - uvv + feed * (1 - u), v + 0.5 * spread(v) + uvv - (feed + kill) * v


def flock(birds=220, seed=1, sight=0.06, near=0.02, speed=0.006):
    """Three rules: keep apart, fly the way the others fly, stay with them (and a little chance, so that the
    flocks take their time to find each other). Yields places and headings."""
    rng = np.random.default_rng(seed)
    place = rng.random((birds, 2))
    heading = rng.normal(size=(birds, 2))
    while True:
        heading /= np.linalg.norm(heading, axis=1, keepdims=True)
        yield place, heading
        gap = place[None] - place[:, None]
        gap -= np.round(gap)                                        # the plane wraps round
        far = np.linalg.norm(gap, axis=2)
        seen = (far < sight) & (far > 0)
        crowd = (far < near) & (far > 0)
        count = np.maximum(seen.sum(1, keepdims=True), 1)
        together = (gap * seen[..., None]).sum(1) / count
        along = (heading[None] * seen[..., None]).sum(1) / count
        apart = -(gap * crowd[..., None]).sum(1)
        heading = heading + 1.5 * together + 0.04 * along + 10.0 * apart + 0.04 * rng.normal(size=(birds, 2))
        place = (place + speed * heading / np.linalg.norm(heading, axis=1, keepdims=True)) % 1


def particles(count=500, kinds=5, seed=3, reach=0.1, push=0.3, friction=0.8, step=0.02):
    """Every kind pulls or pushes every other kind by a number of its own. Yields places and kinds."""
    rng = np.random.default_rng(seed)
    pull = rng.uniform(-1, 1, (kinds, kinds))
    kind = rng.integers(0, kinds, count)
    place, speed = rng.random((count, 2)), np.zeros((count, 2))
    while True:
        yield place, kind
        gap = place[None] - place[:, None]
        gap -= np.round(gap)
        far = np.linalg.norm(gap, axis=2) / reach
        force = np.where(far < push, far / push - 1,
                         np.where(far < 1, pull[kind[:, None], kind[None]] * (1 - np.abs(2 * far - 1 - push)
                                                                              / (1 - push)), 0.0))
        np.fill_diagonal(force, 0)
        total = (force[..., None] * gap / np.maximum(far[..., None] * reach, 1e-9)).sum(1) * reach
        speed = friction * speed + step * total * 10
        place = (place + step * speed) % 1


def orbium():
    """The creature's cells, read from the pattern Bert Chan published (a run-length code of 0 to 255)."""
    with open(os.path.join(HERE, "data", "lenia_orbium.json")) as f:
        pattern = json.load(f)
    rows, row = [], []
    for count, code in re.findall(r"(\d*)([p-y]?[.boA-X$!])", pattern["cells"]):
        n = int(count) if count else 1
        if code in "$!":
            rows.append(row)
            rows.extend([] for _ in range(n - 1))
            row = []
        else:
            value = 0 if code in ".b" else 255 if code == "o" else ord(code) - 64 if len(code) == 1 \
                else (ord(code[0]) - ord("p")) * 24 + ord(code[1]) - 64 + 24
            row.extend([value / 255] * n)
    if row:
        rows.append(row)
    width = max(len(r) for r in rows)
    return np.array([r + [0] * (width - len(r)) for r in rows]), pattern["params"]


def lenia(size=128, at=(20, 20)):
    """Every cell reads a ring of cells about it (radius R), and grows if what it finds there is near m, fades
    if it is not. The world wraps round."""
    cells, p = orbium()
    R, T, m, s = p["R"], p["T"], p["m"], p["s"]
    a = np.zeros((size, size))
    a[at[0]:at[0] + cells.shape[0], at[1]:at[1] + cells.shape[1]] = cells
    y, x = np.ogrid[-size // 2:size // 2, -size // 2:size // 2]
    r = np.sqrt(x * x + y * y) / R
    inside = (r > 0) & (r < 1)
    ring = np.where(inside, np.exp(4 - 1 / np.where(inside, r * (1 - r), 1)), 0)
    kernel = np.fft.fft2(np.fft.fftshift(ring / ring.sum()))
    while True:
        yield a
        found = np.real(np.fft.ifft2(kernel * np.fft.fft2(a)))
        a = np.clip(a + (2 * np.exp(-((found - m) ** 2) / (2 * s * s)) - 1) / T, 0, 1)


def after(pictures, steps):
    for _ in range(steps):
        picture = next(pictures)
    return picture


if __name__ == "__main__":
    g = life()
    print("Game of Life: live cells at step 0, 30, 60, 90, 120:", [int(after(g, 1 if i == 0 else 30).sum())
                                                                  for i in range(5)])
    walk = ant(size=200)
    places = [place for _, place in (next(walk) for _ in range(11_500))]
    print("Langton's ant: moved", np.subtract(places[10_208], places[10_104]), "in the 104 steps from 10,104 and",
          np.subtract(places[11_352], places[11_248]), "in the 104 steps from 11,248")
    v = spots()
    counts = []
    for steps in (1, 2000, 2000, 2000):
        picture = after(v, steps)
        counts.append(int((picture > 0.15).sum()))
    print("Gray-Scott: cells holding much of the second substance at step 0, 2,000, 4,000, 6,000:", counts)
    birds = flock()
    for name, steps in (("start", 1), ("after 400 steps", 400)):
        _, heading = after(birds, steps)
        print(f"Boids, {name}: the flock's order (1 = all fly one way) {np.linalg.norm(heading.mean(0)):.2f}")
    pts = particles()
    place, kind = after(pts, 300)
    print("Particle Life: after 300 steps the particles' spread", np.round(place.std(0), 3))
    creature = lenia()
    for steps in (1, 100, 100, 100):
        a = after(creature, steps)
        ys, xs = np.nonzero(a > 0.1)
        print(f"Lenia: mass {a.sum():7.1f}, the creature is about row {np.median(ys):5.1f}, column "
              f"{np.median(xs):5.1f}")

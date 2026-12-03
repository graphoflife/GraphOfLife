"""How healthy a stage's world is, for the search for the video's last stage: plays a stage of life.py and prints,
every so often, the size of the world, how its tokens and links are spread, and how many dimensions it has
(how fast the number of agents within r links of an agent grows with r; the notebook's own measure).

    python3 research/video/health.py <stage> [iterations] [seed]
"""
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import life                                  # noqa: E402
from gol_series import _ball_growth          # noqa: E402


def shape(world):
    degrees = Counter(len(s) for s in world.links.values())
    n = len(world.links)
    dimension, _ = _ball_growth(sorted(world.links), world.links)
    return {"one_link": degrees[1] / n, "dimension": dimension}


if __name__ == "__main__":
    stage = sys.argv[1]
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    world = life.World(agents=100, tokens=10_000, seed=seed)
    for t in range(1, iterations + 1):
        world.step(life.STAGES[stage])
        c = world.census()
        if c["agents"] < 3 or c["links"] > 1_000_000:
            print(t, "stopped", c)
            break
        if t % max(1, iterations // 20) == 0:
            s = shape(world)
            dimension = "  -  " if s["dimension"] is None else f"{s['dimension']:5.2f}"
            print(f"{t:6d}  agents {c['agents']:6d}  links/agent {c['links'] / c['agents']:5.2f}  most links "
                  f"{c['most_links']:5d}  one link {100 * s['one_link']:3.0f}%  richest {100 * c['richest']:5.1f}%  "
                  f"gini {c['gini']:.2f}  dimension {dimension}", flush=True)

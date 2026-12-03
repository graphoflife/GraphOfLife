"""What each stage of the video's script did: the numbers quoted on the script page, read from the counts that
`life.py` keeps of every iteration (research/video/out/stages/<stage>-s<seed>.json).

    python3 research/video/stages.py
"""
import glob
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def read(path):
    with open(path) as f:
        return json.load(f)


def frozen_from(counts):
    """The first iteration from which agents, links and the richest share never change again (None if they do)."""
    keys = ("agents", "links", "richest")
    last = [counts[-1][k] for k in keys]
    t = None
    for c in reversed(counts):
        if [c[k] for k in keys] != last:
            break
        t = c["t"]
    return t if t is not None and t < counts[-1]["t"] else None


def longest_reign(counts, share=0.5):
    """The longest run of iterations in which one agent held more than `share` of all tokens: (length, first)."""
    best, start = (0, None), None
    for c in counts:
        if c["richest"] > share:
            start = c["t"] if start is None else start
            best = max(best, (c["t"] - start + 1, start))
        else:
            start = None
    return best


if __name__ == "__main__":
    for path in sorted(glob.glob(os.path.join(HERE, "out", "stages", "*.json"))):
        d = read(path)
        counts = d["counts"]
        end = counts[-1]
        later = [c for c in counts if c["t"] >= 20] or counts
        print(f"{d['stage']} (seed {d['seed']}): played {end['t']} iterations")
        print(f"   at the end: {end['agents']:,} agents, {end['links']:,} links "
              f"({end['links'] / end['agents']:.1f} an agent), most links {end['most_links']:,}, "
              f"richest {100 * end['richest']:.0f}%, brains {end['brains']:,}")
        print(f"   agents from iteration 20: {min(c['agents'] for c in later):,} to "
              f"{max(c['agents'] for c in later):,}; "
              f"most links ever {max(c['links'] for c in counts):,}; "
              f"largest share ever {100 * max(c['richest'] for c in counts):.0f}%")
        one = next((c["t"] for c in counts if c["brains"] == 1), None)
        frozen = frozen_from(counts)
        reign, since = longest_reign(counts)
        if one is not None:
            print(f"   one brain holds every place from iteration {one}")
        if frozen is not None:
            print(f"   nothing changes from iteration {frozen}")
        if reign:
            print(f"   one agent held over half of all tokens for {reign} iterations in a row, from {since}")
        hub = max(later, key=lambda c: c["most_links"])
        print(f"   most links of one agent (from iteration 20): {hub['most_links']:,} at iteration {hub['t']}, "
              f"among {hub['agents']:,} agents")
        low = min(later, key=lambda c: c["agents"])
        print(f"   fewest agents: {low['agents']:,} at iteration {low['t']}")
        for t, picture in d["pictures"].items():
            links = Counter(u for link in picture["links"] for u in link)
            n = len(picture["agents"])
            print(f"   picture of iteration {t}: {n:,} agents, {len(picture['links']):,} links, most links "
                  f"{max(links.values()):,}, {100 * sum(1 for u in picture['agents'] if links[u] == 1) / n:.0f}% "
                  f"of the agents with a single link")

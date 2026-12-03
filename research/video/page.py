"""Writes the script's tables into the notebook's page (book/pages/the-video-script.md), between the two marks
`<!-- script -->` and `<!-- /script -->`: for every act its scenes, and for every beat the time at which it starts,
what is on the screen and what is said. The times are those of the rendered scenes (out/timeline.json, written by
build.py join); without that file they are the script's own.

    python3 research/video/page.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import script                                # noqa: E402

PAGE = os.path.join(HERE, "..", "..", "book", "pages", "the-video-script.md")


def clock(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def tables():
    starts, at = {}, 0.0
    path = os.path.join(HERE, "out", "timeline.json")
    if os.path.exists(path):
        with open(path) as f:
            starts = {row["scene"]: row["start"] for row in json.load(f)}
    out = []
    for number, title in script.ACTS:
        scenes = [scene for scene in script.SCENES if scene[2] == number]
        first = starts.get(scenes[0][0], at)
        out += [f"### Act {number}: {title} (from {clock(first)})", "", "| time | on the screen | you say |",
                "|---|---|---|"]
        for name, kind, act, beats in scenes:
            start = starts.get(name, at)
            for seconds, screen, say in beats:
                out.append(f"| {clock(start)} | {screen} | {say} |")
                start += seconds
            at = starts.get(name, at) + sum(beat[0] for beat in beats)
        out.append("")
    return "\n".join(out), at


if __name__ == "__main__":
    with open(PAGE) as f:
        page = f.read()
    head, rest = page.split("<!-- script -->")
    tail = rest.split("<!-- /script -->")[1]
    text, end = tables()
    with open(PAGE, "w") as f:
        f.write(head + "<!-- script -->\n" + text + "<!-- /script -->" + tail)
    words = sum(len(beat[2].split()) for scene in script.SCENES for beat in scene[3])
    print(f"{len(script.SCENES)} scenes, {clock(end)} in all, {words} words to speak")

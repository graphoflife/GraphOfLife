"""The author's notes on the video, scene by scene: video/feedback.md, written from the script (script.py).

The file begins with an index of times, then lists every scene under the time it starts, with what is on the screen
and what is said at each time. Under each scene (and once for the whole video) stands a line `@claude`. Whatever the
author writes after it, on that line and the lines below up to an empty one, is a note for that scene. A note may also
begin with a time of the whole video (`@claude 12:40 too slow`), wherever it is written: the listing says which scene
and which sentence that time is. A note that has been dealt with is rewritten as `@done`, with what was changed, and
stays in the file.

    python3 video/feedback.py            the notes that are still open, scene by scene
    python3 video/feedback.py refresh    write feedback.md again from the script, keeping every note

A line with `@claude` in any of the video's own scripts (a comment beside a beat in script.py, say) counts as a note
too, and is listed with its file and line.
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import script                                # noqa: E402

FILE = os.path.join(HERE, "feedback.md")
WHOLE = "The whole video"
HEAD = """# Notes on the video

This file is how you tell Claude what to change in the video. It lists every
scene with its time in the whole video (`video/out/graph-of-life.mp4`), what is
on the screen and what you say.

- Every heading begins with the time in the whole video, and every sentence
  has its own time, so you can find the place you are watching. The index
  below has all of them on one screen.
- Write your note after an `@claude` under the scene it is about. A note may
  run over several lines; an empty line ends it. For a second note on the same
  scene, start another line with `@claude`.
- Or stay in one place while you watch: write every note under "The whole
  video" and begin it with the time, like `@claude 12:40 too slow here`.
  Claude finds the scene and the sentence from the time.
- Notes on the whole video (order, length, look, music) go under the first
  heading, without a time.
- Say it in your own words: "too slow", "cut this", "say instead: ...", "show
  the run longer", "I do not understand the picture".
- Then tell Claude "read my video notes". Each note that is dealt with turns
  into `@done`, with what was changed, so you can see what became of it.

`python3 video/feedback.py` lists the open notes; `python3 video/feedback.py
refresh` writes this file again from the script and keeps every note.
"""


def clock(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def scenes():
    """Every scene of the script in order: (name, act, kind, start, end, beats with their own start)."""
    out, at = [], 0.0
    for name, kind, act, beats in script.SCENES:
        rows, t = [], at
        for seconds, screen, say in beats:
            rows.append((t, screen, say))
            t += seconds
        out.append((name, act, kind, at, t, rows))
        at = t
    return out


def notes(text):
    """The notes of a feedback file: (scene, mark, words) in the order written; mark is @claude or @done."""
    out, scene, open_note = [], WHOLE, None
    for line in text.splitlines():
        heading = re.match(r"###\s+.*?(\w+)\s*$", line)          # the scene's name ends its heading
        if heading or line.startswith("## "):
            scene = heading.group(1) if heading else (WHOLE if line[3:].strip() == WHOLE else scene)
            open_note = None
            continue
        mark = re.match(r"(@claude|@done)\b[ \t]*(.*)", line.strip())
        if mark:
            open_note = [scene, mark.group(1), mark.group(2).strip()]
            out.append(open_note)
        elif open_note is not None and line.strip() and not line.lstrip().startswith(("- ", "|", "#")):
            open_note[2] = (open_note[2] + " " + line.strip()).strip()
        else:
            open_note = None
    return [tuple(note) for note in out if note[2]]


def in_scripts():
    """Lines with @claude in the video's own scripts: (file, line number, words)."""
    out = []
    for path in sorted(glob.glob(os.path.join(HERE, "*.py"))):
        if os.path.basename(path) == "feedback.py":
            continue
        with open(path, encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                if "@claude" in line:
                    out.append((os.path.basename(path), number, line.split("@claude", 1)[1].strip()))
    return out


def write(kept):
    """feedback.md from the script, with the notes kept under their scenes."""
    listed = scenes()
    names = {name for name, *_ in listed}
    by = {}
    for scene, mark, words in kept:
        home = scene if scene in names or scene == WHOLE else WHOLE
        by.setdefault(home, []).append(f"{mark} {words}" + ("" if home == scene else f" (written under {scene}, "
                                                                                     f"a scene the script no longer has)"))

    def block(scene):
        mine = by.get(scene, [])
        return "\n\n".join(mine + ["@claude"]) + "\n"

    titles = dict(script.ACTS)
    index, act_now = ["| time | act | scene | it begins with |", "|---|---|---|---|"], None
    for name, act, kind, start, end, rows in listed:
        index.append(f"| **{clock(start)}** | {f'{act} · {titles[act]}' if act != act_now else ''} | {name} | "
                     f"{rows[0][1]} |")
        act_now = act
    parts = [HEAD, "## Where is what\n", "\n".join(index) + "\n", f"## {WHOLE}\n",
             f"{clock(listed[-1][4])} long, {len(listed)} scenes in {len(script.ACTS)} acts.\n", block(WHOLE)]
    act_now = None
    for name, act, kind, start, end, rows in listed:
        if act != act_now:
            act_now = act
            parts.append(f"## {clock(start)} · Act {act} · {titles[act]}\n")
        made = "a run of the small script" if kind == "run" else "words, code or a diagram"
        parts.append(f"### {clock(start)} to {clock(end)} · {name}\n")
        parts.append(f"{made}; the scene alone: `video/out/scenes/{name}.mp4`\n")
        parts.append("\n".join(f"- **{clock(t)}** · *screen:* {screen} · *you say:* {say or '(nothing)'}"
                               for t, screen, say in rows) + "\n")
        parts.append(block(name))
    with open(FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def place(words):
    """Where a note that names a time of the whole video belongs: the scene and the sentence said then, or None."""
    time = re.match(r"(\d{1,2}):(\d{2})\b", words)
    if not time:
        return None
    at = 60 * int(time.group(1)) + int(time.group(2))
    for name, _, _, start, end, rows in scenes():
        if start <= at < end:
            t, screen, say = [row for row in rows if row[0] <= at][-1]
            return name, f"{clock(t)}, {(say or screen)[:70]}"
    return None


def read():
    if not os.path.exists(FILE):
        return []
    with open(FILE, encoding="utf-8") as f:
        return notes(f.read())


if __name__ == "__main__":
    if sys.argv[1:] == ["refresh"]:
        kept = read()
        write(kept)
        print(f"video/feedback.md written from the script; {len(kept)} notes kept")
    else:
        starts = {name: (start, end) for name, _, _, start, end, _ in scenes()}
        waiting = [(scene, words) for scene, mark, words in read() if mark == "@claude"]
        for scene, words in waiting:
            named = place(words)
            if named:                                        # a note that begins with a time says where it belongs
                print(f"{named[0]} (the sentence at {named[1]}...): {words}")
                continue
            when = f"{clock(starts[scene][0])} to {clock(starts[scene][1])}" if scene in starts else "all of it"
            print(f"{scene} ({when}): {words}")
        for name, number, words in in_scripts():
            print(f"video/{name}:{number}: {words}")
        print(f"{len(waiting) + len(in_scripts())} open notes")

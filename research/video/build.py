"""Makes the video: renders every scene of script.py into out/scenes/, checks each one's length against the
script, and joins them into out/graph-of-life.mp4 (silent; the narration is spoken over it).

    .venv/bin/python research/video/build.py render [scene ...]     all scenes, or only those named
    .venv/bin/python research/video/build.py join                    check the lengths, write the timeline, join
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import script                                # noqa: E402

OUT = os.path.join(HERE, "out")
MODULES = {"act1.py": ("A1Life", "A1Ant", "A1Spots", "A1Flock", "A1Particles", "A1Lenia"),
           "codescenes.py": ("C4", "C5", "C6", "C7", "C8", "A9Hoarder", "C9", "C10")}


def module(name):
    return next((m for m, names in MODULES.items() if name in names), "scenes.py")


def render(name, kind):
    target = os.path.join(OUT, "scenes", f"{name}.mp4")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if kind == "run":
        subprocess.run([sys.executable, os.path.join(HERE, "runs.py"), name], check=True)
        return
    file = module(name)
    subprocess.run([sys.executable, "-m", "manim", "render", "-qm", "--disable_caching", "--media_dir",
                    os.path.join(OUT, "media"), os.path.join(HERE, file), name], check=True,
                   stdout=subprocess.DEVNULL)
    shutil.copy(os.path.join(OUT, "media", "videos", file[:-3], "720p30", f"{name}.mp4"), target)


def length(path):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                 path], capture_output=True, text=True).stdout)


def join():
    timeline, start = [], 0.0
    with open(os.path.join(OUT, "scenes", "list.txt"), "w") as f:
        for name, kind, act, beats in script.SCENES:
            path = os.path.join(OUT, "scenes", f"{name}.mp4")
            seconds, planned = length(path), script.seconds(name)
            if abs(seconds - planned) > 0.6:
                print(f"{name}: {seconds:.1f} s, but the script says {planned}")
            timeline.append({"scene": name, "act": act, "start": round(start, 2), "seconds": round(seconds, 2)})
            start += seconds
            f.write(f"file '{name}.mp4'\n")
    with open(os.path.join(OUT, "timeline.json"), "w") as f:
        json.dump(timeline, f, indent=1)
    whole = os.path.join(OUT, "graph-of-life.mp4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i",
                    os.path.join(OUT, "scenes", "list.txt"), "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                    "-pix_fmt", "yuv420p", "-r", "30", whole], check=True)
    print(f"{whole}: {length(whole) / 60:.1f} minutes")


if __name__ == "__main__":
    if sys.argv[1] == "join":
        join()
    else:
        wanted = sys.argv[2:]
        for name, kind, act, beats in script.SCENES:
            if not wanted or name in wanted:
                print("rendering", name, flush=True)
                render(name, kind)

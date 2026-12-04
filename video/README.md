# The video

A narrated film of about twenty minutes: *Graph of Life, inventing an
artificial life*. It shows other people's artificial lives and the fixed
spaces they run in, then builds Graph of Life one rule at a time and shows
what each stage did when it was played. The author speaks it; the film
itself is silent.

This folder is a project of its own. It uses nothing of the notebook's lab
and no run of it: every world in the film is played by the small script
`life.py` in this folder.

## Where things are

| file | what it is |
|---|---|
| `script.py` | **the one source**: every scene, how long each beat is, what is on the screen and what is said |
| `feedback.md` | the author's notes, scene by scene (see below) |
| `feedback.py` | lists the open notes; writes `feedback.md` again from the script |
| `life.py` | the small Graph of Life the film builds, one stage a rule |
| `stages.py`, `health.py` | the numbers of each stage, for the page |
| `others.py`, `data/` | Game of Life, Langton's ant, reaction and diffusion, boids, Particle Life, Lenia (its Orbium pattern is Bert Chan's, MIT licence) |
| `film.py` | plays a stage and keeps every iteration with a steady layout in three dimensions |
| `runs.py`, `screen.py` | paint the run scenes with cairo |
| `scenes.py`, `codescenes.py`, `act1.py`, `bits.py`, `style.py`, `palette.py` | the scenes of words, code and diagrams, in manim |
| `build.py` | renders scenes and joins them into the film |
| `page.py` | writes the script's tables into the notebook page `book/pages/the-video-script.md` |
| `prologue.py`, `pilot.py`, `make_world.py`, `portrait.py` | the first draft and its tools, kept |
| `out/` | everything made: films of the stages, the scenes, `graph-of-life.mp4`. Not in git; it can be made again |

## How to give notes

1. Watch `video/out/graph-of-life.mp4`, or one scene alone in
   `video/out/scenes/`.
2. Open `video/feedback.md`. Every scene is there with its times, its
   picture and its words. Write after the `@claude` under the scene your
   note is about.
3. Tell Claude: "read my video notes".

Claude then runs `python3 video/feedback.py`, changes the script and the
scenes, renders what changed, joins the film, and turns each note into
`@done` with what was changed. A comment with `@claude` beside a line of
`script.py` works too.

## How to build

Run from the repository's top folder. manim is in its `.venv`.

```
python3 video/life.py 5-mutation 400 1          play a stage (writes out/stages)
.venv/bin/python video/film.py 5-mutation 400   film it (writes out/films)
.venv/bin/python video/build.py render C6 R6    render the scenes named (all, if none is named)
.venv/bin/python video/build.py join            check the lengths, join the film
python3 video/page.py                           write the script into the notebook page
python3 video/feedback.py refresh               write feedback.md again, keeping the notes
```

To change a word or a time, change `script.py` only; the scenes read their
beats from it and refuse to render when a beat is too full.

## What is known to be weak

- The last world is one run. A second seed also lived, but for a while one
  agent had most of the links.
- The last rule (a link lives only if both ends stake across it) is not in
  the notebook's engine.
- The code on the screen is the small script with the switches of other
  stages left out. The picture of Tierra is a sketch.
- No sound, no title cards between acts, hard cuts.

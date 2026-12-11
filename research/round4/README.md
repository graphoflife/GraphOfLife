# Round 4 (the plan of 10 December 2026, Track E)

An open round of worlds drawn by sampler 4 (`gol_screen.SPACES[4]`). `E86.draft.json` is its plan, kept
here, outside `book/experiments/`, so that the lab does not play it before the tournaments of step 4
(Experiments 83 to 85) have played. It moves there, with its page, when they have.

## What the author asked for (11 December 2026)

The plan of 10 December had four batches of 75 worlds of 10,000 tokens and 1,000 iterations. The author
found 10,000 tokens too few (round 3 already played 30,000), asked for 30,000 at least and 50,000 if
possible, for a length of world chosen well rather than fixed, and then for a round that runs for as long
as they like, read whenever it is read and again when more worlds have finished. So:

- **Size is drawn.** Each world draws its own tokens, in whole thousands from 30,000 to 50,000, each as
  likely, from a hash of its own (`gol_screen.tokens_of`); the draw of its settings is not touched. Size
  is then read like any other setting.
- **The worlds play in turn** (`in_turn`): the lab offers only the first waiting worlds of the draw, two
  at once, so the worlds finished at any time are the first of the draw, a fair sample of it whenever
  the round is read (`gol_lab._in_turn`). The round has 899 worlds, the most one seed holds.
- **A world ends itself once it has settled** (`settle`, `gol_settle.py`). It plays to iteration 1,000
  at least. From then on, at every kept world (every 250 iterations), the changes of its lasting lines
  over the second half of the run so far are set beside what chance gives them, as the line card reads
  them (`research/atlas/linecard.py`, version 3, counted by the engine itself). Once they are no more
  than chance, it ends as `settled`; while they are more, it plays on, up to 3,000. No number of the
  rule is tuned beyond the 1,000, which the recorded runs suggest: later brains stop beating earlier
  ones by about iteration 500, and the mean brain is half replaced in 500 to 1,000.
- **Every tenth world is the audit** and plays to 3,000 whatever its lines do: it says how often the
  rule stopped a world that would have gone on to change faster than chance.
- **Thinner records.** A frame every 50 games, a kept world every 250, the lines counted by the
  engine (`record_lines`), a world's budget 8 hours.

## What it costs

From the 100 worlds of round 3 (30,000 tokens) and the lab's cost model (`gol_costs.predict`): a world
of 30,000 tokens takes about 1.4 hours to iteration 1,000 on average, one of 50,000 about 2.3; a worker
plays roughly ten to sixteen worlds a day, two workers twice that. On disk a world needs about 0.6 GB
to iteration 1,000, mostly its kept worlds, so this disk and the external drive together hold about
200 worlds, roughly a week of play. The lab pauses itself before a disk fills; after that, more worlds
need room: finished worlds thinned to the kept worlds the readings need, or another drive, which is the
author's to decide.

## How it is read

Whenever it is read: every finished world by the statistics, health (`research/screen/health.py`),
the readout contests (1,000 against 750 and 500, and at 2,000 and 3,000 for worlds that get there),
the line card from the counted lines, the kept worlds (`keptcard.py`) and the evolution tests
(`expressed.py`, `messages.py`, `kinds.py`, `roles.py`; `kin.py` needs every frame and reads nothing
here). Each reader keeps a card per run, so a second reading reads only the worlds finished since. The
lines of the thesis are those of iterations 500 to 1,000, read before any world can have ended itself.

## Moving it to the lab

The engine now has `gol_settle.py` among its files, and the lab's own code plays rounds in turn. A lab
started before these came to the main checkout would copy a worker that imports `gol_settle` without
the file. So the main checkout is brought up to date only with the lab paused, and the lab is started
again at once; gol_server, which reads the plans for the Book tab, is restarted by the author before
the round is queued.

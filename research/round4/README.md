# Round 4 (the plan of 10 December 2026, Track E)

Four batches of worlds drawn by sampler 4 (`gol_screen.SPACES[4]`), each a one-day experiment.
`E86.draft.json` is the first batch, kept here, outside `book/experiments/`, so that the lab does not
queue it before the tournaments of step 4 (Experiments 83 to 85) have played. It moves there, with its
thesis and page, at step 5.

Predicted on 11 December 2026 (`gol_costs.predict`, 79 runs with 4 reference worlds): 28.3 h of runs
and 11.3 h of contests (one coin each way at lags 250 and 500 from iteration 1,000, 100 iterations a
contest), about 20 h on two workers; 12.6 GB of frames (a frame every 25 games). With two coins the
contests alone took 22.6 h, over the one-day rule.

What each world is read by: the statistics, health (`research/screen/health.py`), the readout
contests, the line card from the counted lines (`research/atlas/linecard.py`), the kept worlds
(`keptcard.py`), and the evolution tests (`expressed.py`, `messages.py`, `kinds.py`, `roles.py`;
`kin.py` needs every frame and so reads nothing here).

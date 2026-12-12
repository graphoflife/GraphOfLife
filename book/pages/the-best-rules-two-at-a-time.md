# The best rules two at a time

> [!question] Questions of this page
> - Is there a way of playing that no other can invade?
> - Or do the best rules beat each other in a circle, so that the target keeps moving?

## In short

In [A hundred rules in one world](a-hundred-rules-in-one-world.md) and
[Rules that remember](rules-that-remember.md), many rules written by hand
shared one world, and a few took most of it. That says which rules do well
in a crowd, not which beats which. Experiment 88 plays the eight best two at
a time: a world filled with one rule, and a small patch of another planted
in it. If one rule resists all the others, evolution has a place to stop.
If they beat each other in a circle, the target keeps moving, which is what
an arms race needs ([Designing for open-ended evolution](designing-for-open-ended-evolution.md)).

## The eight rules

The eight with the largest mean share of the world at the end of the 48
deals of Experiments 84 and 85, in that order. Each is written as its six
parts: breeding, the links of a newborn, stakes, gifts, cuts and revolts
([the grammar](a-hundred-rules-in-one-world.md)).

| | breeds | a newborn links to | stakes | gives | cuts | revolts |
|---|---|---|---|---|---|---|
| 1 | half, above the [neighbours](the-world.md#the-network "An agent joined to another by a connection.")' [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") | the poorer | spread | nothing | the richer | never |
| 2 | half, above the neighbours' median | everyone | spread | to kin | strangers | never |
| 3 | never | kin | spread | nothing | nothing | never |
| 4 | half, above the neighbours' median | the poorer | spread | nothing | nothing | never |
| 5 | half, above the neighbours' median | kin | on the weakest | to the poorer | nothing | always |
| 6 | the least, whenever it can | kin | spread | to the poorer | strangers | never |
| 7 | half, above the neighbours' median | the poorer | at home | nothing | the richer | always |
| 8 | the least, whenever it can | its parent only | spread | to kin | nothing | never |

Rules 1 and 4 differ only in their cuts, so their pair is nearly a
pair of equals.

## Experiment 88: how it is played

<!-- experiment E88 -->

Two of Experiment 84's twelve worlds, drawn by lot, each at the world it
kept at [iteration](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") 3,000. For every ordered pair of the eight rules, 56 in
all, the world is filled with the first rule (the resident) and left 100
iterations to settle into the resident's shape. Then a patch of a twentieth
of its [agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions."), the nearest ones round one agent, is given the second rule
(the invader), and the world plays 300 iterations more. The invader
invades if it ends with a larger share of the agents than it started with,
taking the mean of the two worlds.

<!-- thesis E88 -->
> [!quote] The thesis of Experiment 88, written down before any of its runs existed
> **The claim.** Among the eight rules that did best in Experiments 84 and 85, invasion runs one way: no three of them invade each other in a circle, and one of them is invaded by none of the other seven.
>
> **Why it would be so.** If the game has a way of playing that nothing beats, evolution can find it and stop there; if every way of playing is beaten by another, the target keeps moving, which is what an arms race needs (Designing for open-ended evolution). The proof page says what to expect under the largest stake: wealth decides, and a rule's success comes from how many tokens it gathers, which is one number, so the rules should fall into one order. In Experiments 84 and 85 one rule, which breeds with half when it holds more than its neighbours' median and spreads its stakes, held the most in 9 of 48 deals; spread stakes won the most. Against this: the eight differ in six parts at once (breeding, links of a newborn, stakes, gifts, cuts and revolts), and a world filled with one rule takes that rule's shape (its links, its sizes), so a rule may do well against one resident and badly against another: the shape a rule makes may be what another rule needs. A patch of a twentieth may also lose to the resident whoever it is, since the resident holds the rest of the world.
>
> **It holds if:** Two of Experiment 84's twelve worlds, drawn by lot, at the world kept at iteration 3,000 (research/strategies/e88_pick.py). For every ordered pair of the eight rules: the world filled with the first (the resident), left 100 iterations to settle, then a twentieth of its agents, the nearest round an agent drawn with place 1, given the second (the invader); then 300 iterations. The invader invades the resident if its share of the world's agents at the end, the mean of the two worlds, is larger than its share when it was planted, the mean of the two worlds (a world that died, or an invader that died out, counts as nought). The thesis holds if no three rules A, B, C have A invading B, B invading C and C invading A, and at least one rule is invaded by none of the other seven.
>
> **It fails if:** Three rules invade each other in a circle, or every rule is invaded by at least one other. Reported beside it, with no line drawn: the table of invader shares at the end for all 56 pairs in each world; how many pairs invade each other both ways (they can live side by side) and how many neither way (whoever is there first stays); whether the two worlds agree pair by pair; whether a rule's place in Experiments 84 and 85 predicts how many rules it invades and how many invade it; which parts of a rule go with invading and with resisting; and how often the world itself died.
<!-- /thesis -->

<!-- runs E88 -->
> [!info]- The trials behind this page
> **112 trials**, invasions: a patch of the world of one era given a strategy written by hand, and its agents counted after every iteration; each plays 300 iterations, from a world another run kept in its archive.
>
> - **resident 1: g:half-above-median/poorer/spread/none/richer/never** — 14 trials: worlds `B1-30000-b1209a-s3019`, `B1-30000-b5a76a-s3051`; at iteration 3,000; strategies g:half-above-median/all/spread/kin/strangers/never, g:half-above-median/kin/weakest/poorer/none/always, g:half-above-median/poorer/home/none/richer/always, g:half-above-median/poorer/spread/none/none/never, g:least/kin/spread/poorer/strangers/never, g:least/parent/spread/kin/none/never, g:never/kin/spread/none/none/never; patches of 5% of the world; places 1; in a world of g:half-above-median/poorer/spread/none/richer/never; settled for 100.
> - **resident 2: g:half-above-median/all/spread/kin/strangers/never** — 14 trials: worlds `B1-30000-b1209a-s3019`, `B1-30000-b5a76a-s3051`; at iteration 3,000; strategies g:half-above-median/kin/weakest/poorer/none/always, g:half-above-median/poorer/home/none/richer/always, g:half-above-median/poorer/spread/none/none/never, g:half-above-median/poorer/spread/none/richer/never, g:least/kin/spread/poorer/strangers/never, g:least/parent/spread/kin/none/never, g:never/kin/spread/none/none/never; patches of 5% of the world; places 1; in a world of g:half-above-median/all/spread/kin/strangers/never; settled for 100.
> - **resident 3: g:never/kin/spread/none/none/never** — 14 trials: worlds `B1-30000-b1209a-s3019`, `B1-30000-b5a76a-s3051`; at iteration 3,000; strategies g:half-above-median/all/spread/kin/strangers/never, g:half-above-median/kin/weakest/poorer/none/always, g:half-above-median/poorer/home/none/richer/always, g:half-above-median/poorer/spread/none/none/never, g:half-above-median/poorer/spread/none/richer/never, g:least/kin/spread/poorer/strangers/never, g:least/parent/spread/kin/none/never; patches of 5% of the world; places 1; in a world of g:never/kin/spread/none/none/never; settled for 100.
> - **resident 4: g:half-above-median/poorer/spread/none/none/never** — 14 trials: worlds `B1-30000-b1209a-s3019`, `B1-30000-b5a76a-s3051`; at iteration 3,000; strategies g:half-above-median/all/spread/kin/strangers/never, g:half-above-median/kin/weakest/poorer/none/always, g:half-above-median/poorer/home/none/richer/always, g:half-above-median/poorer/spread/none/richer/never, g:least/kin/spread/poorer/strangers/never, g:least/parent/spread/kin/none/never, g:never/kin/spread/none/none/never; patches of 5% of the world; places 1; in a world of g:half-above-median/poorer/spread/none/none/never; settled for 100.
> - **resident 5: g:half-above-median/kin/weakest/poorer/none/always** — 14 trials: worlds `B1-30000-b1209a-s3019`, `B1-30000-b5a76a-s3051`; at iteration 3,000; strategies g:half-above-median/all/spread/kin/strangers/never, g:half-above-median/poorer/home/none/richer/always, g:half-above-median/poorer/spread/none/none/never, g:half-above-median/poorer/spread/none/richer/never, g:least/kin/spread/poorer/strangers/never, g:least/parent/spread/kin/none/never, g:never/kin/spread/none/none/never; patches of 5% of the world; places 1; in a world of g:half-above-median/kin/weakest/poorer/none/always; settled for 100.
> - **resident 6: g:least/kin/spread/poorer/strangers/never** — 14 trials: worlds `B1-30000-b1209a-s3019`, `B1-30000-b5a76a-s3051`; at iteration 3,000; strategies g:half-above-median/all/spread/kin/strangers/never, g:half-above-median/kin/weakest/poorer/none/always, g:half-above-median/poorer/home/none/richer/always, g:half-above-median/poorer/spread/none/none/never, g:half-above-median/poorer/spread/none/richer/never, g:least/parent/spread/kin/none/never, g:never/kin/spread/none/none/never; patches of 5% of the world; places 1; in a world of g:least/kin/spread/poorer/strangers/never; settled for 100.
> - **resident 7: g:half-above-median/poorer/home/none/richer/always** — 14 trials: worlds `B1-30000-b1209a-s3019`, `B1-30000-b5a76a-s3051`; at iteration 3,000; strategies g:half-above-median/all/spread/kin/strangers/never, g:half-above-median/kin/weakest/poorer/none/always, g:half-above-median/poorer/spread/none/none/never, g:half-above-median/poorer/spread/none/richer/never, g:least/kin/spread/poorer/strangers/never, g:least/parent/spread/kin/none/never, g:never/kin/spread/none/none/never; patches of 5% of the world; places 1; in a world of g:half-above-median/poorer/home/none/richer/always; settled for 100.
> - **resident 8: g:least/parent/spread/kin/none/never** — 14 trials: worlds `B1-30000-b1209a-s3019`, `B1-30000-b5a76a-s3051`; at iteration 3,000; strategies g:half-above-median/all/spread/kin/strangers/never, g:half-above-median/kin/weakest/poorer/none/always, g:half-above-median/poorer/home/none/richer/always, g:half-above-median/poorer/spread/none/none/never, g:half-above-median/poorer/spread/none/richer/never, g:least/kin/spread/poorer/strangers/never, g:never/kin/spread/none/none/never; patches of 5% of the world; places 1; in a world of g:least/parent/spread/kin/none/never; settled for 100.
>
> To play these trials again: `python3 gol_lab.py run E88`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each writes its settings and engine beside its result, in `GraphOfLifeRuns/<trial>/meta.json` and `result.json`.
<!-- /runs -->

## Where to go next

- [A hundred rules in one world](a-hundred-rules-in-one-world.md): where the
  eight come from.
- [Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md):
  why a rule that nothing invades would matter.

## How this was made

The trials are written by `research/strategies/e88_pick.py`, which ranks
the rules from `research/strategies/e84.json` and `e85.json` and draws the
two worlds ([seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") 88). The [lab](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") plays each pair as an `invasion` trial
(`gol_trial.py`): `gol_strategies.fill` gives every agent the resident,
`gol_strategies.plant` the patch. `research/strategies/e88.py` reads the
results and the thesis; it was written before any pair was played.

## How our view changed

- **12 December 2026.** Planned, with its thesis, before any pair was played.

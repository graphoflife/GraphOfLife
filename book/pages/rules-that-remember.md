# Rules that remember

> [!question] Questions of this page
> - What can a [brain](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") see of the past, and what can it be given?
> - Do rules that remember the last [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") beat rules that see only the world as it stands?

## In short

A brain sees the world as it stands: its [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes."), its [neighbours](the-world.md#the-network "An agent joined to another by a connection.")' tokens and
links, and [messages](rules-in-detail.md#messages "Numbers an agent writes to itself and to each neighbour every phase, which their brains read."). Its only memory is the message it writes to itself
([What a brain can compute](what-a-brain-can-compute.md)). Three new
[settings](settings.md), the senses, give it more: which phase it is and its
own age (`sense_time`); the last game, as its [node](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") lived it (`sense_last_game`);
and the last gifts (`sense_gifts`). All three are off by default, so every
world played so far stays as it was. Experiment 85 asks whether memory helps,
first among rules written by hand: the hundred rules of the grammar
([A hundred rules in one world](a-hundred-rules-in-one-world.md)) share each of
Experiment 84's twelve worlds with a hundred rules that read the last game.
It is step 3 of the plan of 10 December 2026 (`research/plan-2026-12-10.md`,
Track B 3 and 4).

## The senses

| setting | what a brain sees besides | rows |
|---|---|---|
| `sense_time` | a flag, set in the game and not in reproduction; its own age in [iterations](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") | 2 |
| `sense_last_game` | its tokens before the last game; for each neighbour, what the neighbour staked on its node, what it staked on the neighbour's, whether the neighbour took its node, whether it took the neighbour's | 5 |
| `sense_gifts` | for each neighbour, what each gave the other in the last reproduction (needs `allow_gifting`) | 2 |

Amounts are seen as tokens are, log-scaled. The memory is kept by the node,
as its tokens are: a node that was taken keeps what happened to it, though its
brain is now the winner's. Each sense adds inputs, so a brain of a world with a
sense cannot play in a world without it. They are in the New simulation
dialog, on a tab of their own, Senses.

## Five ways of staking that remember

The rules that remember are drawn from the grammar's parts, as the first
hundred were, with five new ways of staking in place of the five old ones:

| way of staking | what it does |
|---|---|
| echo | on each stranger what that stranger staked on its node, its own tokens at home (tit for tat, in proportion) |
| grudge | everything on the stranger that staked most on its node; else at home |
| forgive | as echo, but only on a stranger that took its node: a stake that failed is forgiven |
| stay-or-shift | where its tokens did not fall since before the last game, it stakes as it staked then; where they fell, it shifts: if it kept most at home, on the weakest stranger it can take, else all at home (win-stay, lose-shift) |
| bully | on the weakest stranger it can take that did not stake on its node; else at home |

Every part but the stake is shared in the same numbers by both hundreds: each
way of breeding by 25 rules of each, and so on. So the two hundreds differ
only in how they stake. A child counts as a fall in tokens for stay-or-shift,
since its tokens before the game and now are all it sees.

## Experiment 85: how it is played

<!-- experiment E85 -->

The same twelve worlds as Experiment 84, each dealt at the same kept world
with the same two [seeds](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world."), and played the same 500 iterations, now under
`sense_last_game`. The setting only adds what a brain sees, and every brain is
a rule here, so the rules of the grammar play as they did in Experiment 84,
among other rules. Two hundred rules, so a rule starts with about 4 agents in
the smallest world and 69 in the largest. The trials are made by
`python3 research/strategies/e85_pick.py`; the [lab](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") estimates about nine hours
on two workers.

## What we expect

**For memory.** A raider among rules that remember meets its stake returned,
so raiding should pay less, and the rules that echo or hold a grudge should
keep their nodes.

**Against.** The memory is one game long and sees only stakes and takings.
Every way of staking that remembers stays at home when nothing happened, so in
a calm world they are turtles. And if, as Experiment 84 guesses, breeding
decides more than staking, the two hundreds will end about even.

<!-- thesis E85 -->
> [!quote] The thesis of Experiment 85, written down before any of its runs existed
> **The claim.** When the hundred rules of the grammar share a world with a hundred rules that remember the last game, the rules that remember end with most of the world.
>
> **Why it would be so.** A rule that remembers can answer whoever staked on its node, so a raider among rules that remember meets its stake returned; and a rule that remembers stakes where its tokens did not fall before, or on a neighbour that did not stake on it. A rule that does not remember answers only the world as it stands. Against this: the memory is one game long, kept by the node, and blind to everything but stakes and takings; the two hundred share every other part (how a rule breeds, links, gives, cuts and revolts) in the same numbers, so only the way of staking differs, and in Experiment 84's worlds the way of staking may matter less than breeding; every way of staking that remembers stays at home when nothing happened, so in a calm world they are turtles; and with two hundred rules a rule starts with about 4 to 69 agents, so chance may decide much.
>
> **It holds if:** Experiment 84's twelve worlds of round 3, each dealt at the same kept world with the same two seeds and played the same 500 iterations (or until one rule or none is left), now under sense_last_game (which only adds what a brain sees; every brain is a rule here): every agent given one of two hundred rules, the hundred of gol_strategies.GRAMMAR and the hundred of gol_strategies.MEMORY (the grammar's parts, with five ways of staking that read the last game: echo, grudge, forgive, stay-or-shift, bully, each used by twenty rules), in equal numbers. At its end, the hundred that remember hold a share of the agents; a world's share is the mean of its two deals (a deal that died counts as nought). The thesis holds if that share is above one half in at least 9 of the 12 worlds.
>
> **It fails if:** The share of the rules that remember is below one half in 4 or more of the 12 worlds. Reported beside it, with no line drawn: the share of each way of staking over time, the five of the grammar and the five that remember, pooled and world by world; the same for every other part; how much of the variation in the rules' end shares each part explains; the leading rule of each deal; whether the rules of the grammar end in the same order as in Experiment 84's deals of the same world and seed; whether the two deals of one world agree; and the world's agents and links over time.
<!-- /thesis -->

<!-- runs E85 -->
> [!info]- The trials behind this page
> **24 trials**, ecologies: the world of one era, its agents dealt many strategies written by hand in equal numbers, and every strategy's agents counted every tenth iteration; each plays 500 iterations, from a world another run kept in its archive.
>
> - **world 91 (B1-30000-42d88d-s3091), dealt at 3,000** — 2 trials: worlds `B1-30000-42d88d-s3091`; at iteration 3,000; with sense_last_game; seeds 8,401, 8,402.
> - **world 41 (B1-30000-965f1e-s3041), dealt at 3,000** — 2 trials: worlds `B1-30000-965f1e-s3041`; at iteration 3,000; with sense_last_game; seeds 8,401, 8,402.
> - **world 19 (B1-30000-b1209a-s3019), dealt at 3,000** — 2 trials: worlds `B1-30000-b1209a-s3019`; at iteration 3,000; with sense_last_game; seeds 8,401, 8,402.
> - **world 51 (B1-30000-b5a76a-s3051), dealt at 3,000** — 2 trials: worlds `B1-30000-b5a76a-s3051`; at iteration 3,000; with sense_last_game; seeds 8,401, 8,402.
> - **world 47 (B1-30000-10c9f1-s3047), dealt at 3,000** — 2 trials: worlds `B1-30000-10c9f1-s3047`; at iteration 3,000; with sense_last_game; seeds 8,401, 8,402.
> - **world 63 (B1-30000-924e70-s3063), dealt at 3,000** — 2 trials: worlds `B1-30000-924e70-s3063`; at iteration 3,000; with sense_last_game; seeds 8,401, 8,402.
> - **world 56 (B1-30000-43985b-s3056), dealt at 3,000** — 2 trials: worlds `B1-30000-43985b-s3056`; at iteration 3,000; with sense_last_game; seeds 8,401, 8,402.
> - **world 65 (B1-30000-ba3afe-s3065), dealt at 3,000** — 2 trials: worlds `B1-30000-ba3afe-s3065`; at iteration 3,000; with sense_last_game; seeds 8,401, 8,402.
> - **world 83 (B1-30000-0d7e0c-s3083), dealt at 3,000** — 2 trials: worlds `B1-30000-0d7e0c-s3083`; at iteration 3,000; with sense_last_game; seeds 8,401, 8,402.
> - **world 21 (B1-30000-4aff7d-s3021), dealt at 3,000** — 2 trials: worlds `B1-30000-4aff7d-s3021`; at iteration 3,000; with sense_last_game; seeds 8,401, 8,402.
> - **world 85 (B1-30000-801b34-s3085), dealt at 3,000** — 2 trials: worlds `B1-30000-801b34-s3085`; at iteration 3,000; with sense_last_game; seeds 8,401, 8,402.
> - **world 66 (B1-30000-dfd51b-s3066), dealt at 3,000** — 2 trials: worlds `B1-30000-dfd51b-s3066`; at iteration 3,000; with sense_last_game; seeds 8,401, 8,402.
>
> To play these trials again: `python3 gol_lab.py run E85`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each writes its settings and engine beside its result, in `GraphOfLifeRuns/<trial>/meta.json` and `result.json`.
<!-- /runs -->

## What happened

All 24 deals were played; none died out. The numbers are read by
`python3 research/strategies/e85.py` (`research/strategies/e85.json`).

### The thesis fails

The rules that remember held more than half of the agents in 2 of the 12
worlds (0.60 and 0.75), and less in 10; in 5 worlds they held nothing at
the end. Pooled over the 24 deals they held 0.25 of the agents, where half
were dealt. Remembering the last game, in these five ways, does not help a
rule; on the whole it costs.

### How each way of staking did

Each way of staking was dealt to a tenth of the rules. At the end:

| way of staking | remembers? | holds at the end | was dealt |
|---|---|---|---|
| spread in proportion to what each holds | no | 0.56 | 0.10 |
| at home while a stranger is richer, else on the weakest (cautious) | no | 0.11 | 0.10 |
| stay-or-shift | yes | 0.10 | 0.10 |
| echo | yes | 0.07 | 0.10 |
| forgive | yes | 0.05 | 0.10 |
| on the weakest it can take | no | 0.04 | 0.10 |
| at home; on the richest it can take | no | 0.02 each | 0.10 |
| bully | yes | 0.02 | 0.10 |
| grudge | yes | 0.01 | 0.10 |

Spreading the stakes, as in [Experiment 84](a-hundred-rules-in-one-world.md),
beats everything, now by more: five times its dealt share. Of the rules that
remember, stay-or-shift held its own and echo nearly did; grudge and bully,
which put everything on one stranger, did worst. What helps is not knowing
who staked on you but not betting everything on one node. The other parts
end as in Experiment 84: the rules that last breed half when richer than
the neighbours' [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") (0.57, dealt 0.25) and never revolt (0.70).

### The same worlds, different winners

Every part but the stake was shared by both hundreds in the same numbers,
and each world was dealt with Experiment 84's two seeds. Yet Experiment
84's leading rule led again in only 5 of the 24 deals, and in most it held
nothing. As in Experiment 84, one rule took most worlds (in 20 of 24 deals
one rule held more than half; in 9 it held them all), and which one depends
on who else is in the world. The kind of rule that wins repeats; the rule
does not. The same rule as in Experiment 84 led the most deals again: a
child of half when above the median, children linked to the poorer, stakes
spread, no gifts, links to the richer cut, never a revolt (5 of 24).

### What it means

Memory of the last game, as these rules use it, is not an advantage in
these worlds. The two worlds where the remembering rules held most (worlds
21 and 85) are a world that stayed mixed, where no rule held a fifth, and a
world one stay-or-shift rule took whole in one deal. Whether evolved brains
make better use of the sense is another question: `sense_last_game` is a
setting now, and round 4 draws it.

## Where to go next

- [A hundred rules in one world](a-hundred-rules-in-one-world.md): the same
  worlds with the hundred rules that do not remember.
- [Settings](settings.md#sense_time): the three senses in detail.

## How this was made

The senses are in `gol_config.py` (`input_layout`) and `GraphOfLife.py`
(`_inputs`, the memory in the checkpoint), tested in `tests/test_rules.py`
(`test_the_senses_show_the_last_game_and_gifts_as_they_were`, and every rule's
resume and conservation tests). The rules that remember are
`gol_strategies.MEMORY`, tested in `tests/test_engine.py`
(`test_the_rules_that_remember_stake_as_their_names_say`).

## How our view changed

- **11 December 2026, later: played and read.** The thesis fails: the rules
  that remember held more than half in 2 of 12 worlds, 0.25 pooled. Spread
  stakes win again; stay-or-shift is the best of the five that remember.
- **11 December 2026.** Planned, with its thesis, before any ecology was
  played.

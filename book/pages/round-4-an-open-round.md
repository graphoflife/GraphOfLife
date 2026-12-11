# Round 4: an open round of random worlds

> [!question] Questions of this page
> - In worlds drawn over every [setting](settings.md "One number or switch of a run's rules, fixed before it starts."), does any keep evolving, or does the gain of later [brains](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") always go to nothing?
> - Does a larger world evolve for longer?
> - Which settings, alone or in pairs, move what a world does?

## In short

Round 3 drew a hundred worlds over the settings the author chose in October
2026 ([A screen of random worlds](a-screen-of-random-worlds.md)). Since then
ten settings were added that no round has drawn: the senses, a fixed
network, [agent](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") islands, worlds without the [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone."), family pools and more. And
the worlds played at all are about one in a billion of the valid
combinations ([Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md)).
Round 4 draws them all (sampler 4, the open economy left out after
[Experiment 82](a-source-and-a-sink.md)), and tests the notebook's guess
there: in every combination, the gain of later brains goes to nothing, and
the lines of descent that last change no faster than chance.

At the author's word (11 December 2026), round 4 is an open round. Each
world draws its own size, from 30,000 to 50,000 [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes."), so that size
is read like any other setting. The worlds are played in the order of the
draw, one or two at a time, for as long as the author lets the [lab](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") play, and the
round is read whenever it is read, and again when more worlds have
finished. It is step 5 of the plan of 10 December 2026
(`research/plan-2026-12-10.md`, Track E; `research/round4/README.md`).

## How long a world plays

A world plays to [iteration](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") 1,000 at least. The recorded worlds say why: later
brains stopped beating earlier ones by about iteration 500 in round 3, and
the mean brain is half replaced within 500 to 1,000 iterations
([What the recorded worlds show](what-the-recorded-worlds-show.md)).

From then on it plays on, kept world by kept world (every 250 iterations),
while its lasting lines still change faster than chance gives them, up to
3,000. At each kept world the changes of the lines alive, summed over the
second half of the run so far, are set beside what the world's own rate of
changed births and changed nodes won gives them. Once they are no more, the
world has settled and ends itself (`gol_settle.py`; the Book tab says
"settled"). The reading costs nothing: the engine counts the lines as it
plays (`record_lines`).

A rule like this could stop a world too early, just before it took off. So
every tenth world plays to 3,000 whatever its lines do, and the round says
how often a world of these would have been stopped by the rule and then
gone on to change faster than chance.

[Experiment 83](do-brains-gain-early-everywhere.md) found brains of [B2](b1-and-b2.md "The second baseline: B1 with the rules that keep its network from breaking and its agents from staking or breeding themselves to death.")'s
worlds still gaining slowly at the end of long runs, so the worlds that
play to 3,000 are read at the larger distances too.

## Experiment 86: how it is played

<!-- experiment E86 -->

Sampler 4 draws every setting of the engine but a short list left out on
purpose (`gol_screen.SPACES[4]`): the numbers the walkthrough of October
2026 fixed, random decisions, the prototype's rules and the open economy.
Rare settings (no game, a fixed network, agent islands) are drawn one time
in ten. Each world draws its tokens in whole thousands from 30,000 to
50,000, each as likely, from a hash of its own, so its settings are drawn
exactly as they would be at any size. The round holds 899 worlds, as many
as one [seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") of the sampler gives; it will rarely be played to the end.

A world keeps a [frame](runs-and-records.md#what-a-run-records "A whole world as a run records it after one phase: every agent, its tokens and connections.") every 50th game, a whole world every 250 iterations,
and its lines counted by the engine. At 1,000, and at 2,000 and 3,000 for the
worlds that get there, its brains play those of 250 and 500 iterations
before, one coin a pair, in contests of 100 iterations. A world may take 8
hours at most.

<!-- thesis E86 -->
> [!quote] The thesis of Experiment 86, written down before any of its runs existed
> **The claim.** The guess of 10 December 2026 holds in round 4, read over the worlds finished whenever it is read: by iteration 1,000 a world's brains no longer beat their forerunners, and its lasting lines change no faster than chance gives them. Pooled over the worlds that live to iteration 1,000, the brains of 1,000 do not beat those of 750, and the lasting lines of iterations 500 to 1,000 change at most at the rate of chance; and neither reading grows with the size of the world, from 30,000 to 50,000 tokens.
>
> **Why it would be so.** The page Can open-ended evolution happen here at all? guesses that in every combination of the present settings the gain of later brains goes to nothing within a time that grows slowly with the size of the world, and that from then on the lasting lines change no faster than chance. Every world read so far agrees, but they are about one in a billion of the combinations, and ten settings added since round 3 were never drawn at random. Sampler 4 draws almost every setting, the open economy left out (Experiment 82 turned every open world to dust). On 11 December 2026 the author asked for larger worlds (30,000 tokens at least, 50,000 better), each drawing its own size so that size can be read as a setting, and for a round that runs as long as they like, read again whenever more worlds have finished. The worlds play in the order of the draw, so that those finished at any time are the first of it. A world plays to iteration 1,000 at least and then on, kept world by kept world, as long as its lasting lines still change faster than chance, up to 3,000 (gol_settle.py); every tenth world plays to 3,000 whatever its lines do, to measure how often that rule stops a world too early. It may be otherwise: a setting never drawn, a pair of them, or a larger world may give a world whose brains keep gaining for as long as it is played.
>
> **It holds if:** Each world that lives to iteration 1,000 is played in two pairs, 1,000 against 750 and 1,000 against 500, one coin a pair: two contests of 100 iterations with one deal of the two eras' brains, the sides in swapped places, in the later era's world; a coin's score is the later brains' share of the agents. Pooled over the worlds, each coin one value, a pair's score is the mean and its band two standard errors either side. The lines of iterations 500 to 1,000 are read from the counted lines (record_lines) between the kept worlds by research/atlas/linecard.py, version 3 (births and nodes won each at their own chance); they are read at 1,000, before any world can have ended itself, so the rule that ends worlds does not choose them. The thesis holds if 1,000 against 750 has a band that includes 0.5 or lies below it, the median line ratio is at most 1, and neither the coins nor the line ratios rise with the world's tokens (a rank correlation whose band of two standard errors includes 0 or lies below it). It is read first when 100 worlds have finished, and again whenever more have.
>
> **It fails if:** 1,000 against 750 has a band wholly above 0.5, or the median line ratio is above 1, or either reading rises with the world's tokens (a band wholly above 0). A single world whose coins favour its later brains, or whose line ratio is high, refutes nothing alone (one coin a pair is too little): the ten highest worlds by the sum of their two readings are played again in three fresh seeds and ten times longer (Track E 5), and a world whose later brains keep beating earlier ones in three seeds of three overrides the rest of the plan. Reported beside it, with no line drawn: every world's scorecard (health, lived, agents, ages, the mean brain held, the evolution tests), where each world ended and why, how often a world of the audit would have been stopped too early, and which settings move which reading (research/screen/effects.py).
<!-- /thesis -->

<!-- runs E86 -->
> [!info]- The worlds behind this page
> **899 worlds**, each with its settings drawn at random (sampler 4, round seed 4): B1's rules, changed as the draw says, at 30,000 to 50,000 tokens (each world draws its own, in whole thousands, each as likely), played for 1,000 iterations and then on, kept world by kept world, while its lasting lines change faster than chance, up to 3,000 (`gol_settle.py`) — or until the world dies out, or until 8 hours of playing have gone by: a world that slow stops as too slow.
>
> - **How a setting is drawn:** an on/off switch is on in half the worlds, and a choice among several options takes each equally often, but mixing at birth is on in one world of three, and a world without the game, on a fixed network or of islands is one world of ten each; a number keeps its default in three worlds of four, and otherwise takes one of a few levels; the size of a message and the number of noise inputs are 0 in one world of ten; a brain is of 16-bit or 32-bit numbers or of bits, of one, three or five hidden layers of 4, 16 or 50 units, tanh where it has numbers; a world has one founder per 50, 100 or 200 tokens at 10,000 tokens (`gol_screen.py`).
> - **Only where it can matter:** every rule of the game only with the game; links made, cut or paid for, gifts, mixing and the cull only on a network that changes; islands only with the game on such a network, and their switches only with islands; a search's steering and consent only with a search, messages before the game and the pooled self-message only with messages, coalitions only in the largest-stake game and what their tokens count for only with coalitions, a guard and pools only with stakes placed all at once, the rate of new families only with family pools, the sense of gifts only with gifts, the step a brain inherits only where a mutation is not a count of numbers and the brain is of numbers, the mate a parent and paying only with mixing, and where upkeep goes only with upkeep; a link kept by payment always holds a token, an unused link lapses after the game, after the reproduction where there is none, and never on a fixed network.
> - **The audit:** every world whose number is a multiple of 10 plays to 3,000 whatever its lines do, to measure how often the rule stops a world too early.
> - **In turn:** the worlds are played in the order of the draw, one at a time, for as long as the lab plays; the round is read over the worlds finished by then, which are always the first of the draw.
> - **Every world's settings:** `gol_plan.screen_draws("E86")` lists each world's number, seed and what was drawn for it.
>
> To make these worlds again: `python3 gol_lab.py run E86`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each run writes its settings, seed and engine version beside its frames, in `GraphOfLifeRuns/<run>/meta.json` and `provenance.json`.
<!-- /runs -->

## What it costs

From round 3's hundred worlds and the lab's cost model, a world of 30,000
tokens takes about 1.4 hours to iteration 1,000 and one of 50,000 about 2.3,
so two workers would play some twenty to thirty worlds a day. Since 12 December the round plays on one worker, so that the lab's other worker is free for the screens of new mechanisms ([Designing for open-ended evolution](designing-for-open-ended-evolution.md)). The author can give it both again at any time. A world needs about
0.6 GB on disk, mostly its kept worlds, so this computer's disk and the
external drive together hold about 200 worlds, roughly a week of play. The
lab pauses itself before a disk fills; after that, more worlds need room,
which is the author's to decide.

## Where to go next

- [Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md):
  the guess this round tests, and the proofs below it.
- [What the recorded worlds show](what-the-recorded-worlds-show.md): the
  scorecard every world of the round is read by.
- [A screen of random worlds](a-screen-of-random-worlds.md): rounds 1 to 3.

## How this was made

The draw is `gol_screen.py` (sampler 4, `tokens_of`), the order of play
`gol_lab._in_turn`, the rule that ends a world `gol_settle.py`, tested in
`tests/test_lab.py`
(`test_an_open_round_draws_each_world_its_size_and_plays_its_worlds_in_turn`,
`test_a_world_ends_itself_once_its_lines_change_no_faster_than_chance`).

## How our view changed

- **11 December 2026.** Planned, with its thesis, before any world was
  played. The plan of 10 December had four batches of 75 worlds of 10,000
  tokens and 1,000 iterations; the author asked for larger worlds, a length
  chosen well rather than fixed, and a round that runs as long as they like.
- **12 December 2026.** One worker instead of two, so that new mechanisms can be screened beside it.

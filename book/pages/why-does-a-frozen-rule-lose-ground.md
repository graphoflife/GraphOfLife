# Why does a frozen rule lose ground?

> [!question] Questions of this page
> - In Experiment 89 the raider, a rule written by hand and planted frozen, lost ground after [iteration](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") 500 in every place where it lived. Do the residents' new mutants catch a rule that cannot change?
> - Or would it lose ground just as well in a world where no [brain](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") changes at all?

## In short

In Experiment 89 ([Can evolution keep a good rule?](can-evolution-keep-a-good-rule.md))
the raider, planted frozen in a twentieth of a [B2](b1-and-b2.md "The second baseline: B1 with the rules that keep its network from breaking and its agents from staking or breeding themselves to death.") world, held a [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") 0.39
of the world's [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") by iteration 500. Then it lost ground in all 18 places
where it lived, down to 0.32 by iteration 1,000, while the same raider
planted as a brain that mutates went on to 0.63. A rule that cannot change
may be a target that the residents learn to beat, and that would be the
moving target an arms race needs. Experiment 90 plays the same 20 plantings
again with one change: no brain mutates. If the raider then holds its
ground, the residents' new mutants were what beat it. If it still loses
ground, something else does.

*Found, 17 December 2026:* the thesis fails, and the other way round. With
no brain mutating, the frozen raider took less (0.20 of the tokens at
iteration 500, against 0.39) and then lost nearly all of it, in every one of
the 15 places where it lived at iteration 500. It ended below its share with
[mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.") in all 18 places where the two differ. The residents need no new
mutant to push a frozen rule back: they grew back by selection among the
brains they already had, and their mutation held them back
([What Experiment 90 found](#what-experiment-90-found)).

## Why ask

The map ([What open-ended evolution needs here](what-open-ended-evolution-needs-here.md))
lists "something left to gain" among the conditions: no way of playing that
nothing beats, and a target that moves with the others. Experiment 89 showed
a rule that stopped changing losing ground to a world that did not stop. If
the residents' mutation is what moved the target, these worlds already have
what an arms race needs, and what they lack is the large step that the
raider was (a crowd, [Experiment 29](strategies-written-by-hand.md)). If it
is not, the frozen raider's fall says nothing about a moving target, and
question 9 of the map closes the other way.

## What could make it fall

Three causes would each make a frozen rule lose ground, and they predict
different things for Experiment 90:

- **The residents' new mutants.** A resident that mutates so that it copes
  better with the raider has more children, and its kind spreads. It might
  hold enough tokens that a raider next door can no longer take it, or send
  the raider's password and be taken for a teammate. The raider cannot
  answer. This is the Red Queen (Van Valen 1973). With mutation off, no such
  mutant appears, and the raider should hold its ground.
- **Selection among the residents as they are.** At iteration 2,000, worlds
  2 and 3 held 3,064 and 3,350 [agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") with 1,421 and 1,550 different brains,
  the commonest held by about one agent in 200 (the kept-world card,
  `research/atlas/keptcard.json`). Some of these brains may cope better with
  the raider already, and they can spread with no new mutant. With mutation
  off this still happens, so the raider should still lose ground, perhaps
  more slowly.
- **The raider's own spread.** The raider raids only strangers it can take.
  The more it spreads, the more of its [neighbours](the-world.md#the-network "An agent joined to another by a connection.") are teammates, and the
  fewer strangers next door are weak enough to take. Its gains could slow
  and turn whatever the residents do. With mutation off this happens too.

Experiment 90 separates the first cause from the other two. It does not
separate the second from the third. If it comes to that, planting the raider
among residents that all have one brain would, since then selection among
the residents has nothing to choose from.

## Experiment 90: how it is played

<!-- experiment E90 -->

The same 20 plantings as the frozen raider of
[Experiment 89](can-evolution-keep-a-good-rule.md#experiment-89-how-it-is-played):
worlds 2 and 3 of [Experiment 16](strategies-written-by-hand.md) as each
kept itself at iteration 2,000, ten places each, a patch of a twentieth of
the world given the raider's weights, frozen. The one change: the chance
that a brain mutates is 0 instead of B2's 0.2, so every child and every
agent after a [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") keeps its brain exactly. Nothing else differs: each place
starts from the same world, the same patch and the same [seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") as in
Experiment 89. Each plays 1,000 iterations, about four hours for the 20
trials on one worker, beside round 4.

<!-- thesis E90 -->
> [!quote] The thesis of Experiment 90, written down before any of its runs existed
> **The claim.** A frozen rule loses ground to the residents' new mutants. The raider, frozen, lost ground after iteration 500 in all 18 places of Experiment 89 where it was still alive; planted again in the same places with mutation switched off for every brain, it no longer does.
>
> **Why it would be so.** In Experiment 89 the frozen raider held a median 0.39 of the world's tokens at iteration 500 and 0.32 at iteration 1,000, less in 18 of the 18 places where it was alive at 500, while the same raider as an ordinary brain that changes went from 0.41 to 0.63. A rule that never changes is a target that stands still: any resident mutant that copes with it better, by keeping its tokens out of reach or by staking at home beside a raider, spreads, and the raider cannot answer (the Red Queen, Van Valen 1973). Against this: the fall may need no new mutant at all. The residents at planting already differ, and selection among them can raise the ones that cope better without any mutation; or the raider may hold itself back, since the more it spreads, the more of its neighbours are teammates it does not raid and the fewer strangers next door it can take.
>
> **It holds if:** Worlds 2 and 3 of Experiment 16 (B2-10000-s002 and -s003) as their archives keep them at iteration 2,000, the same ten places each as Experiment 89, the raider frozen (raider-weights) planted in a patch of a twentieth of the world exactly as there, with one change: no brain mutates (mutation_probability 0, so every child and every agent after a game keeps its brain). Each plays 1,000 iterations. The raider fell in a place if its share of the world's tokens at iteration 1,000 is below its share at iteration 500 (a raider gone by then holds none). The thesis holds if, of the places where the raider is alive at iteration 500, it fell in no more than half, and its share of the tokens at iteration 1,000 is above Experiment 89's in the same place in at least three quarters of the places where the two differ.
>
> **It fails if:** It fails if the raider fell in three quarters or more of the places where it is alive at iteration 500: then the fall needs no new mutant. Anything between is not shown, and so is a reading where the raider is alive at iteration 500 in fewer than three quarters of the places. Reported beside it, with no line drawn: both experiments' shares of the tokens and of the agents every 50 iterations, and the iteration at which each planting held the most tokens.
>
> **The condition it decides:** Something left to gain: a rule that stops changing should lose to a world that keeps changing, the moving target an arms race needs. Does it here, and is it the residents' mutation that moves the target? (What open-ended evolution needs here, question 9.)
>
> **The size expected:** If new resident mutants are what the raider loses to, it should hold its ground after iteration 500: about as many places rise as fall, against 18 of 18 falling in Experiment 89, and in most places it should end above Experiment 89's share. I expect the fall to shrink but not to vanish, since the residents at planting already differ and selection among them needs no mutation.
>
> **Worlds needed:** Twenty places, each paired with the same place of Experiment 89: the same world, the same patch and the same seed. If the fall needs new mutants, the change from 18 of 18 falling is large. A fair coin puts three quarters of 20 places one way about twice in a hundred tries (research/method/stats.py), so the paired line is a sign test at about 2%.
>
> **Controls:** Positive: Experiment 89's frozen raider, the same plantings with mutation on, already played. This experiment's reader (research/strategies/e90.py) was run on it first and finds what that experiment's own reader found, a fall in 18 of the 18 places where it was alive at iteration 500. Null: if mutation does not matter, each place ends as likely above Experiment 89's share as below it (the sign test). The switch itself: a small invasion with mutation off makes no new genotype, where the same planting with mutation on makes some (tests/test_lab.py).
>
> **Standing claims it also reads:** The map's question 9: why a frozen rule loses ground; The map's condition 'something left to gain': is there a moving target here, and what moves it.
>
> **What follows:** *Holds:* The residents answer a rule that stands still by mutation: in these worlds any rule that stops changing is caught, which is the moving target an arms race needs. Next: does the same hold among the world's own lines (a resident line frozen at its best against the rest), and can a mechanism keep both sides changing (Goal 2)? *Fails:* The fall needs no new mutant: selection among the residents as planted, or the raider's own spread, is enough. Next: tell those two apart, by planting the raider among residents that are all one brain, where selection has nothing to choose from. *Not shown:* Plant in ten more places of each world (places 11 to 20), or read the fall over a longer run.
<!-- /thesis -->

<!-- runs E90 -->
> [!info]- The trials behind this page
> **20 trials**, invasions: a patch of the world of one era given a strategy written by hand, and its agents counted after every iteration; each plays 1,000 iterations, from a world another run kept in its archive.
>
> - **the raider, frozen, where no brain mutates** — 20 trials: worlds `B2-10000-s002`, `B2-10000-s003`; at iteration 2,000; strategies raider-weights; patches of 5% of the world; places 1 to 10, every 1; with mutation_probability = 0.
>
> To play these trials again: `python3 gol_lab.py run E90`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each writes its settings and engine beside its result, in `GraphOfLifeRuns/<trial>/meta.json` and `result.json`.
<!-- /runs -->

## How it will be read

The reader, `research/strategies/e90.py`, was written before any trial was
played and run first on Experiment 89's frozen raider, the positive control.
It finds what that experiment's own reader found: of the 18 places where the
raider was alive at iteration 500, it fell in all 18, from a median 0.390 of
the world's tokens to 0.316. A fair coin gives 18 of 18 about four times in
a million tries.

For Experiment 90 it counts the places where the raider fell from iteration
500 to 1,000, and compares each place's share at iteration 1,000 with
Experiment 89's in the same place. If mutation does not matter, each place
is as likely to end above Experiment 89 as below it, so the number of places
above is a fair coin's (the sign test). Beside the reading, with no line
drawn: both experiments' shares every 50 iterations, and when each planting
held the most tokens.

## What Experiment 90 found

Read on 17 December 2026, all 20 trials played
(`research/strategies/e90.py`, which writes `research/strategies/e90.json`).

**The thesis fails.** The raider was alive at iteration 500 in 15 of the 20
places, exactly the three quarters the reading needs, and it fell in all 15:
from a median 0.20 of the world's tokens to 0.003 at iteration 1,000. A fair
coin gives 15 of 15 about three times in 100,000 tries. The fall needs no
new mutant.

**Without mutation it fell further, not less.** The thesis expected the
raider to end above Experiment 89's share. Read after the trials were seen:
it ended below it in every place where the two experiments ended apart, 18
of 18. In the other two, places 6 and 8 of world 3, it died out in both. A
fair coin gives 18 of 18 about four times in a million tries.

| | Experiment 90, no brain mutates | Experiment 89, brains mutate |
|---|---|---|
| alive at iteration 500, of 20 places | 15 | 18 |
| fell from 500 to 1,000, of those | 15 | 18 |
| share of the tokens at 500 (median of those) | 0.20 | 0.39 |
| share of the tokens at 1,000 (median of those) | 0.003 | 0.32 |
| died out by iteration 1,000, of 20 | 11 | 2 |
| held the most tokens at iteration (median of 20) | about 290 | 451 |

The raider took less from the start. Counting a raider that is gone as
holding none, the median place held 0.13 of the tokens at iteration 100
(0.16 with mutation) and 0.20 at iteration 200 (0.29). There it stopped
growing. From about iteration 500 it lost what it had, and by iteration 900
the median place held 0.008. Five raiders died out early, all in world 3
(iterations 282 to 365), and six late (835 to 979).

**The residents came back.** In both experiments the raider first took
agents from the residents, every agent that is not the raider's: by
iteration 250 they were down from a median 3,047 to 2,136 without mutation
and to 1,489 with it. With mutation they stayed there (1,503 at iteration
1,000). Without it they grew back: 2,858 at iteration 750, and 3,663 at
1,000 in the nine places where the raider was still alive.

There the whole world ended larger and more even than it had been with its
brains mutating. In world 2, all five places ended with 3,874 to 4,405
agents, where in its last 1,000 iterations before the planting, with brains
mutating and no raider, it held 3,000 to 3,751. In world 3, one place of
four did (3,990, against at most 3,603). The richest agent held 16 to 31
tokens, against a median of 41 and 42 in those 1,000 iterations, and 26 to
66 at the end of Experiment 89.

**What this says about the three causes** ([above](#what-could-make-it-fall)):

- *The residents' new mutants* are not needed. With none, the raider fell
  in every place where it lived.
- *The raider's own spread* does not explain the fall. Without mutation the
  raider spread half as far (0.20 of the tokens at iteration 500, against
  0.39) and fell much further.
- *Selection among the residents as they are* is the cause that fits. With
  no new brain, the residents grew back and pushed the raider out.

Why mutation helped the raider is not shown here. One explanation fits. In
B2 one child in five gets a changed brain. If most changes make a brain play
worse, the residents carry a load of worse players, and their best brains
keep being diluted. The frozen raider's children are all exact copies of a
good rule, so it carries no such load. With mutation off, selection among
the residents works undiluted. The world's own numbers fit this: with no
brain mutating, the world grew larger and more even than it ever was while
its brains mutated. Two tests would tell. Play the worlds on with mutation
off and with it on and no raider: do they grow without it? And plant the
raider at half and double B2's chance of a change: does its share rise with
the chance?
*18 December 2026:* both tests planned, as Experiments 91 and 92
([Does mutation hold the residents back?](does-mutation-hold-the-residents-back.md)).

What follows:

- What the design card said for this outcome stands: the fall needs no new
  mutant. Of the two causes that remained, selection among the residents
  fits and the raider's own spread does not. Planting the raider among
  residents that all have one brain, where selection has nothing to choose
  from, would test this directly.
- Question 9 of the map closes the other way. A frozen rule loses ground
  here to selection sorting the variety a world already has, not to a target
  that new mutants move. These two experiments show no arms race.
- Experiment 89's evolving raider still gained (from 0.41 of the tokens to
  0.63) while the frozen one fell. Its line changed with the residents, but
  whether its mutants mend a weakness of the rule, or follow residents that
  selection keeps sorting, is not read yet.

## Where to go next

- [Can evolution keep a good rule?](can-evolution-keep-a-good-rule.md):
  Experiment 89, where the frozen raider lost ground.
- [Strategies written by hand](strategies-written-by-hand.md): the raider.
- [What open-ended evolution needs here](what-open-ended-evolution-needs-here.md#what-is-asked-next):
  question 9, which this answers, and question 10, which it raises: does
  mutation hold the residents back?
- [Does mutation hold the residents back?](does-mutation-hold-the-residents-back.md):
  Experiments 91 and 92, the two tests of question 10.

## How this was made

The trial is `invasion` in `gol_trial.py`, with the world's rules changed for
the trial (`rules`). Since 17 December 2026 a trial may change how often its
brains mutate as well as its mechanics (`gol_strategies.TRIAL_PARAMETERS`).
A test checks that a small world with mutation off makes no new [genotype](measuring-evolution.md#genotypes-families-and-the-common-ancestor "The identity of a brain: a number that a copy keeps and a change replaces, and that remembers the genotype it came from."),
where the same world with mutation on makes some (`tests/test_lab.py`). The
plan is `book/experiments/E90.json`. The reader is `python3
research/strategies/e90.py`, which writes `research/strategies/e90.json`.
What it reads after the trials were seen is marked so in the script: the
world around the raider, from each trial's own record, while the trial
lasted; and worlds 2 and 3 with their brains mutating and no raider over the
1,000 iterations before the planting, from their runs' records.

Sixteen of the trials were first played on another Python by mistake:
3.11.14 with numpy 2.3.4, where the [lab](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.")'s is 3.12.3 with numpy 2.5.1.
They were set aside (`GraphOfLifeRuns/.archive/2026-12-17-python3.11`), and
the lab played every trial again on its own Python. All 16 records were the
same, row for row. These library versions do not change a trial. The
reader checks this whenever the set-aside trials are on the machine.

## How our view changed

- **17 December 2026.** Planned, with its thesis and its design card, before
  any trial was played. The reader was written first and checked on
  Experiment 89's frozen raider.
- **17 December 2026, evening.** Read: the thesis fails. Read beside it
  after the trials were seen: without mutation the raider ended below its
  share with mutation in all 18 places where the two differ, the residents
  grew back, and the world grew larger and more even than it was with its
  brains mutating. Selection among the residents as they are fits the fall;
  the raider's own spread does not.

## References

- Van Valen, L. (1973). A new evolutionary law. *Evolutionary Theory* 1, 1–30.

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

## Why ask

The map ([What open-ended evolution needs here](what-open-ended-evolution-needs-here.md))
lists "something left to gain" among the conditions: no way of playing that
nothing beats, and a target that moves with the others. Experiment 89 showed
a rule that stopped changing losing ground to a world that did not stop. If
the residents' [mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.") is what moved the target, these worlds already have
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

## Where to go next

- [Can evolution keep a good rule?](can-evolution-keep-a-good-rule.md):
  Experiment 89, where the frozen raider lost ground.
- [Strategies written by hand](strategies-written-by-hand.md): the raider.
- [What open-ended evolution needs here](what-open-ended-evolution-needs-here.md):
  question 9, which this answers.

## How this was made

The trial is `invasion` in `gol_trial.py`, with the world's rules changed for
the trial (`rules`). Since 17 December 2026 a trial may change how often its
brains mutate as well as its mechanics (`gol_strategies.TRIAL_PARAMETERS`).
A test checks that a small world with mutation off makes no new [genotype](measuring-evolution.md#genotypes-families-and-the-common-ancestor "The identity of a brain: a number that a copy keeps and a change replaces, and that remembers the genotype it came from."),
where the same world with mutation on makes some (`tests/test_lab.py`). The
plan is `book/experiments/E90.json`. The reader is `python3
research/strategies/e90.py`, which writes `research/strategies/e90.json`.

## How our view changed

- **17 December 2026.** Planned, with its thesis and its design card, before
  any trial was played. The reader was written first and checked on
  Experiment 89's frozen raider.

## References

- Van Valen, L. (1973). A new evolutionary law. *Evolutionary Theory* 1, 1–30.

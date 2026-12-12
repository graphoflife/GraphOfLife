# Can evolution keep a good rule?

> [!question] Questions of this page
> - Planted as a [brain](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") that is copied and changed like every other, does a rule that wins stay a rule that wins?
> - Or does [mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.") take it apart faster than selection can hold it?

## In short

A rule written by hand, the raider, takes evolved [B2](b1-and-b2.md "The second baseline: B1 with the rules that keep its network from breaking and its agents from staking or breeding themselves to death.") worlds from a patch of
a twentieth of their [agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions."), and twelve units of a brain play it
([What a brain can compute](what-a-brain-can-compute.md)). But every planting
so far kept it frozen: it never changed. Experiment 89 plants the same
weights as an ordinary brain, which mutates when it is copied, and follows
its whole line. If the line still plays the raider after 1,000 [iterations](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game."),
evolution can keep good play once it has it, and what it lacks is a way
there. If the rule melts, mutation outruns selection in B2, a [candidate](one-iteration.md#phase-1-reproduction "An agent itself and each of its neighbours, the ones its brain looks at when it decides.") rung
for [the proof page](can-open-ended-evolution-happen-here.md).

## Why ask

The map ([What open-ended evolution needs here](what-open-ended-evolution-needs-here.md))
lists heredity and "selection sees differences" among the conditions, and
the lines reading finds that lasting lines change about as often as chance
gives them in every recorded world. That can mean two things. Selection may
see nothing worth keeping, or the lines reading may not see what selection
keeps. A rule known to win settles which: if selection keeps anything, it
keeps this.

What argues against it was measured before. In B2 one mutation changes a
third to two thirds of what a brain decides, and cost a line about a third of
its copies within three iterations
([Are mutants as fit as their parents?](are-mutants-as-fit-as-their-parents.md)).
The raider also needs a password shared with its teammates: a mutant that
forgets it raids its own team. Where mutants are made faster than selection
removes them, a good sequence melts away; in chemistry and virology this is
the error threshold (Eigen 1971).

## How the line is followed

The trial plants the raider's weights in a patch as one new [genotype](measuring-evolution.md#genotypes-families-and-the-common-ancestor).
Its line is every genotype that descends from it. A genotype made in a phase
of an iteration comes from one alive when the phase began, so the trial looks
at every brain after each phase and adds any whose parent genotype is in the
line; none is missed. A test plants a whole world this way, and every brain
alive later must be in the line; following it must leave the world's play
exactly as it is without (`tests/test_lab.py`).

Every 50 iterations the trial asks each genotype of the line 200 questions:
situations drawn from the world at planting, each an agent's inputs. A
genotype agrees with the planted brain in a situation when it gives the
child the same number of [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") and puts its first stake on the same
candidate. In the one planting played to try the trial (world 2, place 1,
30 iterations), the line held 193 genotypes by iteration 30, and their
agreement was 0.93, 0.88 and 0.85 after 10, 20 and 30 iterations.

## Experiment 89: how it is played

<!-- experiment E89 -->

Worlds 2 and 3 of [Experiment 16](strategies-written-by-hand.md), at the
world each kept at iteration 2,000, ten places each. In every place a patch
of a twentieth of the world is planted three ways: the raider frozen, the
raider as a brain that evolves, and a resident's brain planted the same way
as the control. Each plays 1,000 iterations, about 13 hours for the 60
trials on one worker, after Experiment 88.

<!-- thesis E89 -->
> [!quote] The thesis of Experiment 89, written down before any of its runs existed
> **The claim.** Evolution keeps a good rule. The raider set by hand into the weights of a B2 brain, planted as an ordinary brain that is copied and changed like every other, takes hold about as often as the same raider frozen, and where it takes hold its line still decides mostly as the raider after 1,000 iterations.
>
> **Why it would be so.** A rule that wins should be held by selection: a mutant that plays worse loses its nodes, and the lines that last are the ones that kept the rule (purifying selection). The raider is such a rule: frozen, a patch of a twentieth of a world took hold in 12 of 20 places in worlds 2 and 3 of Experiment 16 (Experiment 29), and twelve units of a brain play it (What a brain can compute). Against this: in B2 one mutation changes a third to two thirds of what a brain decides and cost a line about a third of its copies within three iterations (Are mutants as fit as their parents?), every copy may mutate, and the raider's play needs a password shared with its teammates, so a mutant that forgets it raids its own team. Where mutants are made faster than selection can remove them, a good rule melts away (the error threshold, Eigen 1971). In one planting played to try the trial (world 2, place 1), the line's agreement with the planted raider was 0.93, 0.88 and 0.85 after 10, 20 and 30 iterations.
>
> **It holds if:** Worlds 2 and 3 of Experiment 16 (B2-10000-s002 and -s003) as their archives keep them at iteration 2,000, ten places each, a patch of a twentieth of the world planted three ways in each place: the raider frozen (raider-weights, as Experiment 29 planted rules); the raider as an ordinary brain of one new genotype that copies and changes (evolve); and a resident's brain planted the same way (the control). Each plays 1,000 iterations. A planting's line is every genotype descending from the planted one. A planting takes hold when, at iteration 1,000, its line (or the frozen raider) is alive and holds more agents than the patch began with and more than the evolving resident planted in the same place. Agreement: in 200 situations drawn from the world at planting, the share in which a genotype of the line decides as the planted brain (the child's tokens and the first stake's place), averaged over the line's agents. The thesis holds if the evolving raider takes hold in no fewer than three places less than the frozen raider, and in at least half of the places where it takes hold its agreement at iteration 1,000 is 0.5 or more.
>
> **It fails if:** It fails if the evolving raider takes hold in four or more places fewer than the frozen raider, or takes hold nowhere, or its agreement at iteration 1,000 is below 0.5 in more than half of the places where it takes hold. Reported beside it, with no line drawn: the share of the world each way holds every 50 iterations; agreement and the number of genotypes of each evolving line every 50 iterations; how agreement falls for the resident's line, which carries no rule written to win.
>
> **The condition it decides:** Heredity and selection sees differences: can selection hold a rule that wins against the mutation B2 gives every copy? (What open-ended evolution needs here.)
>
> **The size expected:** From Experiment 29, the frozen raider takes hold in about 12 of 20 places (at 300 iterations). From the trial's first 30 iterations, agreement falls by about 0.05 every 10 iterations at first; unless selection stops the fall, little of the rule is left by iteration 1,000. I expect the fall to level off if selection holds anything, and the evolving raider to take hold in fewer places than the frozen one.
>
> **Worlds needed:** Twenty places a way, paired: the three ways of a place start from the same world and the same patch. Taking hold is a yes or no in each place; in Experiment 29 replays of the same plantings lost one in four to chance, so a difference of four places in twenty is the smallest this can tell from chance.
>
> **Controls:** Positive: the frozen raider in the same places, what the rule does when nothing changes it. Null: a resident's brain planted as an ordinary brain in the same places, a line with no rule written to win: how often a planted line grows by chance, and how fast its agreement with its planted brain falls by mutation alone. The trial's line counting is checked on a world planted whole, where every later brain must be in the line (tests/test_lab.py).
>
> **Standing claims it also reads:** The proof page's candidate rung: mutation outruns selection (an error threshold) in B2; The map's question 2, can evolution keep a good rule.
>
> **What follows:** *Holds:* Evolution can keep good play once it has it; what it lacks is a way there (a crowd, Experiment 29). Next: mechanisms that make crowds of kin (Goal 2). *Fails:* In B2 mutation outruns selection for a rule that needs teammates: a candidate rung for the proof page, and the case for a mutation size that is itself inherited, which waits for the author's word. *Not shown:* If the frozen raider takes hold in fewer than 8 of 20 places by iteration 1,000, the comparison is too weak: plant in more places.
<!-- /thesis -->

<!-- runs E89 -->
> [!info]- The trials behind this page
> **60 trials**, invasions: a patch of the world of one era given a strategy written by hand, and its agents counted after every iteration; each plays 1,000 iterations, from a world another run kept in its archive.
>
> - **the raider, frozen** — 20 trials: worlds `B2-10000-s002`, `B2-10000-s003`; at iteration 2,000; strategies raider-weights; patches of 5% of the world; places 1 to 10, every 1.
> - **the raider, evolving** — 20 trials: worlds `B2-10000-s002`, `B2-10000-s003`; at iteration 2,000; strategies raider-weights; patches of 5% of the world; places 1 to 10, every 1; planted as a brain that is copied and changes, its whole line counted.
> - **a resident, evolving** — 20 trials: worlds `B2-10000-s002`, `B2-10000-s003`; at iteration 2,000; strategies resident; patches of 5% of the world; places 1 to 10, every 1; planted as a brain that is copied and changes, its whole line counted.
>
> To play these trials again: `python3 gol_lab.py run E89`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each writes its settings and engine beside its result, in `GraphOfLifeRuns/<trial>/meta.json` and `result.json`.
<!-- /runs -->

## Where to go next

- [Strategies written by hand](strategies-written-by-hand.md): the raider,
  and Experiment 29, where it needed a crowd.
- [What a brain can compute](what-a-brain-can-compute.md): the raider in a
  brain's weights.
- [What open-ended evolution needs here](what-open-ended-evolution-needs-here.md):
  the question this answers.

## How this was made

The trial is `invasion` with `evolve` in `gol_trial.py` (the class `Line`),
the plan `book/experiments/E89.json`; the raider's weights are
`gol_strategies.raider_weights`.

## How our view changed

- **12 December 2026.** Planned, with its thesis and its design card, before
  any trial was played.

## References

- Eigen, M. (1971). Selforganization of matter and the evolution of
  biological macromolecules. *Naturwissenschaften* 58, 465–523.

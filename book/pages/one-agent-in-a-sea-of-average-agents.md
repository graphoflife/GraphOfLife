# One agent in a sea of average agents

> [!question] Questions of this page
> - In a world where every [agent](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") decides as the crowd does, can one agent
>   with a [brain](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") of its own do better?
> - Can it draw [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") from the crowd without running dry or being cut off,
>   and can its line spread, by its children or by the nodes it takes?
> - Is the brain whose line won in a world better than the crowd, or only
>   luckier?
> - What would the experiment need, and what would it cost?

## In short

This page is a plan that has not been played: a draft for the author, written
on 9 November 2026. It takes the sea of
[Brains replaced by their average](brains-replaced-by-their-average.md): a
world of round 3 played on with every agent answering every look with a brain
drawn afresh from the world's own, so that nobody is anyone in particular.
Into the sea it plants one agent, a leaf holding the sea's [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") tokens, with
a brain of its own that never changes and that its children and the nodes it
takes inherit. Four plantings are made at the same places and moments: a
marked agent of the sea, whose heirs keep deciding as the sea does, which is
chance alone; a brain of the sea itself; the brain of the world's main line;
and a brain of the world's future. Biologists ask this as whether a rare type
can invade, physicists as a small system in touch with a reservoir. The draft
thesis: no brain gains by being an individual, and none takes hold in more
than one planting in ten. It needs the sea, a few additions to the invasion
test, and at most about 60 worker-hours (20 hours on three workers) for the
three fastest worlds
([What a simulation costs](runs-and-records.md#what-a-simulation-costs)).

> [!quote] Draft thesis (to be fixed before any run)
> **Claim.** In a sea of a world's average, no brain gains by being an
> individual with heirs. Planted alone as a leaf holding the sea's median
> tokens, a brain of the sea itself, the brain of the world's main line and a
> brain of the world's future each leave a line that lives no longer and grows
> no larger than the line of a marked agent of the sea planted in the same
> place at the same moment; and none takes hold in more than one planting in
> ten.
>
> **Why.** A lone planting has never taken hold in the notebook: not one of 30
> lone raiders, though a hundred raiders together took hold 4 times in 20, and
> not one of 20 lone residents was even alive 300 [iterations](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") later
> (Experiment 29). In these worlds 62% to 77% of the nodes change hands in a
> [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone."), so a lone brain's line is ended or spread by chance long before a
> small advantage shows. The sea is the mixture of the world's own brains,
> which evolved among one another, so none should do much better against it
> than it does itself; and the main line won among 11 to 263 effective
> ancestors, where chance more than merit decides.
>
> **Confirm.** In all but at most one of the worlds whose sea lives, for each
> of the three brains, over its 30 plantings, each paired with the marked agent
> planted in the same place at the same moment: (1) its presence does not
> exceed the marked agent's by more than chance allows: flipping the signs of
> the 30 paired differences 10,000 times, at least one time in twenty gives a
> total as large as the one found (a one-sided [permutation test](statistics.md#permutation-tests "Whether a difference could be chance, found by shuffling which world belongs to which condition."), *p* ≥ 0.05);
> and (2) it takes hold in at most 3 of its 30 plantings.
>
> **Refute.** In two or more worlds, a brain's presence beats the marked
> agent's (*p* < 0.05), or the brain takes hold in more than 3 of 30. Then
> being an individual pays in a sea of the average, and the brain that does
> it shows what evolution, or luck, put into it.

The full draft, with the rules or brains it would build, the experiment, what
has to be built first and what it would cost, is in the notebook's history:
`git show 9ec755d:book/pages/one-agent-in-a-sea-of-average-agents.md`.

## Where to go next

- [Brains replaced by their average](brains-replaced-by-their-average.md): the
  ladder whose fourth way makes the sea.
- [The invasion test](measuring-evolution.md#the-invasion-test): how a strategy
  is planted, and how to read what it does.
- [How large a crowd a raider needs](strategies-written-by-hand.md#how-large-a-crowd-a-raider-needs):
  why one raider never takes hold and a hundred can.
- [Vacuum and matter](physical-inspiration.md#vacuum-and-matter): the sea as
  a vacuum, and what a lasting thing in it would mean.


## How our view changed

- **11 November 2026.** Shrunk to its questions, one paragraph and its draft
  thesis, as the owner approved in a review of the whole notebook: a plan not
  yet chosen need not carry its whole draft. The full draft is in the
  notebook's history, as the note above says, and nothing of it is lost.

<!-- turns -->
---

← [What a brain can compute](what-a-brain-can-compute.md) · [Strategies written by hand](../README.md#strategies-written-by-hand) · [The best rules two at a time](the-best-rules-two-at-a-time.md) →

**Also about:** [Space and dimension](../README.md#space-and-dimension).

> [!info]- Pages that link here (3)
> [Where the search stands](where-the-search-stands.md) · [Physical inspiration](physical-inspiration.md) · [Brains replaced by their average](brains-replaced-by-their-average.md)
<!-- /turns -->

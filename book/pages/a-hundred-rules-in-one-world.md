# A hundred rules in one world

> [!question] Questions of this page
> - When many rules written by hand share one world, which last?
> - Does it matter more how a rule breeds, how it stakes, or whom it links to?
> - Can a rule written by hand play in a world of any [settings](settings.md "One number or switch of a run's rules, fixed before it starts.")?

## In short

Rules written by hand were tried before one at a time, planted as a patch in
an evolved world ([Strategies written by hand](strategies-written-by-hand.md)).
Here a hundred of them share a world, with nothing evolved left in it. They
are drawn from a grammar: a rule is one choice for each of six parts (how it
breeds, whom its children link to, how it stakes, whom it gives to, which
links it cuts, and whether it revolts). Every threshold a rule uses is read
from what its [agent](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") sees, its own [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") against its [neighbours](the-world.md#the-network "An agent joined to another by a connection.")', so one
rule fits a world of any size. Experiment 84 deals the hundred rules to the
agents of twelve of round 3's worlds, drawn by lot, from 7 to 138 agents a
rule (34 in the middle world), and plays each for 500 [iterations](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game."). The thesis: how a rule breeds
decides who lasts, and the rules that have a child whenever they can end
with most of the world. It is step 3 of the plan of 10 December 2026
(`research/plan-2026-12-10.md`, Track B).

## Rules that play in any world

Until now a rule could be planted only in some worlds. Four things were
fixed first (`gol_strategies.py`):

- **Every decision is answered.** A rule said what it staked, whether it had
  a child and whom the child linked to. Every other decision a world asks
  for, it left unsaid, and the [engine](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") read the silence as a coin: where gifts
  exist, a rule gave away half of what it had left; where links can be
  sought, it spent half on searching. Now a rule answers everything: nothing
  given, no link handed to a child, nobody sought, no stranger accepted, every
  link kept where links cost upkeep, none cut, unless the rule says otherwise.
- **Teammates without a password.** Rules of one kind know each other by a
  signature in their [messages](rules-in-detail.md#messages "Numbers an agent writes to itself and to each neighbour every phase, which their brains read."), four numbers long. Where messages are shorter,
  they know each other by the world's own sense of a side, where stakes are
  pooled by kin, or not at all.
- **Worlds that mix [brains](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") at birth.** A rule has no units to mix. A child
  of an evolved brain and a rule is its evolved parent's brain again, and a
  rule's child is the rule.
- **Worlds of agent islands, and kept worlds.** A rule is given a whole
  island at a time, since an island's nodes share one brain; and a world of
  rules can be kept and played on, each rule rebuilt from its brain's id.

## The grammar

| part | the choices |
|---|---|
| breed | never; a child of the least the world allows whenever it holds more; a child of half when it holds more than its neighbours' [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above."); a child of a third when it holds more than every neighbour |
| links of a child, besides its parent | nobody else; teammates; the richer neighbours; the poorer; everyone |
| stake | everything at home; on the weakest stranger it can take; on the richest stranger it can take; spread in proportion to what each holds, its own node by its own tokens; at home while a stranger is richer than itself, else on the weakest it can take |
| gift | nothing; half of what reproduction left, shared among teammates; the same among the poorer |
| cut | no link; the links to strangers; the links to the richer |
| revolt | never; every staked token a [revolution](rules-in-detail.md#how-a-coalition-takes-a-node "A node taken by stakers who each marked part of their stake revolutionary and together staked more than the largest single stake.") token |

A stranger is a neighbour that is not a teammate. "It can take" means its
stake would outweigh what the neighbour holds, as the world's own rules weigh
them (what it keeps at home, and the holder's advantage). There are
4 × 5 × 5 × 3 × 3 × 2 = 1,800 rules. The hundred played are drawn so that
every choice of every part is used as evenly as a hundred allows: each way
of breeding by 25 rules, each choice of links and of stake by 20, and so on
(`gol_strategies.grammar_choices`).

## Experiment 84: how it is played

<!-- experiment E84 -->

Twelve worlds of round 3 ([A screen of random worlds](a-screen-of-random-worlds.md)),
drawn by lot among the 70 that lived their 3,000 iterations, so that their
settings, drawn at random too, are nobody's choice. Each is dealt at its last
kept world, the world as evolution left it, with 749 to 13,772 agents (3,362
in the middle world): every agent is given one of the hundred rules, in equal
numbers, shuffled by a [seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world."). Two deals a world, with two seeds. Each deal plays 500 iterations, or
until one rule or none is left; every rule's agents and tokens are counted
every tenth iteration. Nothing mutates: a rule's child is the rule, and a
node taken gets its winner's rule. The panel and the trials are made by
`python3 research/strategies/e84_pick.py`; the lab estimates about nine
hours on two workers.

Why 500 iterations and not more: a rule is a few lines of Python called for
every agent in every phase, and nobody knows yet how fast that is in a world
of thousands of agents. At the worlds' own speed, 1,000 iterations would have taken
about 18 hours, too close to a day if rules are slower than brains.

## What we expect

**For breeding.** A node is won or lost one [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") at a time, but a rule that
has a child whenever it can puts new agents into the world in every
reproduction. Rules that waited for thirty tokens almost never had a child in
a late world ([Crews, breeders and B1 raiders](crews-breeders-and-b1-raiders.md)).

**Against.** A child of the least size is poor and is taken at once. A node
taken gets its winner's rule, so a rule that stakes well copies itself too,
into the nodes it takes. And where a rule starts with seven agents, chance
alone may decide much of who is left.

<!-- thesis E84 -->
> [!quote] The thesis of Experiment 84, written down before any of its runs existed
> **The claim.** When a hundred rules written by hand share a world, how a rule breeds decides who lasts, not how it stakes. The rules that have a child whenever they can end with most of the world.
>
> **Why it would be so.** A node is won or lost one game at a time, but a rule that has a child whenever it holds more than the least a child may start with puts new agents into the world in every reproduction. In earlier chapters the rules that waited for thirty tokens before a child almost never had one in a late world, and rules that bred as the world's own agents do held on. Against this: a child of the least size is poor and is taken at once; a node taken gets its winner's brain, so a rule that stakes well also copies itself, into the nodes it takes; and where a rule starts with a few agents, chance alone may decide which rules are left.
>
> **It holds if:** Twelve worlds of round 3 (Experiment 40) that lived their 3,000 iterations, drawn by lot, each dealt at its last kept world: every agent given one of the hundred rules of the grammar (gol_strategies.GRAMMAR: breed, links, stake, gift, cut and revolt, each choice used equally often), in equal numbers, twice with two seeds; each deal played 500 iterations, or until one rule or none is left. At its end, the rules whose breeding is 'least' (a child of the least the world allows whenever the agent holds more) hold a share of the agents; a world's share is the mean of its two deals (a deal that died counts as nought). The thesis holds if that share is above one half in at least 9 of the 12 worlds.
>
> **It fails if:** The share of the 'least' breeders is below one half in 4 or more of the 12 worlds. Reported beside it, with no line drawn: for each part (breed, links, stake, gift, cut, revolt) the share of the agents each of its choices holds over time, pooled and world by world; how much of the variation in the rules' end shares each part explains; the leading rule of each deal and whether one rule took a whole world; whether the two deals of one world agree; the world's agents and links over time; and the worlds' drawn settings beside the result.
<!-- /thesis -->

<!-- runs E84 -->
> [!info]- The trials behind this page
> **24 trials**, ecologies: the world of one era, its agents dealt many strategies written by hand in equal numbers, and every strategy's agents counted every tenth iteration; each plays 500 iterations, from a world another run kept in its archive.
>
> - **world 91 (B1-30000-42d88d-s3091), dealt at 3,000** — 2 trials: worlds `B1-30000-42d88d-s3091`; at iteration 3,000; seeds 8,401, 8,402.
> - **world 41 (B1-30000-965f1e-s3041), dealt at 3,000** — 2 trials: worlds `B1-30000-965f1e-s3041`; at iteration 3,000; seeds 8,401, 8,402.
> - **world 19 (B1-30000-b1209a-s3019), dealt at 3,000** — 2 trials: worlds `B1-30000-b1209a-s3019`; at iteration 3,000; seeds 8,401, 8,402.
> - **world 51 (B1-30000-b5a76a-s3051), dealt at 3,000** — 2 trials: worlds `B1-30000-b5a76a-s3051`; at iteration 3,000; seeds 8,401, 8,402.
> - **world 47 (B1-30000-10c9f1-s3047), dealt at 3,000** — 2 trials: worlds `B1-30000-10c9f1-s3047`; at iteration 3,000; seeds 8,401, 8,402.
> - **world 63 (B1-30000-924e70-s3063), dealt at 3,000** — 2 trials: worlds `B1-30000-924e70-s3063`; at iteration 3,000; seeds 8,401, 8,402.
> - **world 56 (B1-30000-43985b-s3056), dealt at 3,000** — 2 trials: worlds `B1-30000-43985b-s3056`; at iteration 3,000; seeds 8,401, 8,402.
> - **world 65 (B1-30000-ba3afe-s3065), dealt at 3,000** — 2 trials: worlds `B1-30000-ba3afe-s3065`; at iteration 3,000; seeds 8,401, 8,402.
> - **world 83 (B1-30000-0d7e0c-s3083), dealt at 3,000** — 2 trials: worlds `B1-30000-0d7e0c-s3083`; at iteration 3,000; seeds 8,401, 8,402.
> - **world 21 (B1-30000-4aff7d-s3021), dealt at 3,000** — 2 trials: worlds `B1-30000-4aff7d-s3021`; at iteration 3,000; seeds 8,401, 8,402.
> - **world 85 (B1-30000-801b34-s3085), dealt at 3,000** — 2 trials: worlds `B1-30000-801b34-s3085`; at iteration 3,000; seeds 8,401, 8,402.
> - **world 66 (B1-30000-dfd51b-s3066), dealt at 3,000** — 2 trials: worlds `B1-30000-dfd51b-s3066`; at iteration 3,000; seeds 8,401, 8,402.
>
> To play these trials again: `python3 gol_lab.py run E84`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each writes its settings and engine beside its result, in `GraphOfLifeRuns/<trial>/meta.json` and `result.json`.
<!-- /runs -->

## What happened

All 24 deals were played; none died out. The numbers are read by
`python3 research/strategies/e84.py` (`research/strategies/e84.json`).

### The thesis fails

The rules that breed least held more than half of the agents in 2 of the 12
worlds, and both barely (0.500 and 0.501); in 9 they held less, in 7 of them
under a tenth. By its own line the thesis fails: how often a rule has a
child, at the least size, does not decide who lasts.

### One kind of rule wins

A breeder still wins, but a different one. Pooled over the 24 deals, here is
the share of the agents each choice held at the end, beside the share of the
rules dealt that made it (what it would hold if no choice mattered):

| part | choice | holds at the end | was dealt |
|---|---|---|---|
| breed | a child of half when richer than the neighbours' median | 0.56 | 0.25 |
| breed | a child of the least whenever it can | 0.17 | 0.25 |
| breed | a child of a third when richer than every neighbour | 0.14 | 0.25 |
| breed | never | 0.13 | 0.25 |
| stake | spread in proportion to what each holds | 0.58 | 0.20 |
| stake | at home; on the weakest it can take | 0.15 each | 0.20 |
| stake | on the richest it can take | 0.07 | 0.20 |
| gift | nothing | 0.51 | 0.34 |
| revolt | never | 0.64 | 0.50 |

So the rules that last breed only when they are richer than most around
them, and then give the child half; they stake as the world's own spread
of tokens is spread, not all on one node; they give nothing away and do not
revolt. One rule made of these choices, a child of half when above the
median, children linked to the poorer, stakes spread, no gifts, links to the
richer cut, never a revolt, led 4 of the 24 deals, more than any other.

### Most worlds go to one rule

A world rarely stays mixed. In 20 of the 24 deals one rule held more than
half of the agents at the end, in 10 it held all of them, and 8 deals ended
before 500 iterations because only one rule was left (the median leader held
0.98). Which rule takes a world is partly chance: the two deals of one world
had the same leader in only 2 of the 12 worlds.

This is why the share of the variation each part "explains" is so small
(1.3% for staking, 0.7% for breeding, less for the rest): nearly every rule
ends with nothing, a few with everything, and the part a winner has is
shared by a fifth to a quarter of the losers too. The choices' pooled
shares above say more.

### What it means

Written by hand, the rules that last are cautious breeders and even
stakers, and a world of them ends as a world of one, as evolved worlds so
often do ([the hoarder that spreads](a-world-of-equals.md) ended 25 of 30
worlds of equals the same way). [Experiment 85](rules-that-remember.md)
played the same worlds with a hundred more rules that remember the last
game.

## Where to go next

- [Strategies written by hand](strategies-written-by-hand.md): rules planted
  one at a time in evolved worlds.
- [Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md):
  why a fixed rule, like a fixed brain, can compute only so much.

## How this was made

The grammar, the rules' answers to every decision and the ecology trial are
in `gol_strategies.py` and `gol_trial.py`, tested in `tests/test_engine.py`
(`test_the_grammar_of_rules_does_what_its_parts_say`,
`test_a_rule_answers_every_decision_mixes_and_is_kept`,
`test_a_strategy_is_given_a_whole_island_at_a_time`) and `tests/test_lab.py`.

## How our view changed

- **11 December 2026, later: played and read.** The thesis fails: the least
  breeders held more than half in 2 of 12 worlds. The rules that last breed
  half when richer than the median and spread their stakes; most worlds end
  with one rule, and which one is partly chance.
- **11 December 2026.** Planned, with its thesis, before any ecology was
  played.

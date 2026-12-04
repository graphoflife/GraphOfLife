# The simplest world, and one setting that may end it

> [!question] Questions of this page
> - What is the simplest world the [engine](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") can play, and does it live?
> - Is there one simple [setting](settings.md "One number or switch of a run's rules, fixed before it starts.") that lets the rich take such a world apart?
> - Does it do so every time?

## In short

The author asked for one clear example: a world that is healthy and good to
look at, and one simple setting that, changed alone, lets rich [agents](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.")
destroy it, every time. It is meant for a video that builds the algorithm
step by step, so the world should have as few rules as it can.

This page looks for that pair. The simplest world is the first [baseline](b1-and-b2.md "The stated rules an experiment starts from: B1 or B2. Drawn worlds are stored as changes from B1, but judged against each other.")
with its [messages](rules-in-detail.md#messages "Numbers an agent writes to itself and to each neighbour every phase, which their brains read."), its handing over of links and its [coalitions](rules-in-detail.md#how-a-coalition-takes-a-node "A node taken by stakers who each marked part of their stake revolutionary and together staked more than the largest single stake.") switched
off, and a [brain](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") that changes only when it is copied. The setting tried
first is who takes a node in the [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone."): its highest bidder, or the winner of
a raffle in which a staker's chance is its share of the stakes. Experiment
79 played both, three [seeds](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") each, with two brains.

The setting matters, but not every time. All six raffle worlds lived to
[iteration](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") 3,000. Of the six worlds of the highest bidder four died out:
one of three with [B1](b1-and-b2.md "The first baseline: the algorithm exactly as a new run is offered it.")'s brain, three of three with the small brain. The
thesis asked for at least five of six, so by its own line it fails. Two of
the four deaths were the rich taking the world apart: within its last ten
iterations one agent came to hold more than half of all [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes."). The other
two were a bust with the tokens still spread.

## Why this setting

In the game every agent stakes its tokens on its own node and on its
[neighbours](the-world.md#the-network "An agent joined to another by a connection.")' nodes. Then every node goes to one of its stakers, with
everything that was staked on it. The setting `contest` says to which:

- **The highest bidder** (`largest`): the staker who put most on the node.
- **A raffle** (`lottery`): a staker drawn by chance, with a chance equal
  to its share of the stakes on the node.

In a minimal script it is one line: the largest of the stakes, or a draw
weighted by the stakes.

Round 3 drew this setting at random with every other one
([A screen of random worlds](a-screen-of-random-worlds.md)). The three
worlds that died as kingdoms, with one agent holding 15% to 85% of all
tokens, all gave a node to its largest staker. Of the 20 worlds with that
rule and no coalitions 6 died; of the 55 raffle worlds 5 died. The raffle
worlds that lived kept their wealth spread: by the [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") their richest
agent held 0.6% of the tokens. But every other setting of those worlds was
drawn at random too, so the rule was never changed alone.

## A raffle or the highest bidder?

<!-- experiment E79 -->

Experiment 79 changes it alone, in a world with as few rules as the engine
allows. Beside it, a second simple setting is played: who gets the tokens
of the dead. In B1 they go to survivors drawn at random; with
`redistribution` = by_tokens they are shared out in proportion to what a
survivor already holds, so that the rich inherit.

<!-- thesis E79 -->
> [!quote] The thesis of Experiment 79, written down before any of its runs existed
> **The claim.** In the simplest world the engine can play, who takes a node decides whether the world lasts. Where a node goes to its highest bidder the rich take the world apart and it dies out; where a node is raffled among its stakers, each with a chance in proportion to its stake, the world lives.
>
> **Why it would be so.** Read from round 3 before this plan was written: the three worlds that died as kingdoms, with one agent holding 15% to 85% of all tokens, all gave a node to its largest staker; of the 20 worlds with that rule and no coalitions 6 died, of the 55 raffle worlds 5; and the raffle worlds that lived kept their wealth spread, their richest agent holding 0.6% of the tokens by the median. Under the highest bidder a rich agent wins every node it stakes most on, takes what was staked there, and is richer for the next game. Under a raffle a stake of one token in ten wins one time in ten, so a pile is a bet and not a certainty, and in the exact game every way of staking then returns the same tokens on average. It may be otherwise. Those worlds of round 3 differed in every other setting too, drawn at random, so the rule was never changed alone. B1 without coalitions, which is the highest bidder with nothing else changed, was more even than B1 with them and did not die of its rich. And a world stripped of messages, handed-over links and coalitions has not been played: it may die under either rule, or live under both.
>
> **It holds if:** The simplest world is B1 at 10,000 tokens with its messages, its handing over of links and its coalitions switched off, and a brain changed only when it is copied. It is played with two brains: B1's own (five layers, the sigmoid curve) and a small brain that sees (three layers of 16, the tanh curve). Each is played three times with a raffle and three times with the highest bidder, seeds 7901 to 7903, for 3,000 iterations. A world has collapsed if it dies out before iteration 3,000 (20 agents or fewer). The thesis holds if at least five of the six worlds of the highest bidder collapse and at most one of the six raffle worlds does.
>
> **It fails if:** Fewer than five of the six worlds of the highest bidder collapse, or two or more of the raffle worlds do. Reported beside it, with no line drawn: each brain alone; for every world its agents, its links to an agent, the share of all tokens its richest agent holds, the Gini coefficient of its tokens and the share of its agents with one link, over its last 500 iterations or the 500 before it died; and a third way of playing, three seeds for each brain: a raffle in which the tokens of the dead are shared out in proportion to what a survivor already holds, so that the rich inherit.
<!-- /thesis -->

### What was found (4 December 2026)

**The thesis fails by its own line, and its direction was right.** Four of
the six worlds of the highest bidder collapsed, where it asked for five.
None of the six raffle worlds did, where it allowed one.

| who takes a node | B1's brain | a small brain that sees | together |
|---|---|---|---|
| the highest bidder | 1 of 3 died (at 1,965) | 3 of 3 died (at 667, 1,268 and 2,894) | 4 of 6 |
| a raffle | 0 of 3 | 0 of 3 | 0 of 6 |
| a raffle, and the rich inherit | 0 of 3 | 0 of 3 | 0 of 6 |

**The worlds of the highest bidder boom and bust.** Each of the six grew to
between 2,763 and 3,792 agents at some time and fell to 79 or fewer at
another. The two that lived fell to 40 and to 79 agents on the way. The
raffle worlds never held fewer agents than the 100 they started with
(their smallest count is 104 to 119, in the first iterations), and never
more than 2,970.

**How the four died.** Two were taken apart by the rich, as the thesis
said: in the small brain's worlds of seeds 7901 and 7903 one agent held
more than half of all tokens ten iterations before the end (53% and 54%),
and one agent had 1,173 and 370 links fifty iterations before it. The
other two died in a bust with the tokens spread: in their last 50
iterations no agent held more than 20% and 18%, and that only in the last
iteration or two, when two dozen agents or fewer were left.

**While they live, the worlds of the highest bidder are the more even
ones.** Over the last 500 iterations (or the 500 before a death):

| who takes a node | agents | links to an agent | richest agent's share | [Gini](measuring-tokens.md#the-gini-coefficient-and-the-lorenz-curve "How unequally tokens are held: 0 if every agent holds as many, near 1 if one holds nearly all.") | agents with one link |
|---|---|---|---|---|---|
| the highest bidder, B1's brain | 1,428 to 2,012 | 3.1 to 4.3 | 0.7% to 1.8% | 0.35 to 0.37 | 11% to 25% |
| a raffle, B1's brain | 1,586 to 1,884 | 3.5 to 4.6 | 3.3% to 5.0% | 0.42 to 0.50 | 35% to 38% |
| a raffle, the rich inherit, B1's brain | 1,951 to 2,174 | 3.1 to 3.6 | 1.4% to 9.0% | 0.42 to 0.50 | 37% to 60% |
| the highest bidder, small brain | 799 to 1,092 | 3.7 to 3.9 | 1.7% to 5.5% | 0.41 to 0.49 | 15% to 17% |
| a raffle, small brain | 1,364 to 1,778 | 3.7 to 4.7 | 1.6% to 3.6% | 0.44 to 0.48 | 19% to 41% |
| a raffle, the rich inherit, small brain | 830 to 1,586 | 3.9 to 4.3 | 3.0% to 6.6% | 0.44 to 0.57 | 22% to 33% |

So a raffle does not make a world more equal. It makes it steadier.

**Letting the rich inherit did not end a world.** All six such worlds lived.
In five of them one agent held between 41% and 60% of all tokens at some
moment, and the world went on.

**What this does not show.**

- Three seeds a cell. "Three of three" with the small brain could be two
  of three with other seeds.
- Why B1's brain dies less often under the highest bidder than the small
  brain. The two differ in size and in their curve at once.
- Whether the raffle worlds live much longer than 3,000 iterations.
- For the video: this is not a setting that ends the world every time. It
  ended four worlds in six.

<!-- runs E79 -->
> [!info]- The runs behind this page
> **18 runs.** Every condition below is run once for every seed (7901 to 7903), for 3,000 iterations — or until its world dies out. Every setting is that of the baseline **B1** (the algorithm exactly as a new run is offered it) unless the condition changes it ([At a glance](settings.md#at-a-glance)).
>
> - **B1's brain, a raffle** — changes `exchange_messages` = off, `message_prepass` = off, `allow_handover` = off, `allow_revolutions` = off, `mutate_on_replication` = on, `contest` = lottery; 10,000 tokens. Runs `B1-10000-4bb173-s7901` … `B1-10000-4bb173-s7903`.
> - **B1's brain, the highest bidder** — changes `exchange_messages` = off, `message_prepass` = off, `allow_handover` = off, `allow_revolutions` = off, `mutate_on_replication` = on; 10,000 tokens. Runs `B1-10000-7bfc52-s7901` … `B1-10000-7bfc52-s7903`.
> - **B1's brain, a raffle, and the rich inherit** — changes `exchange_messages` = off, `message_prepass` = off, `allow_handover` = off, `allow_revolutions` = off, `mutate_on_replication` = on, `contest` = lottery, `redistribution` = by_tokens; 10,000 tokens. Runs `B1-10000-ef01e4-s7901` … `B1-10000-ef01e4-s7903`.
> - **a small brain that sees, a raffle** — the settings of world 4 of [Experiment 40](a-screen-of-random-worlds.md#the-worlds-of-round-3) (seed 3004), as drawn but with `allow_gifting` = off, `exchange_messages` = off, `hidden_layers` = 16, 16, 16, `link_token` = off, `mend_on_death` = off, `mutation_probability` = 0.2, `n_nodes` = 0; 10,000 tokens. Runs `B1-10000-1c28b7-s7901` … `B1-10000-1c28b7-s7903`.
> - **a small brain that sees, the highest bidder** — changes `exchange_messages` = off, `message_prepass` = off, `allow_handover` = off, `allow_revolutions` = off, `mutate_on_replication` = on, `hidden_layers` = 16, 16, 16, `hidden_activation` = tanh; 10,000 tokens. Runs `B1-10000-242ce7-s7901` … `B1-10000-242ce7-s7903`.
> - **a small brain that sees, a raffle, and the rich inherit** — the settings of world 4 of [Experiment 40](a-screen-of-random-worlds.md#the-worlds-of-round-3) (seed 3004), as drawn but with `allow_gifting` = off, `exchange_messages` = off, `hidden_layers` = 16, 16, 16, `link_token` = off, `mend_on_death` = off, `mutation_probability` = 0.2, `redistribution` = by_tokens, `n_nodes` = 0; 10,000 tokens. Runs `B1-10000-0c6029-s7901` … `B1-10000-0c6029-s7903`.
>
> To make these runs again: `python3 gol_lab.py run E79`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each run writes its settings, seed and engine version beside its frames, in `GraphOfLifeRuns/<run>/meta.json` and `provenance.json`.
<!-- /runs -->

## Where to go next

- [Where the search stands](where-the-search-stands.md): what the notebook
  has found so far, and what is asked next.
- [What keeps wealth spread?](what-keeps-wealth-spread.md): where the
  tokens of the dead go, and what that does to a world.
- [A world of equals](a-world-of-equals.md): another world that the rich
  ended, and the rule that stopped them.

## How this was made

The plan is `book/experiments/E79.json`. The counts from round 3 are read
from `research/screen/health.json`. The result is read by
`python3 research/efficient/simplest/e79.py`, which writes `e79.json`
beside it; the last iterations of the four worlds that died are read from
their statistics.

# Locks and keys

> [!question] Questions of this page
> - Can a rule of the [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") make whatever is common a target?
> - Do changed [genotypes](measuring-evolution.md#genotypes-families-and-the-common-ancestor "The identity of a brain: a number that a copy keeps and a change replaces, and that remembers the genotype it came from.") then win, so that the lines that last change faster than chance?

## In short

Under the largest stake the richest [agent](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") takes whatever it stakes on, and
under the lottery every stake is a fair bet. Neither rule makes a common way
of playing easier to beat, and that is what keeps an arms race going in
host and parasite models ([Designing for open-ended evolution](designing-for-open-ended-evolution.md)).
The setting [`locks`](settings.md#locks) adds it: every genotype carries a
lock and a key, and a stake counts on another's node only where the key
opens the lock. Experiment 87 plays B2 with and without it.

## The rule

A lock and a key are strings of bits, each read as a point on a circle: the
binary fraction 0.b1b2b3…, so the empty string is the point 0, `1` is a
half and `01` a quarter. A key opens the locks of the half circle behind it,
its own point included. So:

- every key opens exactly half of all locks, of any length;
- no lock is closed to every key, and no key opens every lock;
- a stake on another's node whose key does not open its lock stays on the
  staker's own node; a stake on one's own node always counts.

[Founders](rules-in-detail.md#the-starting-ring "One of the agents a world starts with, each holding the same tokens, on a ring with a few shortcuts.") have empty locks and keys, so at first every key opens every lock
and the world plays as B2 does. A [mutation](rules-in-detail.md#how-a-brain-changes "A random change to a brain, made with a set probability when it is copied, and in B1 also after every game: a changed brain is a new genotype.") that makes a new genotype changes
its lock or its key, each as likely, by one edit, each as likely: a bit
flipped, a bit added at the end, or the last bit dropped. A flip of the first
bit moves a point half way round and a flip of a later bit less, so steps of
every size happen, and a string that grows allows finer ones. The [brain](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") sees,
for each [candidate](one-iteration.md#phase-1-reproduction "An agent itself and each of its neighbours, the ones its brain looks at when it decides."), whether its key opens the candidate's lock and whether
the candidate's key opens its own lock.

What it should do: a lock shared by many is open to every key in the half
circle ahead of it, so a mutant whose lock moved away is sheltered from the
keys around it, and a mutant whose key moved onto the common locks opens
them. Keys chase locks round the circle.

In a test world of 3,000 [tokens](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") (`research/locks/smoke.py`), read every 50
[iterations](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") up to 300: the locks spread into 36 to 194 kinds and the keys into
22 to 165, from 40% to 90% of the links were open in each direction, and in
five of the six games read more than a hundred nodes changed hands. The game
did not freeze.

## Experiment 87: how it is played

<!-- experiment E87 -->

Sixteen worlds of [B2](b1-and-b2.md) at 10,000 tokens for 5,000 iterations,
in four conditions, each in the same four [seeds](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world."): the largest stake without
and with locks, and the lottery ([revolutions](rules-in-detail.md#how-a-coalition-takes-a-node "A node taken by stakers who each marked part of their stake revolutionary and together staked more than the largest single stake.") off) without and with locks. The
lottery is the control: there every stake stays a fair bet with locks too,
so they should change little. Each world counts its lines as it plays. Its first
world took about an hour, so the experiment takes about fifteen hours on one
worker, beside round 4.

<!-- thesis E87 -->
> [!quote] The thesis of Experiment 87, written down before any of its runs existed
> **The claim.** Locks make changed genotypes win under the largest stake. In B2's worlds with locks, the lines that last through the second half of a run change faster than chance gives them, and faster than in the same world and seed without locks; under the lottery, locks change this little.
>
> **Why it would be so.** Under locks a stake counts on another's node only where the staker's key opens that node's lock, and every key opens half of all locks. Whatever lock is common is open to the keys just ahead of it, so a mutant whose lock moved is sheltered from the keys around it, and a mutant whose key moved opens the common locks: both are changed genotypes, and both should take nodes from the unchanged. This is the matching-alleles model of hosts and parasites, in which no attacker wins against everyone and diversity is kept by negative frequency-dependent selection (Agrawal and Lively 2002). Under the largest stake, which has no such rule, the richest takes whatever it stakes on. Under the lottery every stake is a fair bet with or without locks: a lock shelters a node, but what a line wins on average stays what it staked, so the lines that last should change at about chance either way. Against the thesis: kin share their lock and key, so a family may shelter itself and freeze the game around it, and the brains, which see which keys open which locks, may learn to stake only where they can win, whatever their tags.
>
> **It holds if:** Sixteen worlds of B2 at 10,000 tokens for 5,000 iterations, in four conditions (the largest stake, without and with locks; the lottery with revolutions off, without and with locks), each in the same four seeds (8701 to 8704). Each world counts its lines as it plays (record lines). The reading is the ratio of the changes on the lasting lines over iterations 2,500 to 5,000 to what chance gives them, as gol_settle.reading gives it at iteration 5,000 (a world that dies earlier is read at its last kept world, over its second half). The thesis holds if, under the largest stake, the ratio with locks is above 1.1 in at least three of the four seeds and above the same seed's ratio without locks in at least three of the four; and if, under the lottery, the ratio with locks is within 0.1 of the same seed's without locks in at least three of the four.
>
> **It fails if:** It fails if, under the largest stake, the ratio with locks is 1.1 or less in two or more seeds, or no higher than without locks in two or more seeds; or if, under the lottery, locks move the ratio by more than 0.1 in two or more seeds (then what locks do is not about the largest stake).
<!-- /thesis -->

<!-- runs E87 -->
> [!info]- The runs behind this page
> **16 runs.** Every condition below is run once for every seed (8701 to 8704), for 5,000 iterations — or until its world dies out, or until 8 hours of playing have gone by: a world that slow stops as too slow. Every setting is that of the baseline **B2** (a world that cannot break) unless the condition changes it ([At a glance](settings.md#at-a-glance)).
>
> - **largest stake, no locks** — changes nothing: B2 as it is; 10,000 tokens. Runs `B2-10000-s8701` … `B2-10000-s8704`.
> - **largest stake, locks** — changes `locks` = on; 10,000 tokens. Runs `B2-10000-45d09e-s8701` … `B2-10000-45d09e-s8704`.
> - **lottery, no locks** — changes `contest` = lottery, `allow_revolutions` = off; 10,000 tokens. Runs `B2-10000-212aaf-s8701` … `B2-10000-212aaf-s8704`.
> - **lottery, locks** — changes `contest` = lottery, `allow_revolutions` = off, `locks` = on; 10,000 tokens. Runs `B2-10000-58cf2b-s8701` … `B2-10000-58cf2b-s8704`.
>
> To make these runs again: `python3 gol_lab.py run E87`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each run writes its settings, seed and engine version beside its frames, in `GraphOfLifeRuns/<run>/meta.json` and `provenance.json`.
<!-- /runs -->

## What Experiment 87 found

Read on 12 December 2026, when the four worlds with locks under the largest
stake, the four under the lottery without locks, and three of the four under
the lottery with locks had played (`research/locks/e87.py`, which writes
`research/locks/e87.json`). The four worlds under the largest stake without
locks had not started.

**The thesis is refuted.** It fails if, under the largest stake, the ratio
with locks is 1.1 or less in two or more seeds. It was 1.1 or less in all four:

| condition | 8701 | 8702 | 8703 | 8704 |
|---|---|---|---|---|
| largest stake, locks | 0.931 | 0.940 | 0.945 | 0.918 |
| lottery, no locks | 0.974 | 0.983 | 0.975 | 0.965 |
| lottery, locks | 0.967 | 0.965 | 0.967 (at 2,450) | not yet |

The ratio is the changes on the lines that last through the second half,
over what chance gives them. Below 1, the lasting lines changed *less* than
chance: unchanged genotypes did a little better. Every one of the twenty
readings of 250 iterations in every world with locks under the largest stake
was between 0.88 and 1.09, so the result is not one bad stretch.

What the locks did do:

- **They spread.** At the end, 231 to 633 kinds of lock and 438 to 718 kinds
  of key lived in each world under the largest stake, the longest 20 to 24
  bits long. From 54% to 69% of the links were open in each direction, more
  than the half that random locks and keys would open.
- **They made fewer genotypes, not more.** Under the lottery, the [effective
  number](statistics.md#effective-numbers-how-many-kinds "How many kinds there really are, when kinds are counted by how much of the population they hold.") of genotypes (exp of the Shannon [entropy](measuring-tokens.md#entropy-and-evenness "How evenly something is shared out among the agents, from all in one place to spread perfectly evenly.") over agents) was 1,432 to
  1,597 without locks and 980 to 1,089 with them; the worlds also held fewer
  agents (about 3,500 against 4,400).

Why the arms race did not start is not read yet. The open share above a
half says that [neighbours](the-world.md#the-network "An agent joined to another by a connection.")' keys open their locks more often than random ones
would, which fits the thesis's own warning: kin share their lock and key, so
where neighbours are kin, a family is open to itself and a changed lock
shelters a node mostly from relatives. How often neighbours are kin, and
whether the brains learned to stake only where they can win, are the two
readings that would tell.

Still to come: the four worlds without locks under the largest stake (the
second half of the comparison, which cannot change the verdict) and the last
world under the lottery with locks. Without locks, B2's lines under the
largest stake read 0.970 in the [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") of 215 recorded worlds (0.861 to 1.101,
`research/atlas/linecard.json`, over a whole run rather than its second half),
so locks may have pushed the ratio a little lower. The matched seeds will
say.

## Where to go next

- [Designing for open-ended evolution](designing-for-open-ended-evolution.md):
  why this mechanism came first, and what comes after it.
- [What the recorded worlds show](what-the-recorded-worlds-show.md): the
  lines reading the thesis uses.

## How this was made

The rule is `opens` and `GraphOfLife._retag` in `GraphOfLife.py`, the setting
`locks` in `gol_config.py`. Tests in `tests/test_rules.py`:
`test_every_key_opens_exactly_half_of_the_locks_of_any_length`,
`test_a_stake_whose_key_does_not_open_the_lock_stays_at_home`,
`test_the_brain_sees_which_keys_open_which_locks`,
`test_a_new_genotype_changes_its_lock_or_its_key_by_one_edit`, and the rules
list, which checks that every rule conserves tokens, keeps the [frame](runs-and-records.md#what-a-run-records "A whole world as a run records it after one phase: every agent, its tokens and connections.")
contract and resumes to the same run.

## How our view changed

- **12 December 2026.** Built and planned, with its thesis, before any world
  was played.
- **12 December 2026, evening.** Refuted by its largest-stake worlds: with
  locks, the lasting lines changed less than chance (0.918 to 0.945), not
  more. Locks spread into hundreds of kinds but were mostly open among kin.

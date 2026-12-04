# A world without the game

> [!question] Questions of this page
> - What is left of a world when the [game](one-iteration.md#phase-2-the-game "The second phase of an iteration: every agent stakes all its tokens on its own node and its neighbours', and every node goes to someone.") is taken out and only reproduction remains?
> - Is staying part of the largest piece of the network enough of a pressure?
> - Where unused links die, do gifts decide how long an [agent](the-world.md#agents-and-tokens "One member of a world: it lives on a node of the network, holds tokens and has a brain that takes all its decisions.") lives?

## In short

On 4 December 2026 the author asked for a world with no game at all. An
[iteration](one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.") is then only its reproduction phase. Nobody stakes, no node
changes hands, and nobody can take a [token](the-world.md#agents-and-tokens "The one thing of value in a world: every agent holds a whole number of them, and their total never changes.") from anybody. What an agent can
still die of is being cut off from the largest piece of the network.

Three settings were built for it: the game can be switched off
([`game`](settings.md#game)), an agent can cut a link by its own choice
([`link_cut`](settings.md#link_cut)), and unused links can be left alone for
good ([`prune_after`](settings.md#prune_after) = never). Experiment 81 plays
every combination of them with gifts and with two ways of sharing out the
tokens of the dead. It is planned, and nothing of it is played yet.

## What is left without the game

- **Births.** An agent gives some of its tokens to a child and chooses the
  child's links, as always.
- **Deaths.** An agent that is cut off from the largest piece of the network
  is removed ([`cull`](settings.md#cull)). An agent that gives a child its
  last token starves. Nothing else kills.
- **Tokens.** Nobody wins or loses a token. Tokens move only to children,
  as gifts, and from the dead to the living.
- **[Brains](the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.").** They change at births only.

So everything turns on links: how one is made, and how one can end.

## How a link can end

| setting | values played | what it means here |
|---|---|---|
| [`prune_after`](settings.md#prune_after) | never, reproduction | unused links are left alone, or die after every reproduction phase |
| [`allow_gifting`](settings.md#allow_gifting) | off, on | whether an agent can send tokens across a link, which is the only way to use one |
| [`link_cut`](settings.md#link_cut) | off, either, both | nobody can cut a link; one end can; or it takes both ends |
| [`redistribution`](settings.md#redistribution) | uniform, local | the tokens of the dead go to survivors drawn evenly, or to the nearest living agents |

Without the game a token crosses a link only as a gift. A link counts as
used in the phase it is made and is judged from the next iteration on. So
where unused links die and there are no gifts, every link is gone one
iteration after it was made. An agent is then part of the world only through
the links of that iteration: its newborn children's, and its own if it was
just born.

## Every combination, played once

<!-- experiment E81 -->

The four settings have 2 × 2 × 3 × 2 = 24 combinations, and Experiment 81
plays each of them once, for 500 iterations, with a [seed](rules-in-detail.md#seeds-and-the-random-stream "The number that fixes every random choice of a run: the same settings and the same seed make the same world.") of its own. Two
worlds of [B1](b1-and-b2.md "The first baseline: the algorithm exactly as a new run is offered it.") with the game are played beside them.

On the tests' small world some combinations where no link dies reached 60
links to an agent within 40 iterations. Such a world may grow too slow to
play to the end. The [lab](runs-and-records.md#the-lab-the-engine-and-pilots "The program that runs an experiment's plan as runs, each on a frozen copy of the engine, the code that plays a world.") then stops it, and that is a result too.

<!-- thesis E81 -->
> [!quote] The thesis of Experiment 81, written down before any of its runs existed
> **The claim.** In a world without the game whose unused links die, gifts decide how long an agent lives. Without gifts an agent stays in the world only while it makes new links, so nobody grows old; with gifts agents keep their links and grow older.
>
> **Why it would be so.** It is the author's own conjecture, said when they asked for this world on 4 December 2026: if links are killed for being unused, gifting will be an important feature, because otherwise no link can be active during reproduction. That follows from the rules. Without the game a token crosses a link only as a gift. A link counts as used in the phase it is made, and is judged from the next iteration on. So without gifts every link is gone one iteration after it was made, and an agent is part of the largest piece only through the links of that iteration: its newborn children's, and its own if it was just born. Whoever has no child is cut off and culled. With gifts a link lives as long as one of its ends sends a token across it every iteration. It may be otherwise. A brain has to gift, and the first brains are random; gifts move tokens to others, and nothing here rewards holding or giving them; a cut by choice or a local estate may matter more than gifts; and a world of either kind may die out or grow too slow to play before anything can be read.
>
> **It holds if:** 24 worlds of B1 at 10,000 tokens without the game, one for every combination of four settings: unused links never die or die after reproduction; gifts off or on; no agent can cut a link, either end can, or both ends must; the tokens of the dead go to survivors drawn evenly or to the nearest living. Each world has a seed of its own and plays 500 iterations. Twelve of them have unused links that die; they are six pairs that differ in gifts alone. An agent's age is the number of iterations it has lived; a world's age is the median age of its agents, averaged over the frames after reproduction of its last 200 iterations (the last 200 it had, if it died out or was stopped as too slow). The thesis holds if in at least five of the six pairs the world with gifts is the older one.
>
> **It fails if:** In two or more of the six pairs the world without gifts is as old or older. Reported beside it, with no line drawn: for all 24 worlds whether they lived, died out (20 agents or fewer) or were stopped as too slow; agents, agents to a token, links to an agent, births and culled agents to an agent and iteration, links cut by choice and links that died unused, the richest agent's share and the dimension, over the last 200 iterations; each setting's two or three values against each other; and two worlds of B1 with the game.
<!-- /thesis -->

> [!note] A limit of two hours a world, added on 4 December 2026
> The thesis speaks of worlds "stopped as too slow", but the plan gave no
> limit. The first three worlds showed that it needs one. All three are
> worlds where no link dies unused, and they grew very dense: after 50 to
> 150 iterations they held 7,400 to 9,600 agents with 26, 68 and 230 links
> to an agent. The densest needed about two minutes for an iteration, and
> about 14 hours more for the rest of its 500. So since the evening of
> 4 December a world of this experiment may take two hours of playing, and
> then stops as too slow. Nothing else of the plan changed, and the thesis
> stands as written. That worlds without the game and without dying links
> fill up with links is a first result.

*Playing; the result follows here when the runs are played.*

<!-- runs E81 -->
> [!info]- The runs behind this page
> **26 runs.** Every condition below is run once for each of its seeds, for 500 iterations — or until its world dies out, or until 2 hours of playing have gone by: a world that slow stops as too slow. Every setting is that of the baseline **B1** (the algorithm exactly as a new run is offered it) unless the condition changes it ([At a glance](settings.md#at-a-glance)).
>
> - **no game: no link dies unused, no gifts, nobody cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = never; 10,000 tokens; seeds 8101. Run `B1-10000-302b80-s8101`.
> - **no game: no link dies unused, no gifts, nobody cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = never, `redistribution` = local; 10,000 tokens; seeds 8102. Run `B1-10000-ae09f8-s8102`.
> - **no game: no link dies unused, no gifts, either end cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = never, `link_cut` = either; 10,000 tokens; seeds 8103. Run `B1-10000-007cc4-s8103`.
> - **no game: no link dies unused, no gifts, either end cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = never, `link_cut` = either, `redistribution` = local; 10,000 tokens; seeds 8104. Run `B1-10000-7f569a-s8104`.
> - **no game: no link dies unused, no gifts, both ends cut, the dead leave to anyone** — changes `game` = off, `prune_after` = never, `link_cut` = both; 10,000 tokens; seeds 8105. Run `B1-10000-db7c9d-s8105`.
> - **no game: no link dies unused, no gifts, both ends cut, the dead leave to the nearest** — changes `game` = off, `prune_after` = never, `link_cut` = both, `redistribution` = local; 10,000 tokens; seeds 8106. Run `B1-10000-62b6d0-s8106`.
> - **no game: no link dies unused, gifts, nobody cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = never, `allow_gifting` = on; 10,000 tokens; seeds 8107. Run `B1-10000-0f657d-s8107`.
> - **no game: no link dies unused, gifts, nobody cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = never, `allow_gifting` = on, `redistribution` = local; 10,000 tokens; seeds 8108. Run `B1-10000-678672-s8108`.
> - **no game: no link dies unused, gifts, either end cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = never, `allow_gifting` = on, `link_cut` = either; 10,000 tokens; seeds 8109. Run `B1-10000-e144ac-s8109`.
> - **no game: no link dies unused, gifts, either end cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = never, `allow_gifting` = on, `link_cut` = either, `redistribution` = local; 10,000 tokens; seeds 8110. Run `B1-10000-5006a3-s8110`.
> - **no game: no link dies unused, gifts, both ends cut, the dead leave to anyone** — changes `game` = off, `prune_after` = never, `allow_gifting` = on, `link_cut` = both; 10,000 tokens; seeds 8111. Run `B1-10000-69262f-s8111`.
> - **no game: no link dies unused, gifts, both ends cut, the dead leave to the nearest** — changes `game` = off, `prune_after` = never, `allow_gifting` = on, `link_cut` = both, `redistribution` = local; 10,000 tokens; seeds 8112. Run `B1-10000-53bc75-s8112`.
> - **no game: unused links die, no gifts, nobody cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = reproduction; 10,000 tokens; seeds 8113. Run `B1-10000-4c4cca-s8113`.
> - **no game: unused links die, no gifts, nobody cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = reproduction, `redistribution` = local; 10,000 tokens; seeds 8114. Run `B1-10000-8a3510-s8114`.
> - **no game: unused links die, no gifts, either end cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = reproduction, `link_cut` = either; 10,000 tokens; seeds 8115. Run `B1-10000-69b7f4-s8115`.
> - **no game: unused links die, no gifts, either end cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = reproduction, `link_cut` = either, `redistribution` = local; 10,000 tokens; seeds 8116. Run `B1-10000-ed5694-s8116`.
> - **no game: unused links die, no gifts, both ends cut, the dead leave to anyone** — changes `game` = off, `prune_after` = reproduction, `link_cut` = both; 10,000 tokens; seeds 8117. Run `B1-10000-1677ef-s8117`.
> - **no game: unused links die, no gifts, both ends cut, the dead leave to the nearest** — changes `game` = off, `prune_after` = reproduction, `link_cut` = both, `redistribution` = local; 10,000 tokens; seeds 8118. Run `B1-10000-97259d-s8118`.
> - **no game: unused links die, gifts, nobody cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = reproduction, `allow_gifting` = on; 10,000 tokens; seeds 8119. Run `B1-10000-e9538a-s8119`.
> - **no game: unused links die, gifts, nobody cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = reproduction, `allow_gifting` = on, `redistribution` = local; 10,000 tokens; seeds 8120. Run `B1-10000-970e54-s8120`.
> - **no game: unused links die, gifts, either end cuts, the dead leave to anyone** — changes `game` = off, `prune_after` = reproduction, `allow_gifting` = on, `link_cut` = either; 10,000 tokens; seeds 8121. Run `B1-10000-8d6c74-s8121`.
> - **no game: unused links die, gifts, either end cuts, the dead leave to the nearest** — changes `game` = off, `prune_after` = reproduction, `allow_gifting` = on, `link_cut` = either, `redistribution` = local; 10,000 tokens; seeds 8122. Run `B1-10000-095aad-s8122`.
> - **no game: unused links die, gifts, both ends cut, the dead leave to anyone** — changes `game` = off, `prune_after` = reproduction, `allow_gifting` = on, `link_cut` = both; 10,000 tokens; seeds 8123. Run `B1-10000-4999e3-s8123`.
> - **no game: unused links die, gifts, both ends cut, the dead leave to the nearest** — changes `game` = off, `prune_after` = reproduction, `allow_gifting` = on, `link_cut` = both, `redistribution` = local; 10,000 tokens; seeds 8124. Run `B1-10000-f5cd4c-s8124`.
> - **B1 with the game, for comparison** — changes nothing: B1 as it is; 10,000 tokens; seeds 8125 to 8126. Runs `B1-10000-s8125` … `B1-10000-s8126`.
>
> To make these runs again: `python3 gol_lab.py run E81`, or ▶ in the Research Notebook tab of a computer running `gol_server.py`. Each run writes its settings, seed and engine version beside its frames, in `GraphOfLifeRuns/<run>/meta.json` and `provenance.json`.
<!-- /runs -->

## How it will be read

- **The thesis.** Twelve of the 24 worlds have unused links that die. They
  are six pairs that differ in gifts alone. In each pair the world whose
  agents are older, by the [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above."), is noted.
- **Every world.** Whether it lived, died out or was stopped as too slow;
  its agents, links, births and culled agents; the links cut by choice and
  the links that died unused.
- **Every setting.** Its values against each other, over the worlds that
  share it.

## Where to go next

- [The settings](settings.md#game): the three new rules, one by one.
- [Agent islands: does one island take the world?](agent-islands.md): the
  other new kind of world, planned the same day.
- [Where the search stands](where-the-search-stands.md): what the notebook
  has found so far, and what is asked next.

## How this was made

The plan is `book/experiments/E81.json`, written by
`research/nogame/design.py`. The note on 60 links to an agent is from a
40-iteration check of all 24 combinations on the tests' world of 3,000
tokens, made while the settings were built; it is no run of the notebook.

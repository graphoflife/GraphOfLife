# Graph of Life — the Research Notebook

This notebook is a research programme, written down while it is carried out.
It asks one question: does any set of Graph of Life's rules make worlds that
pass the notebook's test of *open-ended evolution* over 100,000 [iterations](pages/one-iteration.md "One step of a world's time: a phase of reproduction, then a phase of the game.")?
Open-ended evolution is evolution that keeps producing new things without end,
and [What would count as open-ended evolution](pages/measuring-evolution.md#what-would-count-as-open-ended-evolution)
writes the test down.

- **What it asks now.** In every world played so far, evolution levels off,
  and no change of [settings](pages/settings.md "One number or switch of a run's rules, fixed before it starts.") has lifted the plateau
  ([Where the search stands](pages/where-the-search-stands.md)). So since
  3 December 2026 the notebook changes how a world is built, and reads what
  it recorded and never looked at: stakes pooled by family, an open economy,
  the tests never run, and rules made local.
- **How worlds are chosen.** By how they evolve, against null models; health
  only filters ([the health filter](pages/measuring-health.md#from-11-november-2026-health-as-a-filter)).
- **When it changed course.** The rule was: if no change of settings delays
  or lifts the plateau, the next step changes how a world is built, with an
  open economy or [brains](pages/the-brain.md "The neural network each agent decides with: inputs about itself and its neighbours, outputs that become its decisions.") that can grow. The experiment that was to decide it
  could not be judged; the experiments since decided it in effect.
- **A second aim.** Whether such rules grow a space of their own, with
  particles in it, is a separate track with its own question, in its own
  part.

Start anywhere. Every page says what it asks, and every word that needs
explaining links to the page that explains it. If you want a beginning, read
[What this notebook is about](pages/what-this-notebook-is-about.md), then the
pages on [how the simulation works](#how-the-simulation-works).

- [What this notebook is about](pages/what-this-notebook-is-about.md): the
  question, why it is asked, and how to read and check a page.
- [Where the search stands](pages/where-the-search-stands.md): everything
  looked at so far, what holds across it, and what is asked next.
- [Candidates for open-ended evolution](pages/candidates-for-open-ended-evolution.md):
  the worlds of round 3 that might keep evolving.
- [Glossary](pages/glossary.md): every term in one line.
- [How this notebook is written](pages/how-this-notebook-is-written.md): the
  rules of the research, and of its pages.
- [The lab, the engine and pilots](pages/runs-and-records.md#the-lab-the-engine-and-pilots): how an experiment is run
  and made again.

The pages fall into eight parts, each with its colour
([Parts, and what each page is](pages/how-this-notebook-is-written.md#parts-and-what-each-page-is)).
The Archive keeps what was done and found before 11 November 2026, and starts
shut. In the Research Notebook tab each part opens and shuts, every page wears its part's colour, and
a mark says what kind of page it is: a study, an experiment, a plan not played
yet, a reference page or a guide. The contents can also be sorted by date, by
title or by kind, filtered, and searched. In **Obsidian**, open the folder
`book/` as a vault: every link, figure and formula works there, and the graph
view shows how the pages hang together.

## Contents

<!-- contents -->
### Start

⬜ What the notebook asks, how to read it, and the ideas it builds on.

#### Start here

- [What this notebook is about](pages/what-this-notebook-is-about.md)
- [What open-ended evolution needs here: the map](pages/what-open-ended-evolution-needs-here.md)
- [Where the search stands](pages/where-the-search-stands.md)
- [A video: Graph of Life, built step by step](pages/the-video-script.md)
- [How this notebook is written](pages/how-this-notebook-is-written.md)
- [The ideas this builds on](pages/the-ideas-this-builds-on.md)

### Now: round 3 and its candidates

🟨 The research of the moment: round 3 of the screen of random worlds, its candidates for open-ended evolution, whether they evolved, and what is played next.

#### Round 3 of the random screen

- [A screen of random worlds](pages/a-screen-of-random-worlds.md)
- [Round 4: an open round of random worlds](pages/round-4-an-open-round.md)
- [Which worlds are healthy? Three orders](pages/which-worlds-are-healthy.md)
- [How the drawn settings shape a world](pages/how-the-drawn-settings-shape-a-world.md)
- [Candidates for open-ended evolution](pages/candidates-for-open-ended-evolution.md)
- [Did evolution happen? Fourteen ways to find out](pages/did-evolution-happen.md)
- [Did the brains get better? Round 3's eras against each other](pages/round-3-eras-against-each-other.md)
- [A hundred thousand iterations](pages/a-hundred-thousand-iterations.md)

### The rules

🟦 How a world works: tokens, agents and the network, one iteration, the brain, every setting, and the two baselines.

#### How the simulation works

- [The world: tokens, agents and a network](pages/the-world.md)
- [One iteration, step by step](pages/one-iteration.md)
- [The brain](pages/the-brain.md)
- [Questioning the mechanics](pages/questioning-the-mechanics.md)
- [Is a run reproducible?](pages/is-a-run-reproducible.md)
- [Every setting](pages/settings.md)

#### The baselines B1 and B2

- [B1 and B2: the two baselines](pages/b1-and-b2.md)

### What the worlds do

🟩 What the worlds do, where it still bears on the question: what the brains are and whether they matter, what keeps wealth spread, and other contests.

#### Wealth: who holds the tokens

- [What keeps wealth spread?](pages/what-keeps-wealth-spread.md)

#### Brains: what they are, and whether they matter

- [What the brains are like](pages/what-the-brains-are-like.md)
- [Do the brains matter?](pages/do-the-brains-matter.md)
- [Brains replaced by their average](pages/brains-replaced-by-their-average.md)
- [How big should a brain be?](pages/how-big-should-a-brain-be.md)

#### Groups and cooperation

- [Other contests: a lottery, and alliances](pages/another-game.md)

### Space and physics

🟪 The second aim, a track with its own question: does a world grow a space of its own, with locality and particles in it?

#### Space and dimension

- [Physical inspiration](pages/physical-inspiration.md)
- [Computational complexity: what a world costs to run](pages/computational-complexity.md)
- [Is a world a space? Dimension, and what folds it](pages/how-many-dimensions-does-a-world-have.md)
- [Local rules only](pages/local-rules-only.md)
- [How far does a difference travel?](pages/how-far-does-a-difference-travel.md)
- [Particles: patterns that outlast what carries them](pages/particles.md)
- [A world as a Wolfram model: rewrites, light cones and curvature](pages/a-world-as-a-wolfram-model.md)

### The search for open-ended evolution

🟧 How to tell whether evolution goes on and why it stops, strategies written by hand, rules without tuned numbers, and the open economy planned for when no setting lifts the plateau.

#### Does evolution keep going?

- [Does evolution keep going?](pages/how-to-tell-a-world-that-keeps-evolving.md)
- [How fast should brains change?](pages/how-fast-should-brains-change.md)
- [Every era against three](pages/every-era-against-three.md)
- [Why does evolution level off?](pages/why-does-evolution-level-off.md)
- [Are mutants as fit as their parents?](pages/are-mutants-as-fit-as-their-parents.md)
- [Does a smaller step restart evolution?](pages/does-a-smaller-step-restart-evolution.md)
- [A world of equals](pages/a-world-of-equals.md)
- [Stakes pooled by family](pages/stakes-pooled-by-family.md)
- [A source and a sink](pages/a-source-and-a-sink.md)
- [Can open-ended evolution happen here at all?](pages/can-open-ended-evolution-happen-here.md)
- [What the recorded worlds show](pages/what-the-recorded-worlds-show.md)
- [Do brains gain early, then stop, everywhere?](pages/do-brains-gain-early-everywhere.md)
- [Designing for open-ended evolution](pages/designing-for-open-ended-evolution.md)

#### Changing the rules

- [The simplest world, and one setting that may end it](pages/the-simplest-world.md)
- [Agent islands: does one island take the world?](pages/agent-islands.md)
- [A world without the game](pages/a-world-without-the-game.md)
- [Rules without numbers](pages/rules-without-numbers.md)
- [Locks and keys](pages/locks-and-keys.md)

#### Strategies written by hand

- [Can a strategy written by hand beat evolution?](pages/strategies-written-by-hand.md)
- [A hundred rules in one world](pages/a-hundred-rules-in-one-world.md)
- [Rules that remember](pages/rules-that-remember.md)
- [What a brain can compute](pages/what-a-brain-can-compute.md)
- [One agent in a sea of average agents](pages/one-agent-in-a-sea-of-average-agents.md)
- [The best rules two at a time](pages/the-best-rules-two-at-a-time.md)
- [Can evolution keep a good rule?](pages/can-evolution-keep-a-good-rule.md)
- [Why does a frozen rule lose ground?](pages/why-does-a-frozen-rule-lose-ground.md)
- [Does mutation hold the residents back?](pages/does-mutation-hold-the-residents-back.md)

### Methods and look-up

🔳 How runs are made and measured, the statistics, every simulation, and the rules and measures in detail.

#### Methods and statistics

- [How worlds are measured](pages/how-worlds-are-measured.md)
- [Every simulation: what was run, and what was measured](pages/every-simulation.md)

#### Reference: the rules and measures in detail

- [Glossary](pages/glossary.md)
- [The rules in detail](pages/rules-in-detail.md)
- [Measuring lives: births, deaths, ages and estates](pages/measuring-lives.md)
- [Measuring tokens: inequality and flow](pages/measuring-tokens.md)
- [Measuring a network: connections, hubs, distances and cuts](pages/measuring-networks.md)
- [Measuring space: dimension and the random twin](pages/measuring-space.md)
- [Measuring evolution: genotypes, eras and the open-ended test](pages/measuring-evolution.md)
- [Measuring health: criteria, the health bar and diversity](pages/measuring-health.md)
- [How runs are made, recorded and costed](pages/runs-and-records.md)
- [Statistics: the tools of the notebook](pages/statistics.md)

### Archive

🗄️ Frozen pages: what was done and found before 11 November 2026. B1 as it was described in October, how B2 was built, the search for a healthy, rich world with its pilots, the strategies planted in late worlds, rounds 1 and 2 of the screen, and side studies. They are kept so that every experiment can still be read and made again, and are not brought up to date as the research moves on.

#### B1, as described in October 2026

- [What B1 is, and what stood in its way](pages/what-the-baseline-world-is.md)
- [B1: lives and wealth](pages/b1-lives-and-wealth.md)
- [B1: the game and its flows](pages/b1-the-game-and-its-flows.md)
- [B1: the network, size and scaling](pages/b1-the-network-size-and-scaling.md)
- [B1: brains, lineages and messages](pages/b1-brains-lineages-and-messages.md)

#### Building B2, the healthy and rich search, and the pilots

- [Building B2, and the search for a healthy, rich world](pages/building-b2-and-the-search-for-a-healthy-rich-world.md)
- [Rounds 1 and 2 of the screen, and the criteria they were judged by](pages/rounds-1-and-2-of-the-screen.md)
- [What the switches did in pilots (indicative)](pages/what-the-switches-did-in-pilots.md)

#### Side studies

- [Crews, breeders and B1 raiders: Experiments 33 to 35](pages/crews-breeders-and-b1-raiders.md)
- [Cooperation, help and gliders (side study)](pages/cooperation-help-and-gliders.md)
- [Space at scale (side study)](pages/space-at-scale.md)
- [Measures, atlases and assembly (side studies)](pages/measures-atlases-and-assembly.md)
- [Measures of the archived studies](pages/measures-of-the-archived-studies.md)
<!-- /contents -->

## How our view changed

- **11 November 2026.** The front page now states the notebook's question as
  it stands: the open-ended test over 100,000 iterations, why evolution levels
  off, how worlds are chosen, when the notebook changes course, and the second
  aim. Until then it said that the notebook asks what the Graph of Life
  algorithm does, and whether a world of it can keep producing new things
  without end. Since this day the pages fall into eight parts, the last an
  Archive of frozen pages.

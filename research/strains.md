# Strain registry

Every algorithm variant an experiment has been run on. The scheme is defined in
`Research.md` §5.

**A strain is never removed and never redefined.** If a mechanic has to change
meaning, it gets a new name. This file is what makes a result from a year ago
still reproducible when six more mechanics exist.

```
gol-<SPEC>[+<mechanic>[=<value>]]...
```

- `SPEC` is bumped **only** for a change that cannot be expressed as an
  optional flag — a bug fix that alters results, or a change of a frozen
  default.
- Mechanics whose value equals the frozen default are **omitted**, which is why
  adding a new mechanic never changes an existing strain's name.
- Mechanics are listed alphabetically. A boolean that is on appears bare.

---

## SPEC 1

The algorithm as of `9cee9fd`. Implemented in `gol_config.py` as `SPEC`,
`MECHANICS`, `PARAMETERS` and `INFRASTRUCTURE`; `SimConfig.strain_id()` spells
the name. `tests/test_engine.py` asserts that every setting is classified as
exactly one of the three, so a new setting cannot be added without deciding
which it is.

### Mechanics — implemented, and settable

| mechanic | frozen default | notes |
|---|---|---|
| `brain_kind` | `float` | also `float16`, `binary` |
| `exchange_messages` | `true` | |
| `message_prepass` | `true` | |
| `allow_handover` | `true` | |
| `allow_revolutions` | `true` | the non-transitivity generator |
| `tokens_created_per_phase` | `0` | a magnitude, but 0 against anything else is a closed economy against one that mints — a different algorithm, not a different setting |
| `random_decisions` | `false` | the control: agents never read their inputs and every decision is taken from noise instead |
| `allow_gifting` | `false` | an agent may hand tokens to a neighbour during reproduction; the transfer is also flow, so it is the one way to deliberately keep a link that would otherwise lapse. Adds three output heads and the input flag saying whether a link is about to |
| `prune_after` | `blotto` | when unused links are cut: `blotto`, `reproduction` or `both`. Cutting after reproduction is what gives a gift somewhere to land |
| `inactive_window` | `phase` | how far back "used" looks: the phase just ended, or the last whole `iteration`. A newly made link counts as used either way |
| `redistribution` | `uniform` | how the estate of the dead is shared out. `by_tokens` weights it by what each survivor already holds, making every cull a concentration event; `poorest` raises the poorest to one level first; `newborns` and `parents` give it to this iteration's children or to their parents, once per child (`uniform` in an iteration without births) |
| `mutate_on_replication` | `false` | (was reserved, Research.md §4.1) a brain changes only when copied — into a newborn or into a node its owner won — never after the game where it sits |
| `incumbency` | `1.0` | the weight of an agent's own stake on its own node when the game decides who takes it. 1.5: an attacker needs more than one and a half times the home stake |
| `birth_links` | `0` | a newborn is joined to its parent and this many of the parent's neighbours, at random, before its own link choices |
| `mend_on_death` | `false` | when an agent dies, the groups of its neighbours not linked to one another are joined in a ring through their least-linked members; no death can split the graph, and no new link is a bridge |
| `prune_needs` | `0` | an unused link lapses only if its ends share this many neighbours; 2 means no pruning can cut the graph or leave anyone hanging on a single agent |
| `valence` | `0` | the most links a brain may choose to hold; birth links and mending are exempt; an agent at its limit cannot have a child |
| `keep_home` | `0.0` | at least this share of an agent's tokens (rounded up, at least one) stays home, and a parent keeps one: no agent can stake or breed itself to death |
| `max_age` | `0` | agents die at this age (0 = never) |
| `min_child` | `1` | the smallest endowment that makes a child |
| `mix_at_birth` | `false` | a newborn's brain is its parent's mixed with a random neighbour's before it mutates: each hidden unit whole (weights in, bias, weights out) and each output bias from one or the other by an even chance; a new genotype unless it is the parent's brain again |
| `link_search` | `off` | agents may reach beyond their neighbours to propose links: `jump` (a walk of as many steps as tokens spent in one iteration), `walk` (a scout one step further each iteration paid for) or `reach` (a jump whose steps are free, as many as the tokens held would pay for); a paid step costs one token, paid to the agent it enters |
| `link_steering` | `random` | which way a search steps: at random, or `looking` (to the neighbour the searcher would most like a link with) |
| `link_consent` | `mutual` | who must agree to a link a search proposes: both ends, or `forced` (only the searcher); never to or from an agent at its valence |
| `hidden_activation` | `sigmoid` | the curve of a hidden unit: `sigmoid`, or `tanh`, centred on zero, through which a change still passes in deep brains; float brains only |
| `contest` | `largest` | who takes a contested node: the largest stake (or a coalition), or `lottery`, a staker drawn in proportion to its weighed stake (Tullock's contest); the lottery needs `allow_revolutions=false` |
| `mate_pays` | `false` | under `mix_at_birth`, the mate pays the child what the parent gave, as far as it can and never its last token |
| `link_token` | `false` | every link holds one token, paid by its maker (no token, no link); a lapsing link gives it to one of its ends at random, a dead agent's link to the end that lives on, a handed link keeps it |
| `link_upkeep` | `off` | a brain may pay a token an iteration to keep a link (its UPKEEP head, never its last token): `paid_or_used` keeps a link paid for or used, `paid_only` only one paid for |
| `upkeep_to` | `end` | where upkeep goes: the link's other end, or the `estate` of the dead; needs `link_upkeep` |
| `cull` | `largest` | whether a piece cut off from the largest is removed at every cleanup; `off` lets every piece live on, so none is ever culled |
| `source` | `off` | `node`: the `tokens_created_per_phase` of each phase go to the agent on one node, the source, at the start of the phase, and not into the cleanup's pool; it starts on the first founder's node, stays with its node, and passes to the richest surviving neighbour when the node dies (a tie drawn at random), or is lost |
| `sink` | `off` | `agents`: after every game, before its cleanup, every agent holding a token pays one out of the world; one left with none starves |
| `islands` | `false` | an agent is an island: nodes joined to one another that share one brain, which also sees its island's tokens, nodes and foreign neighbours and those of each candidate's island; a node staked on by its own island alone is not contested, and a node that is won joins the winner's island; an island that falls apart splits, and each part but one takes a copy of the brain. `true`, or a table of the switches that differ: `births` (joined, mutant, always), `stakes` (summed, alone), `tokens` (node, island), `keeps` (nodes, tokens), `split` (changed, chance), `mutation` (island, node, births, split), each named in the strain as `islands.stakes=alone` |

The nine from `mutate_on_replication` to `min_child` were added together on
2026-10-12 for Part V of the book, from the pilots in `research/oee/` (`LOG.md`
there says which failure each answers). `mix_at_birth` and the three for links to strangers followed on 2026-10-16,
from the prototype's `mix` (`research/oee/pilots/proto.py`), the rule of the
pilot worlds that came closest to a healthy and diverse one (the book's Meta X).
The six from `hidden_activation` to `upkeep_to`, and `redistribution=local`
(each estate flowing through the network to the nearest of the living),
followed on 2026-10-24 from the author's walkthrough of every setting
(`research/screen/walkthrough.md`); `contest`, `mate_pays` and `link_token`
are the prototype's rules of those names, moved into the engine.

### What a new run is offered

The frozen defaults above say what `gol-1` means and never move. What the
new-simulation form arrives filled in with is a separate thing —
`NEW_RUN_DEFAULTS` in `gol_config.py` — and it is free to move as the evidence
does. Since 2026-10-02 it offers `gol-1+brain_kind=float16` — half-precision
brains, every other mechanic at its frozen value — with two parameters
changed: `message_amount=30` and `mutation_probability=0.2`. Parameters are
cited beside a strain, not in it. This is also the book's baseline B1.

Until then it offered

```
gol-1+allow_gifting+inactive_window=iteration+prune_after=reproduction
```

and runs started in that time announce themselves as that algorithm; every run
on disk keeps the name it was given. Verified by hashing three seeds over
fifteen iterations against the engine as it stood before those mechanics
existed: with all four at their frozen values the frames are identical.

### Mechanics — reserved, not yet implemented

Named and defaulted now on purpose, so the first experiment to turn one on does
not also get to choose what it is called. **They are not config fields**, so
they cannot be set — asking for one raises rather than silently producing a
strain name for a run that ignored it.

| mechanic | frozen default | section |
|---|---|---|
| `germline` | `false` | §4.2 |
| `token_colours` | `1` | §4.3 |
| `mutual_flow_yield` | `0` | §4.4 |
| `edge_proposal` | `false` | §4.5 |
| `growable_layers` | `false` | §4.6 |
| `local_rules` | `false` | §4.7 |
| `contracts` | `false` | §4.8 |
| `structure_replication` | `false` | §4.9 |

Implementing one means adding the field with exactly the default above and
adding it to `MECHANICS`. Nothing else — every existing strain keeps its name,
because a mechanic at its default is never listed.

### Parameters and infrastructure

`total_tokens`, `n_nodes`, `k_neighbors`, `rewire_p`, `hidden_layers`,
`brain_bits`, `message_amount`, `random_input_amount`, `mutation_probability`,
`mutation_noise_std`, `mutation_sparsity`, `extinction_threshold` and `seed`
are **parameters**. Cited with an experiment, not part of the strain —
otherwise every seed would be its own algorithm.

`checkpoint_every`, `export_every` and `export_decisions` are
**infrastructure** and affect only what is recorded.

### Where the strain is written

On every store that can be found on its own:

- **run metadata** — `gol_store.create_run`, and `gol_browser.create` for the
  browser backend, so both backends label a run the same way.
- **the checkpoint** — a `strain` array in the `.npz`. A checkpoint gets
  copied, shared and resumed elsewhere; without this it is a world with no way
  to say what rules it lived under.
- **the series cache** — `series.json` is the file an analysis actually loads,
  and a chart made from it should not have to go back to the run directory to
  learn which algorithm it is of.

---

## Strains used

| strain | mechanics on | first used | what for |
|---|---|---|---|
| `gol-1` | — (all defaults) | `9cee9fd` | The baseline. Everything in `Research.md` Appendix A. |
| `gol-1+random_decisions` | `random_decisions` | this commit | The control. Every other mechanic identical, so a difference between this and `gol-1` is attributable to the agents reading their inputs and to nothing else. |
| `gol-1+allow_gifting+brain_kind=float16+inactive_window=iteration+prune_after=reproduction` | `allow_gifting`, `brain_kind=float16`, `inactive_window=iteration`, `prune_after=reproduction` | the book's lab | The book's first baseline B1, on the morning of 2026-10-02: what a new run was offered then, on half-precision brains. Replaced the same day; its only runs, a first Experiment 1, are archived. |
| `gol-1+brain_kind=float16` | `brain_kind=float16` | the book's lab | The book's baseline B1 (`book/experiments/B1.json`) since 2026-10-02, and exactly what a new run is offered: half-precision brains, every other mechanic at its frozen value, with `message_amount=30` and `mutation_probability=0.2`. |
| `gol-1+brain_kind=float16+random_decisions` | `brain_kind=float16`, `random_decisions` | the book's lab | The control of the book's Chapter 41 (Do the brains matter?): the baseline B1 with every decision taken from noise instead of from the brains. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | The book's second baseline B2 (`book/experiments/B2.json`), a world that cannot break: every rule of Part V on, with one hidden layer of 16, eight-number messages and no pre-pass. Used by E14 · all the rules; E15 · B2; E16 · B2; E16 · no random inputs. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.01+max_age=100+mend_on_death+message_prepass=false+min_child=10+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.01`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | B2 or B1 with one rule of Part V changed: E15 · the last token kept. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mutate_on_replication+prune_needs=2` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mutate_on_replication`, `prune_needs=2` | the book's lab | B2 or B1 with one rule of Part V changed: E14 · no valence. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mutate_on_replication+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mutate_on_replication`, `valence=8` | the book's lab | B2 or B1 with one rule of Part V changed: E14 · any unused link lapses. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | B2 or B1 with one rule of Part V changed: E15 · children of any size. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+message_prepass=false+min_child=10+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `message_prepass=false`, `min_child=10`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | B2 or B1 with one rule of Part V changed: E14 · no mending. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+mend_on_death+message_prepass=false+min_child=10+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | B2 or B1 with one rule of Part V changed: E15 · no old age. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.5+max_age=100+mend_on_death+message_prepass=false+min_child=10+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.5`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | B2 or B1 with one rule of Part V changed: E15 · half kept. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+max_age=100+mend_on_death+message_prepass=false+min_child=10+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | B2 or B1 with one rule of Part V changed: E15 · nothing kept. |
| `gol-1+allow_handover=false+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | B2 or B1 with one rule of Part V changed: E14 · no links at birth. |
| `gol-1+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mutate_on_replication+prune_needs=2+valence=8` | `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | B2 or B1 with one rule of Part V changed: E14 · handover. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mix_at_birth+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mix_at_birth`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | B2 with every newborn's brain mixed from its parent's and a neighbour's (`mix_at_birth`): E17 · mixed at birth; E18 · the same five worlds played on to 50,000. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mix_at_birth+mix_mates=parents+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mix_at_birth`, `mix_mates=parents`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | B2 with every newborn's brain mixed from its parent's and a mate's, the mate only a neighbour with a living child of its own (`mix_mates=parents`): E19 · mixed at birth, parents as mates. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+link_consent=forced+link_search=reach+max_age=100+mend_on_death+message_prepass=false+min_child=10+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `link_consent=forced`, `link_search=reach`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | B2 whose agents may reach strangers with a free jump as far as their tokens would pay for, forced on the other end (`link_search=reach`, `link_consent=forced`): E20 · links to strangers, a free reach, forced. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.01+max_age=100+mend_on_death+message_prepass=false+min_child=10+mix_at_birth+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.01`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mix_at_birth`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | B2 with brains mixed at birth and only the last token kept at home (`mix_at_birth`, `keep_home=0.01`): E20 · mixed at birth, the last token kept. |
| `gol-1+allow_handover=false+allow_revolutions=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mix_at_birth+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `allow_revolutions=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mix_at_birth`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | B2 with brains mixed at birth and no revolutions (`mix_at_birth`, `allow_revolutions=false`): E21 · mixed at birth, no revolutions. |
| `gol-1+brain_kind=float16+mutate_on_replication` | `brain_kind=float16`, `mutate_on_replication` | the book's lab | B2 or B1 with one rule of Part V changed: E13 · one hidden layer, change only when copied. |

---

## Errata

Bugs fixed without a new SPEC, because no recorded run used the strains they
touched. The commit that fixed each is what separates the two meanings.

- **Binary brains with gifting** (`brain_kind=binary` with `allow_gifting`),
  fixed on 2026-10-09 in the commit that made `BinaryBrain.encode` read
  `SimConfig.input_kinds()`. The encoder cut every observation after one flag,
  but gifting puts two there: the at-risk flag was laddered as if it were a
  magnitude, and the last magnitude reached the brain as a raw number. The row
  count was unchanged, so no shape check saw it. No run of a binary brain with
  gifting had been made by the lab or the book. A checkpoint now records how
  many flags its brains read, and a binary+gifting checkpoint written before
  the fix is refused on resume, saying why.

---

## Recording an experiment

Four fields. The strain makes results comparable; the commit makes them
reproducible.

```
strain:  gol-1
setup:   total_tokens=2500 n_nodes=50 k_neighbors=6 hidden_layers=[12,10]
         mutation_probability=0.5
seeds:   1..30
commit:  9cee9fd
```

The strain does not pin bugs, and a bug that changes results is exactly the
thing that makes two runs of "the same" algorithm disagree. That is what
`commit` is for, and why it is not optional.
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mix_at_birth+mutate_on_replication+proto.mate_pays+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mix_at_birth`, `mutate_on_replication`, `proto.mate_pays`, `prune_needs=2`, `valence=8` | the book's lab | E22 · B2 with brains mixed at birth and a mate that pays its share (the pilots' rule, played by the prototype in the lab). |
| `gol-1+allow_gifting+allow_handover=false+brain_kind=float16+inactive_window=iteration+link_search=walk+min_child=10+mutate_on_replication+proto.came_from+proto.contest=lottery+proto.grow+proto.pool=genotype+prune_after=reproduction+valence=8` | `allow_gifting`, `allow_handover=false`, `brain_kind=float16`, `inactive_window=iteration`, `link_search=walk`, `min_child=10`, `mutate_on_replication`, `proto.came_from`, `proto.contest=lottery`, `proto.grow`, `proto.pool=genotype`, `prune_after=reproduction`, `valence=8` | the book's lab | E24 · the settings of the random search's best world, Z/r2-25 (the pilots' rules played by the prototype in the lab). |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mix_at_birth+mix_mates=parents+mutate_on_replication+prune_needs=2+redistribution=newborns+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mix_at_birth`, `mix_mates=parents`, `mutate_on_replication`, `prune_needs=2`, `redistribution=newborns`, `valence=8` | the book's lab | E31 · brains mixed at birth, parents as mates, and estate to the newborns. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mix_at_birth+mix_mates=parents+mutate_on_replication+prune_needs=2+redistribution=parents+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mix_at_birth`, `mix_mates=parents`, `mutate_on_replication`, `prune_needs=2`, `redistribution=parents`, `valence=8` | the book's lab | E31 · brains mixed at birth, parents as mates, and estate to the parents. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+mend_on_death+message_prepass=false+min_child=10+mix_at_birth+mix_mates=parents+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mix_at_birth`, `mix_mates=parents`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | E31 · brains mixed at birth, parents as mates, and no old age. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+incumbency=1.5+keep_home=0.3+max_age=100+message_prepass=false+min_child=10+mix_at_birth+mix_mates=parents+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `message_prepass=false`, `min_child=10`, `mix_at_birth`, `mix_mates=parents`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | E31 · brains mixed at birth, parents as mates, and deaths not mended. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+child_floor=neighbours+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mix_at_birth+mix_mates=parents+mutate_on_replication+prune_needs=2+redistribution=newborns+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `child_floor=neighbours`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mix_at_birth`, `mix_mates=parents`, `mutate_on_replication`, `prune_needs=2`, `redistribution=newborns`, `valence=8` | the book's lab | E32 · brains mixed at birth, parents as mates, estate to the newborns, a child as rich as its neighbours. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+child_floor=neighbours+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mix_at_birth+mix_mates=parents+mutate_on_replication+prune_needs=2+redistribution=parents+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `child_floor=neighbours`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mix_at_birth`, `mix_mates=parents`, `mutate_on_replication`, `prune_needs=2`, `redistribution=parents`, `valence=8` | the book's lab | E32 · brains mixed at birth, parents as mates, estate to the parents, a child as rich as its neighbours. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+child_floor=neighbours+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mix_at_birth+mix_mates=parents+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `child_floor=neighbours`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mix_at_birth`, `mix_mates=parents`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | E32 · brains mixed at birth, parents as mates, a child as rich as its neighbours. |
| `gol-1+allow_handover=false+birth_links=2+brain_kind=float16+child_floor=neighbours+incumbency=1.5+keep_home=0.3+max_age=100+mend_on_death+message_prepass=false+min_child=10+mutate_on_replication+prune_needs=2+valence=8` | `allow_handover=false`, `birth_links=2`, `brain_kind=float16`, `child_floor=neighbours`, `incumbency=1.5`, `keep_home=0.3`, `max_age=100`, `mend_on_death`, `message_prepass=false`, `min_child=10`, `mutate_on_replication`, `prune_needs=2`, `valence=8` | the book's lab | E36 · plain B2 with a child as rich as its neighbours. |
| `gol-1+brain_kind=float16+child_floor=neighbours` | `brain_kind=float16`, `child_floor=neighbours` | the book's lab | E37 · B1 with a child as rich as its neighbours. |
| `gol-1+allow_gifting+allow_handover=false+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_token+mend_on_death+message_prepass=false+mutate_on_replication` | `allow_gifting`, `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_token`, `mend_on_death`, `message_prepass=false`, `mutate_on_replication` | the book's lab | E43 · round 3's s3004, played again at 50,000 tokens. |
| `gol-1+allow_gifting+allow_handover=false+brain_kind=float16+hidden_activation=tanh+link_consent=forced+link_search=jump+link_token+mend_on_death+message_prepass=false+mutate_on_replication+redistribution=newborns+valence=16` | `allow_gifting`, `allow_handover=false`, `brain_kind=float16`, `hidden_activation=tanh`, `link_consent=forced`, `link_search=jump`, `link_token`, `mend_on_death`, `message_prepass=false`, `mutate_on_replication`, `redistribution=newborns`, `valence=16` | the book's lab | E43 · round 3's s3008, played again at 50,000 tokens. |
| `gol-1+allow_handover=false+allow_revolutions=false+brain_kind=float16+hidden_activation=tanh+link_search=reach+link_upkeep=paid_or_used+mend_on_death+message_prepass=false+mutate_on_replication+redistribution=children+upkeep_to=estate` | `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `hidden_activation=tanh`, `link_search=reach`, `link_upkeep=paid_or_used`, `mend_on_death`, `message_prepass=false`, `mutate_on_replication`, `redistribution=children`, `upkeep_to=estate` | the book's lab | E43 · round 3's s3016, played again at 50,000 tokens. |
| `gol-1+allow_gifting+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_search=reach+link_token+mate_pays+mend_on_death+mix_at_birth+mix_mates=parents+redistribution=children+valence=8` | `allow_gifting`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_search=reach`, `link_token`, `mate_pays`, `mend_on_death`, `mix_at_birth`, `mix_mates=parents`, `redistribution=children`, `valence=8` | the book's lab | E43 · round 3's s3018, played again at 50,000 tokens. |
| `gol-1+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_search=reach+link_steering=looking+link_token+link_upkeep=paid_or_used+mend_on_death+mutate_on_replication+redistribution=children+self_message=largest` | `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_search=reach`, `link_steering=looking`, `link_token`, `link_upkeep=paid_or_used`, `mend_on_death`, `mutate_on_replication`, `redistribution=children`, `self_message=largest` | the book's lab | E43 · round 3's s3019, played again at 50,000 tokens. |
| `gol-1+allow_handover=false+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_search=walk+link_steering=looking+mend_on_death+message_prepass=false` | `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_search=walk`, `link_steering=looking`, `mend_on_death`, `message_prepass=false` | the book's lab | E43 · round 3's s3022, played again at 50,000 tokens. |
| `gol-1+allow_gifting+allow_handover=false+allow_revolutions=false+brain_kind=float16+hidden_activation=tanh+link_token+link_upkeep=paid_only+mend_on_death+redistribution=parents` | `allow_gifting`, `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `hidden_activation=tanh`, `link_token`, `link_upkeep=paid_only`, `mend_on_death`, `redistribution=parents` | the book's lab | E43 · round 3's s3023, played again at 50,000 tokens. |
| `gol-1+allow_gifting+brain_kind=float16+hidden_activation=tanh+link_token+link_upkeep=paid_or_used+mend_on_death+message_prepass=false+redistribution=poorest` | `allow_gifting`, `brain_kind=float16`, `hidden_activation=tanh`, `link_token`, `link_upkeep=paid_or_used`, `mend_on_death`, `message_prepass=false`, `redistribution=poorest` | the book's lab | E43 · round 3's s3024, played again at 50,000 tokens. |
| `gol-1+allow_revolutions=false+brain_kind=float16+hidden_activation=tanh+mend_on_death+mutate_on_replication+redistribution=newborns+valence=16` | `allow_revolutions=false`, `brain_kind=float16`, `hidden_activation=tanh`, `mend_on_death`, `mutate_on_replication`, `redistribution=newborns`, `valence=16` | the book's lab | E43 · round 3's s3026, played again at 50,000 tokens. |
| `gol-1+allow_handover=false+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_upkeep=paid_only+mend_on_death+mutate_on_replication+redistribution=poorest+upkeep_to=estate` | `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_upkeep=paid_only`, `mend_on_death`, `mutate_on_replication`, `redistribution=poorest`, `upkeep_to=estate` | the book's lab | E43 · round 3's s3030, played again at 50,000 tokens. |
| `gol-1+allow_gifting+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_consent=forced+link_search=jump+link_steering=looking+link_upkeep=paid_or_used+mate_pays+mend_on_death+message_prepass=false+mix_at_birth+mix_mates=parents` | `allow_gifting`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_consent=forced`, `link_search=jump`, `link_steering=looking`, `link_upkeep=paid_or_used`, `mate_pays`, `mend_on_death`, `message_prepass=false`, `mix_at_birth`, `mix_mates=parents` | the book's lab | E43 · round 3's s3042, played again at 50,000 tokens. |
| `gol-1+allow_gifting+brain_kind=float16+hidden_activation=tanh+link_search=walk+link_token+link_upkeep=paid_only+mend_on_death+message_prepass=false+redistribution=parents` | `allow_gifting`, `brain_kind=float16`, `hidden_activation=tanh`, `link_search=walk`, `link_token`, `link_upkeep=paid_only`, `mend_on_death`, `message_prepass=false`, `redistribution=parents` | the book's lab | E43 · round 3's s3045, played again at 50,000 tokens. |
| `gol-1+allow_gifting+allow_handover=false+brain_kind=float16+hidden_activation=tanh+link_consent=forced+link_search=walk+link_steering=looking+link_token+link_upkeep=paid_or_used+mutate_on_replication+redistribution=children+upkeep_to=estate+valence=16` | `allow_gifting`, `allow_handover=false`, `brain_kind=float16`, `hidden_activation=tanh`, `link_consent=forced`, `link_search=walk`, `link_steering=looking`, `link_token`, `link_upkeep=paid_or_used`, `mutate_on_replication`, `redistribution=children`, `upkeep_to=estate`, `valence=16` | the book's lab | E43 · round 3's s3051, played again at 50,000 tokens. |
| `gol-1+allow_handover=false+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_search=walk+link_steering=looking+link_token+link_upkeep=paid_or_used+mend_on_death+mutate_on_replication+redistribution=parents` | `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_search=walk`, `link_steering=looking`, `link_token`, `link_upkeep=paid_or_used`, `mend_on_death`, `mutate_on_replication`, `redistribution=parents` | the book's lab | E43 · round 3's s3054, played again at 50,000 tokens. |
| `gol-1+allow_handover=false+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_search=reach+mix_at_birth+mix_mates=parents+redistribution=newborns` | `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_search=reach`, `mix_at_birth`, `mix_mates=parents`, `redistribution=newborns` | the book's lab | E43 · round 3's s3057, played again at 50,000 tokens. |
| `gol-1+allow_handover=false+brain_kind=float16+hidden_activation=tanh+link_consent=forced+link_search=walk+link_token+mend_on_death+message_prepass=false+mutate_on_replication+redistribution=children` | `allow_handover=false`, `brain_kind=float16`, `hidden_activation=tanh`, `link_consent=forced`, `link_search=walk`, `link_token`, `mend_on_death`, `message_prepass=false`, `mutate_on_replication`, `redistribution=children` | the book's lab | E43 · round 3's s3058, played again at 50,000 tokens. |
| `gol-1+allow_gifting+brain_kind=float16+hidden_activation=tanh+link_search=jump+link_token+mend_on_death+redistribution=children+valence=16` | `allow_gifting`, `brain_kind=float16`, `hidden_activation=tanh`, `link_search=jump`, `link_token`, `mend_on_death`, `redistribution=children`, `valence=16` | the book's lab | E43 · round 3's s3080, played again at 50,000 tokens. |
| `gol-1+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_consent=forced+link_search=jump+link_steering=looking+link_upkeep=paid_or_used+message_prepass=false+redistribution=parents+self_message=largest+upkeep_to=estate` | `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_consent=forced`, `link_search=jump`, `link_steering=looking`, `link_upkeep=paid_or_used`, `message_prepass=false`, `redistribution=parents`, `self_message=largest`, `upkeep_to=estate` | the book's lab | E43 · round 3's s3087, played again at 50,000 tokens. |
| `gol-1+allow_gifting+allow_handover=false+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_search=jump+link_steering=looking+link_upkeep=paid_only+mend_on_death+redistribution=poorest+self_message=largest+upkeep_to=estate` | `allow_gifting`, `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_search=jump`, `link_steering=looking`, `link_upkeep=paid_only`, `mend_on_death`, `redistribution=poorest`, `self_message=largest`, `upkeep_to=estate` | the book's lab | E43 · round 3's s3094, played again at 50,000 tokens. |
| `gol-1+allow_revolutions=false+brain_kind=float16+hidden_activation=tanh+link_search=walk+link_upkeep=paid_only+mend_on_death+message_prepass=false+mutate_on_replication+redistribution=newborns+self_message=largest` | `allow_revolutions=false`, `brain_kind=float16`, `hidden_activation=tanh`, `link_search=walk`, `link_upkeep=paid_only`, `mend_on_death`, `message_prepass=false`, `mutate_on_replication`, `redistribution=newborns`, `self_message=largest` | the book's lab | E43 · round 3's s3095, played again at 50,000 tokens. |
| `gol-1+allocation=weakest_first+allow_gifting+allow_handover=false+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_consent=forced+link_search=reach+mate_pays+mix_at_birth+mix_mates=parents+mutate_on_replication+redistribution=parents+self_message=largest` | `allocation=weakest_first`, `allow_gifting`, `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_consent=forced`, `link_search=reach`, `mate_pays`, `mix_at_birth`, `mix_mates=parents`, `mutate_on_replication`, `redistribution=parents`, `self_message=largest` | the book's lab | E43 · round 3's s4002 weakest first, played again at 50,000 tokens. |
| `gol-1+allocation=weakest_first+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_search=walk+link_steering=looking+link_token+mate_pays+mix_at_birth+mix_mates=parents+redistribution=newborns` | `allocation=weakest_first`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_search=walk`, `link_steering=looking`, `link_token`, `mate_pays`, `mix_at_birth`, `mix_mates=parents`, `redistribution=newborns` | the book's lab | E43 · round 3's s4004 weakest first, played again at 50,000 tokens. |
| `gol-1+allocation=strongest_first+allow_gifting+brain_kind=float16+hidden_activation=tanh+link_token+link_upkeep=paid_or_used+mend_on_death+message_prepass=false+mutate_on_replication+redistribution=poorest+upkeep_to=estate` | `allocation=strongest_first`, `allow_gifting`, `brain_kind=float16`, `hidden_activation=tanh`, `link_token`, `link_upkeep=paid_or_used`, `mend_on_death`, `message_prepass=false`, `mutate_on_replication`, `redistribution=poorest`, `upkeep_to=estate` | the book's lab | E43 · round 3's s4006 strongest first, played again at 50,000 tokens. |
| `gol-1+allocation=weakest_first+allow_gifting+allow_handover=false+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+message_prepass=false+redistribution=parents` | `allocation=weakest_first`, `allow_gifting`, `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `message_prepass=false`, `redistribution=parents` | the book's lab | E43 · round 3's s4008 weakest first, played again at 50,000 tokens. |
| `gol-1+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_token+mend_on_death+mix_at_birth+mix_mates=parents+redistribution=newborns+self_message=largest` | `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_token`, `mend_on_death`, `mix_at_birth`, `mix_mates=parents`, `redistribution=newborns`, `self_message=largest` | the book's lab | E43 · round 3's s3005, played again at 50,000 tokens (added 9 November 2026, on the shortlist since health counts agents on loops per link). |
| `gol-1+allow_gifting+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_consent=forced+link_search=walk+link_steering=looking+link_token+link_upkeep=paid_or_used+mend_on_death+message_prepass=false+mutate_on_replication+redistribution=poorest+upkeep_to=estate` | `allow_gifting`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_consent=forced`, `link_search=walk`, `link_steering=looking`, `link_token`, `link_upkeep=paid_or_used`, `mend_on_death`, `message_prepass=false`, `mutate_on_replication`, `redistribution=poorest`, `upkeep_to=estate` | the book's lab | E43 · round 3's s3006, played again at 50,000 tokens (added 9 November 2026, on the shortlist since health counts agents on loops per link). |
| `gol-1+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_consent=forced+link_search=reach+mend_on_death+message_prepass=false+redistribution=local` | `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_consent=forced`, `link_search=reach`, `mend_on_death`, `message_prepass=false`, `redistribution=local` | the book's lab | E43 · round 3's s3064, played again at 50,000 tokens (added 9 November 2026, on the shortlist since health counts agents on loops per link). |
| `gol-1+allow_gifting+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_search=jump+link_steering=looking+mend_on_death+mutate_on_replication+redistribution=local+self_message=largest+valence=8` | `allow_gifting`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_search=jump`, `link_steering=looking`, `mend_on_death`, `mutate_on_replication`, `redistribution=local`, `self_message=largest`, `valence=8` | the book's lab | E43 · round 3's s3093, played again at 50,000 tokens (added 9 November 2026, on the shortlist since health counts agents on loops per link). |
| `gol-1+allow_handover=false+brain_kind=float16+hidden_activation=tanh+link_consent=forced+link_search=walk+link_token+mend_on_death+message_prepass=false+mutate_on_replication+redistribution=children+self_message=largest` | `allow_handover=false`, `brain_kind=float16`, `hidden_activation=tanh`, `link_consent=forced`, `link_search=walk`, `link_token`, `mend_on_death`, `message_prepass=false`, `mutate_on_replication`, `redistribution=children`, `self_message=largest` | the book's lab | E46 · round 3's s3058 at 10,000 tokens with the other message to oneself (`self_message` = largest). |
| `gol-1+allow_handover=false+brain_kind=float16+hidden_activation=tanh+link_consent=forced+link_search=walk+link_token+mend_on_death+message_prepass=false+mutate_on_replication+redistribution=children+revolt_tokens=separate` | `allow_handover=false`, `brain_kind=float16`, `hidden_activation=tanh`, `link_consent=forced`, `link_search=walk`, `link_token`, `mend_on_death`, `message_prepass=false`, `mutate_on_replication`, `redistribution=children`, `revolt_tokens=separate` | the book's lab | E46 · round 3's s3058 at 10,000 tokens with revolutionary tokens that count for the coalition alone (`revolt_tokens` = separate). |
| `gol-1+allow_handover=false+brain_kind=float16+hidden_activation=tanh+link_consent=forced+link_search=walk+link_token+mend_on_death+message_prepass=false+mutate_on_replication+pool=family+redistribution=children` | `allow_handover=false`, `brain_kind=float16`, `hidden_activation=tanh`, `link_consent=forced`, `link_search=walk`, `link_token`, `mend_on_death`, `message_prepass=false`, `mutate_on_replication`, `pool=family`, `redistribution=children` | the book's lab | E46 · round 3's s3058 at 10,000 tokens with stakes pooled by family (`pool` = family, `tag_rate` 0.05). |
| `gol-1+allocation=strongest_first+allow_gifting+allow_revolutions=false+brain_kind=float16+contest=lottery+hidden_activation=tanh+link_upkeep=paid_or_used+mutate_on_replication+redistribution=parents+self_message=largest+valence=16` | `allocation=strongest_first`, `allow_gifting`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `hidden_activation=tanh`, `link_upkeep=paid_or_used`, `mutate_on_replication`, `redistribution=parents`, `self_message=largest`, `valence=16` | the book's lab | E48 · round 3's s4003 strongest first (rank 1 of the evolution rank), played fresh at 10,000 tokens for 100,000 iterations (added 22 November 2026). |
| `gol-1+allow_handover=false+brain_kind=float16+hidden_activation=tanh+inherited_step+link_consent=forced+link_search=walk+link_token+mend_on_death+message_prepass=false+mutate_on_replication+redistribution=children` | `allow_handover=false`, `brain_kind=float16`, `hidden_activation=tanh`, `inherited_step`, `link_consent=forced`, `link_search=walk`, `link_token`, `mend_on_death`, `message_prepass=false`, `mutate_on_replication`, `redistribution=children` | the book's lab | E58 · the rules of round 3's s3058 with a step each brain inherits (`inherited_step`), from founders at 10,000 and 40,000 tokens (added 24 November 2026). |
| `gol-1+allow_handover=false+brain_kind=float16+hidden_activation=tanh+link_consent=forced+link_search=walk+link_token+mend_on_death+message_prepass=false+mutate_on_replication+redistribution=children+wealth_guard=heads` | `allow_handover=false`, `brain_kind=float16`, `hidden_activation=tanh`, `link_consent=forced`, `link_search=walk`, `link_token`, `mend_on_death`, `message_prepass=false`, `mutate_on_replication`, `redistribution=children`, `wealth_guard=heads` | the book's lab | E69 · the rules of round 3's s3058 with a coalition counted by heads (`wealth_guard` = heads), played on from a kept world at 40,000 tokens with mutations of 30 and 50 numbers (added 27 November 2026). |
| `gol-1+allow_handover=false+allow_revolutions=false+brain_kind=float16+contest=lottery+exchange_messages=false+message_prepass=false+mutate_on_replication` | `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `exchange_messages=false`, `message_prepass=false`, `mutate_on_replication` | the book's lab | E79 · the simplest world (B1's brain, a raffle): B1 without messages, handed-over links or coalitions, a brain changed only when it is copied, at 10,000 tokens (added 3 December 2026). |
| `gol-1+allow_handover=false+allow_revolutions=false+brain_kind=float16+exchange_messages=false+message_prepass=false+mutate_on_replication` | `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `exchange_messages=false`, `message_prepass=false`, `mutate_on_replication` | the book's lab | E79 · the simplest world (B1's brain, the highest bidder): B1 without messages, handed-over links or coalitions, a brain changed only when it is copied, at 10,000 tokens (added 3 December 2026). |
| `gol-1+allow_handover=false+allow_revolutions=false+brain_kind=float16+contest=lottery+exchange_messages=false+message_prepass=false+mutate_on_replication+redistribution=by_tokens` | `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `exchange_messages=false`, `message_prepass=false`, `mutate_on_replication`, `redistribution=by_tokens` | the book's lab | E79 · the simplest world (B1's brain, a raffle, and the rich inherit): B1 without messages, handed-over links or coalitions, a brain changed only when it is copied, at 10,000 tokens (added 3 December 2026). |
| `gol-1+allow_handover=false+allow_revolutions=false+brain_kind=float16+contest=lottery+exchange_messages=false+hidden_activation=tanh+message_prepass=false+mutate_on_replication` | `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `exchange_messages=false`, `hidden_activation=tanh`, `message_prepass=false`, `mutate_on_replication` | the book's lab | E79 · the simplest world (a small brain that sees, a raffle): B1 without messages, handed-over links or coalitions, a brain changed only when it is copied, at 10,000 tokens (added 3 December 2026). |
| `gol-1+allow_handover=false+allow_revolutions=false+brain_kind=float16+exchange_messages=false+hidden_activation=tanh+message_prepass=false+mutate_on_replication` | `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `exchange_messages=false`, `hidden_activation=tanh`, `message_prepass=false`, `mutate_on_replication` | the book's lab | E79 · the simplest world (a small brain that sees, the highest bidder): B1 without messages, handed-over links or coalitions, a brain changed only when it is copied, at 10,000 tokens (added 3 December 2026). |
| `gol-1+allow_handover=false+allow_revolutions=false+brain_kind=float16+contest=lottery+exchange_messages=false+hidden_activation=tanh+message_prepass=false+mutate_on_replication+redistribution=by_tokens` | `allow_handover=false`, `allow_revolutions=false`, `brain_kind=float16`, `contest=lottery`, `exchange_messages=false`, `hidden_activation=tanh`, `message_prepass=false`, `mutate_on_replication`, `redistribution=by_tokens` | the book's lab | E79 · the simplest world (a small brain that sees, a raffle, and the rich inherit): B1 without messages, handed-over links or coalitions, a brain changed only when it is copied, at 10,000 tokens (added 3 December 2026). |

## Screens

A screen draws each of its worlds' settings at random (`gol_screen.py`), so each world may be a strain
of its own. The plan is their record: its sampler and seed give every draw again, and each run keeps its
settings in its `meta.json`.

| screen | worlds | sampler | where |
|---|---|---|---|
| `E38` | 50 drawn, and 2 of B2 at 20,000 tokens for reference | 1, round seed 1 | the book's lab |
| `E39` | 50 drawn, and 2 of B2 at 20,000 tokens for reference; withdrawn unplayed on 2026-10-24 | 1, round seed 2 | the book's lab |
| `E40` | 100 drawn at 30,000 tokens, no reference worlds; 16 of them given up unplayed on 2026-10-28 (`skip`), so 84 are played | 2, round seed 3 | the book's lab |
| `E41` | 8 drawn at 30,000 tokens, every world's stakes placed a token at a time, weakest first (`fixed`: `allocation=weakest_first`); the same draws and seeds as E42 | 2, round seed 4 | the book's lab |
| `E42` | 8 drawn at 30,000 tokens, every world's stakes placed a token at a time, strongest first (`fixed`: `allocation=strongest_first`); the same draws and seeds as E41 | 2, round seed 4 | the book's lab |

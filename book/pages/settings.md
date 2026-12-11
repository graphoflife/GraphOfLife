# Every setting

> [!question] Questions of this page
> - What fixes a run of Graph of Life before it starts?
> - What does each setting do, and which values can it take?
> - What is each setting in the two baselines, B1 and B2?

## In short

A run of Graph of Life is fixed by two things: its **settings** and its
**seed** ([Seeds and the random stream](rules-in-detail.md#seeds-and-the-random-stream)). A setting is one
number or switch of a run's rules, fixed before the run starts. The settings
say how many tokens there are, how large the brains are, and which rules are
on. This page lists every setting that decides a world, and one more,
`archive_every`, that decides what a run keeps. It says what each does, and gives its
value in the two baselines, B1 and B2
([B1 and B2: the two baselines](b1-and-b2.md)). An experiment starts from one
baseline and changes a few settings; its box of runs says which.

## How to read an entry

Each entry below is headed by the setting's name, spelt as the program and
the plans spell it. It says what the setting does, which values it can take,
and what each value means. For most of the rules added later, 0 or off is the
old rule. If a setting works only together with another one, the entry says
which. Its value in the two baselines is in [At a glance](#at-a-glance), as
the plans `book/experiments/B1.json` and `B2.json` define them. An entry gives
it again only where it needs a word more.

Three letters come back often. *T* is the number of tokens, and *n* the
number of founders. *k* is the number of neighbours each founder starts with
in the ring.

## At a glance

Every setting, with its value in each baseline. A name leads to its entry.

<!-- table catalogue/glance -->
| setting | B1 | B2 | in a few words |
|---|---|---|---|
| [`total_tokens`](settings.md#total_tokens) | 10,000 | 10,000 | tokens in the world, chosen per experiment |
| [`n_nodes`](settings.md#n_nodes) | 0 | 0 | how many founders (0: one per 100 tokens) |
| [`k_neighbors`](settings.md#k_neighbors) | 0 | 0 | neighbours in the starting ring (0: by the founders' number) |
| [`rewire_p`](settings.md#rewire_p) | 0.2 | 0.2 | shortcuts in the starting ring |
| [`hidden_layers`](settings.md#hidden_layers) | 50, 45, 40, 35, 30 | 16 | the brain's hidden layers |
| [`hidden_activation`](settings.md#hidden_activation) | sigmoid | sigmoid | the curve of a hidden unit |
| [`brain_kind`](settings.md#brain_kind) | float16 | float16 | how weights are stored |
| [`brain_bits`](settings.md#brain_bits) | 16 | 16 | only for binary brains |
| [`message_amount`](settings.md#message_amount) | 30 | 8 | numbers per message |
| [`random_input_amount`](settings.md#random_input_amount) | 5 | 5 | random inputs per look |
| [`exchange_messages`](settings.md#exchange_messages) | on | on | messages at all |
| [`message_prepass`](settings.md#message_prepass) | on | off | a look that only talks |
| [`sense_time`](settings.md#sense_time) | off | off | a brain sees the phase and its age |
| [`sense_last_game`](settings.md#sense_last_game) | off | off | a brain remembers the last game |
| [`sense_gifts`](settings.md#sense_gifts) | off | off | a brain remembers the last gifts |
| [`allow_handover`](settings.md#allow_handover) | on | off | parents hand connections to children |
| [`allow_revolutions`](settings.md#allow_revolutions) | on | on | coalitions can take nodes |
| [`contest`](settings.md#contest) | largest | largest | who takes a contested node |
| [`locks`](settings.md#locks) | off | off | a stake counts only where its key opens the lock |
| [`allocation`](settings.md#allocation) | full | full | how the game's stakes are placed |
| [`revolt_tokens`](settings.md#revolt_tokens) | both | both | what a revolutionary token counts for |
| [`wealth_guard`](settings.md#wealth_guard) | off | off | a rule that wealth cannot break |
| [`pool`](settings.md#pool) | off | off | stakes pooled by kin |
| [`islands`](settings.md#islands) | off | off | an agent is an island of nodes |
| [`game`](settings.md#game) | on | on | whether the game is played |
| [`network`](settings.md#network) | free | free | the network never changes |
| [`link_cut`](settings.md#link_cut) | off | off | links an agent cuts by choice |
| [`allow_gifting`](settings.md#allow_gifting) | off | off | gifts of tokens |
| [`random_decisions`](settings.md#random_decisions) | off | off | the control without brains |
| [`prune_after`](settings.md#prune_after) | blotto | blotto | when unused connections are cut |
| [`inactive_window`](settings.md#inactive_window) | phase | phase | how long a connection may be unused |
| [`redistribution`](settings.md#redistribution) | uniform | uniform | who gets the tokens of the dead |
| [`tokens_created_per_phase`](settings.md#tokens_created_per_phase) | 0 | 0 | new tokens per cleanup |
| [`source`](settings.md#source) | off | off | tokens come in on one node |
| [`sink`](settings.md#sink) | off | off | every agent pays a token a game |
| [`cull`](settings.md#cull) | largest | largest | pieces cut off are removed |
| [`mutate_on_replication`](settings.md#mutate_on_replication) | off | on | brains change only when copied |
| [`inherited_step`](settings.md#inherited_step) | off | off | each brain inherits how much it mutates |
| [`incumbency`](settings.md#incumbency) | 1 | 1.5 | home advantage in the game |
| [`birth_links`](settings.md#birth_links) | 0 | 2 | links a newborn is born with |
| [`mend_on_death`](settings.md#mend_on_death) | off | on | no death splits the world |
| [`prune_needs`](settings.md#prune_needs) | 0 | 2 | only redundant connections lapse |
| [`valence`](settings.md#valence) | 0 | 8 | most connections a brain may choose |
| [`link_token`](settings.md#link_token) | off | off | every link holds a token |
| [`link_upkeep`](settings.md#link_upkeep) | off | off | links kept by paying for them |
| [`upkeep_to`](settings.md#upkeep_to) | end | end | where a link's upkeep goes |
| [`keep_home`](settings.md#keep_home) | 0 | 0.3 | a share of the tokens stays at home |
| [`max_age`](settings.md#max_age) | 0 | 100 | the longest life |
| [`buy_life`](settings.md#buy_life) | off | off | the old may buy more life |
| [`min_child`](settings.md#min_child) | 1 | 10 | the smallest child |
| [`child_floor`](settings.md#child_floor) | fixed | fixed | the least a child may start with |
| [`mix_at_birth`](settings.md#mix_at_birth) | off | off | a newborn's brain mixed from two |
| [`mix_mates`](settings.md#mix_mates) | any | any | who may be the mate |
| [`mate_pays`](settings.md#mate_pays) | off | off | the mate pays for the child too |
| [`self_message`](settings.md#self_message) | own | own | what an agent writes to itself |
| [`link_search`](settings.md#link_search) | off | off | links to strangers, found by a search |
| [`link_steering`](settings.md#link_steering) | random | random | which way a search steps |
| [`link_consent`](settings.md#link_consent) | mutual | mutual | who must agree to a link found |
| [`proto`](settings.md#proto) | none | none | the pilots' rules, by name |
| [`mutation_probability`](settings.md#mutation_probability) | 0.2 | 0.2 | how often a brain changes |
| [`mutation_noise_std`](settings.md#mutation_noise_std) | 0.2 | 0.2 | how big a change is |
| [`mutation_sparsity`](settings.md#mutation_sparsity) | 0.1 | 0.1 | how many weights a change touches |
| [`mutation_numbers`](settings.md#mutation_numbers) | 0 | 0 | a change of exactly so many numbers |
| [`tag_rate`](settings.md#tag_rate) | 0 | 0 | how often a change starts a family |
| [`extinction_threshold`](settings.md#extinction_threshold) | 20 | 20 | when a world counts as dead |
<!-- /table -->

Two more settings, [`archive_every`](#archive_every) and
[`record_lines`](#record_lines), say what a run keeps, not what happens in it.

## The world and its start

How many tokens a world holds, and the ring of founders it starts as
([The starting ring](rules-in-detail.md#the-starting-ring)).

### total_tokens

The number of tokens in the world, *T*. Tokens are never made or destroyed,
so all agents' tokens add up to *T* after every phase of every
[iteration](one-iteration.md).
Only [`tokens_created_per_phase`](#tokens_created_per_phase) above 0 could add
tokens, and only a [`sink`](#sink) could take them away; no run of this
notebook uses either. Every living agent holds at least
one token, so a world can never hold more than *T* agents.

The pages on how the simulation works teach with *T* = 10,000. The study of
the baseline uses *T* = 100,000.
[How does a world's size follow its tokens?](b1-the-network-size-and-scaling.md#worlds-of-many-sizes)
varies it from 800 to 409,600.

**B1 and B2:** 10,000 for a plan that names no size; every experiment chooses
its own.

### n_nodes

How many **founders** the world starts with. The value 0 means one founder
per hundred tokens:

$$
n = \left\lfloor \frac{T}{100} \right\rfloor ,
$$

where ⌊*x*⌋ is *x* rounded down. With *T* = 10,000 that is 100 founders. Each
founder gets ⌊*T*/*n*⌋ tokens. What the division leaves over is dealt out by
one [multinomial draw](rules-in-detail.md#how-a-draw-becomes-a-decision):
every founder has the same chance at every token
([The starting ring](rules-in-detail.md#the-starting-ring)).

**B1 and B2:** 0, so one founder per hundred tokens.

### k_neighbors

How many neighbours each founder starts with in the ring. The value 0 means
one neighbour for every hundred founders, but never fewer than 5:

$$
k = \max\!\left( \left\lfloor \frac{n}{100} \right\rfloor ,\ 5 \right).
$$

The ring joins every founder to its ⌊*k*/2⌋ nearest founders on either side,
so an odd *k* is wired as *k* − 1. In the baseline *k* = 5, and every founder
starts with **4** neighbours. Below 600 founders (*T* < 60,000), *k* is always
5, wired as 4. With the 1,000 founders of *T* = 100,000 it is 10: five on
either side.

### rewire_p

In the starting ring, the probability with which each connection is moved to
a founder chosen at random. The moved connections are the shortcuts that make
the ring a "small world", as Watts and Strogatz (1998) built it
([The starting ring](rules-in-detail.md#the-starting-ring)).

## The brain

The shape of the neural network every agent decides with, and what it reads
([The brain](the-brain.md)).

### hidden_layers

The widths of the brain's hidden layers, from input to output. B1's brain has
five: 50, 45, 40, 35 and 30 neurons. With B1's 154 inputs and 45 outputs, that
gives 15,550 weights and 245 biases: 15,795 numbers in all.

### hidden_activation

The curve each hidden unit of a brain applies to the sum of what reaches it.

- `sigmoid`: an S-shaped curve from 0 to 1, whose slope is at most a quarter.
  Each layer then passes on at most a quarter of a change in what the brain
  sees: one layer of 16 units passes on about 0.20 of it, three layers about
  0.012, and B1's five layers about 0.0006
  ([What the brains are like](what-the-brains-are-like.md)).
- `tanh`: the same S-shape, but from −1 to 1 and centred on zero, where its
  slope is 1. Three layers of it still pass on about 0.45 of a change, and
  B1's five about 0.36.

The output layer stays a plain sum either way. It works only with float
brains (`float` and `float16`): a binary brain's units are on or off. Added
on 24 October 2026, at the author's request, so that brains of three layers
or more can still see.

### brain_kind

How a brain's numbers are stored:

- `float`: as 64-bit floating-point numbers;
- `float16`: as 16-bit ones, good to about three significant decimal digits;
- `binary`: as −1, 0 or +1.

Under `float16` the weights are *stored* in 16 bits, which takes a quarter of
the memory. But every calculation is done in 64 bits. Every result in this
notebook is for `float16`.

### brain_bits

Used only by `binary` brains, to say how many input rows encode one number.
Float and float16 brains ignore it.

**B1 and B2:** 16, unused.

### message_amount

How many numbers one message holds, *m*. In every phase, every agent writes
one message to itself and one to each neighbour. For each
[candidate](one-iteration.md#phase-1-reproduction) it looks at, itself or a
neighbour, a brain reads four messages:

- its own message to itself;
- its own message to the candidate;
- the candidate's message to it;
- the candidate's message to itself.

So a brain has 4*m* message inputs and *m* message outputs: 120 and 30 in B1
([Messages](rules-in-detail.md#messages)).

### random_input_amount

How many random numbers a brain reads for each candidate it looks at. Each is
drawn uniformly from −2 to 2, fresh every time. They let a brain act
differently in situations that look the same
([What a brain sees](rules-in-detail.md#what-a-brain-sees)).

## The rules the world was built with

The rules the [engine](runs-and-records.md#the-engine) had from the start, with
switches to turn them off or change them. In B1 every one of them is at the
engine's first rule.
[The switches the world was built with](what-the-switches-did-in-pilots.md#revolutions-handover-and-gifts-the-switches-the-world-was-built-with)
tries several of them in B2.

### exchange_messages

Whether agents write and read messages at all. Off, every message input is 0.

### message_prepass

Whether each phase begins with an extra look in which every agent only writes
messages. On, the look that acts reads messages written in this phase, about
the world as it now is. Off, it reads those of the phase before, written
before the births, deaths and conquests since ([Messages](rules-in-detail.md#messages)). The
extra look costs a second pass of every brain in every phase. It needs
`exchange_messages`.

### sense_time

Two more inputs. A flag, set when the agent looks in the game and not when it
looks in reproduction: without it one brain answers both phases the same way,
and has to read the phase from its messages or not at all. And the agent's own
age in iterations, log-scaled as tokens are ([What an agent sees](rules-in-detail.md)).
Off by default; a brain of a world with it cannot play in a world without it,
since its inputs differ.

### sense_last_game

Five more inputs, a memory of the last game. The agent's tokens before that
game, so that it can tell what the game cost or brought it; and for each
candidate, what the candidate staked on this node and what this node staked on
the candidate (log-scaled), whether the candidate took this node, and whether
this node's agent took the candidate's. The memory is kept by the node, as its
tokens are: a node that is won keeps it, though its brain is the winner's now.
Without it a brain sees only the world as it stands, and its only memory is the
message it writes to itself ([What a brain can compute](what-a-brain-can-compute.md)).
Rules such as "stake on whoever staked on me" need it.

### sense_gifts

Two more inputs: what each candidate gave this node, and what this node gave
it, in the last reproduction (log-scaled). It needs `allow_gifting`.

### allow_handover

Whether a parent may move some of its own connections to its newborn child.
Off, a child is joined only to the candidates chosen for it, and the parent
keeps all its connections.

### allow_revolutions

Whether a coalition of smaller stakers can take a node from its largest
staker ([How a coalition takes a node](rules-in-detail.md#how-a-coalition-takes-a-node)). Off, every node goes
to whoever staked the most on it.

### contest

Who takes a [node](the-world.md#agents-and-tokens) that several agents
staked on:

- `largest`: the largest stake, as the game weighs it
  ([`incumbency`](#incumbency)), or a coalition that outweighs it
  ([`allow_revolutions`](#allow_revolutions)). Ties are drawn at random.
- `lottery`: a staker drawn at random, with a chance in proportion to its
  stake as the game weighs it. This is Tullock's contest: a small stake can
  win, and the largest can lose.

A coalition belongs to the largest-stake rule, so the lottery needs
`allow_revolutions` off. The lottery was first played in pilot worlds
([Other contests: a lottery, and alliances](another-game.md)), and moved
into the engine on 24 October 2026.

### locks

Every [genotype](measuring-evolution.md#genotypes-families-and-the-common-ancestor "The identity of a brain: a number that a copy keeps and a change replaces, and that remembers the genotype it came from.") carries a lock and a key: strings of bits, each read as a point
on a circle (the binary fraction 0.b1b2b3…, so `""` is the point 0, `"1"`
a half, `"01"` a quarter). A key opens the locks of the half circle behind
it, its own point included: key k opens lock l when k − l, taken round the
circle, is less than a half. So every key opens exactly half of all locks,
whatever their lengths, and no lock is closed to every key. In the
[game](one-iteration.md#phase-2-the-game) a stake on another's node whose
key does not open that node's lock stays on the staker's own node; a stake on
one's own node always counts.

Founders have an empty lock and key, so at first every key opens every lock
and the game is the game without locks. Each new genotype that a mutation
makes changes its lock or its key, each as likely, by one of three edits,
each as likely: a bit flipped, a bit added at the end, or the last bit
dropped. A flipped first bit moves a point half way round, a later bit less,
so steps of every size happen. A brain mixed at birth keeps its parent's lock
and key. Two more inputs show, for each candidate, whether the agent's key
opens its lock and whether its key opens the agent's.

It is the "matching alleles" model of hosts and parasites: whatever lock is
common is open to whatever key lies just ahead of it, so the common becomes a
target and a rare lock a shelter. No rule of the game did that before: under
the lottery a stake is a fair bet, and under the largest stake the richest
wins whatever it meets ([Designing for open-ended evolution](designing-for-open-ended-evolution.md)).
It needs the game, stakes placed in full, no islands and the engine's brain.
Added on 12 December 2026.

### allocation

How the [game](one-iteration.md#phase-2-the-game)'s stakes are placed:

- `full`: every agent looks once at its neighbourhood and places all its
  tokens at once, before anyone has placed anything. The rule since the simple
  engine of 1 August 2026.
- `weakest_first`: a token at a time, in rounds. In each round every agent
  with a token left places one, so the poorest are done first and the richest
  places its last tokens alone.
- `strongest_first`: a token at a time, in rounds, but only the agents with
  the most tokens left place one. The richest starts alone, the next richest
  join it as it comes down to them, and in the last round everyone places a
  last token.

In both step modes an agent looks again before each token, now with the game
as it stands in view: for every neighbour, what has been staked on its node
so far and by whom, who leads there and by how much, and what everyone around
it still has to place. These 24 numbers, the *board*, are extra inputs of the
brain under a step allocation, so a brain can answer what others have already
done: outbid a leader by one token, or stop staking where it has already won.
Everyone in a round reads the board as it stood when the round began, so the
order of the agents decides nothing. A token goes where the brain scores
highest at that moment; the choice between spreading the stake and staking
it all on one place is not read, since every token is a choice of its own.
Tokens kept home under [`keep_home`](#keep_home) sit at home before the first
round.

The original engine (GraphOfLife.py, before it was simplified) played
`strongest_first` by default. The step modes came back into the engine on 28
October 2026, at the author's request. A game takes as many rounds as its
richest agent has tokens, so these worlds are slower to play.

### revolt_tokens

What a token an agent flags as revolutionary counts for in the
[game](one-iteration.md#phase-2-the-game), under
[`allow_revolutions`](#allow_revolutions):

- `both`: the rule since the simple engine. A stake counts whole for its
  staker's claim to be the node's largest staker, and its revolutionary part
  counts again for the coalition against that largest staker. Flagging a token
  costs nothing.
- `separate`: a flagged token counts for the coalition alone, and the rest of
  the stake for the staker's claim alone. A staker gives up its own claim on
  every token it flags, so flagging is a choice between the two.

Added on 11 November 2026, at the author's request, after a reading of the
engine found that under `both` the brains flag almost every token, since doing
so costs nothing. It needs `allow_revolutions`.

### wealth_guard

What stands between a rich agent and another agent's
[node](the-world.md#agents-and-tokens) in the
[game](one-iteration.md#phase-2-the-game). Under the largest-stake rule a
coalition takes a node only if its tokens there outweigh the largest stake. So
an agent that holds more than all its neighbours together can take their nodes
([A world of equals](a-world-of-equals.md#does-a-hoarder-that-spreads-end-it)).
Each rule here takes that power away in its own way, and none has a number of
its own:

- `off`: nothing but the largest-stake rule, as since the simple engine.
- `heads`: a coalition is counted by its members and not by their tokens. Every
  agent that flags a token on the node counts one, and so does the node's
  largest staker. The coalition is still walked from its weakest member up, and
  the node goes to one of the members that tip it. No stake is large enough to
  hold a node against two agents that flag a token there. It needs
  `allow_revolutions`.
- `limit`: an agent stakes on another agent's node at most what that node's
  agent holds. What its brain places above that stays on its own node. A stake
  on its own node has no limit.
- `level`: after every game's clearing-up the links are taken in a random
  order. Across each one, a token passes from the richer end to the poorer, if
  they differ by two tokens or more. By one token it would only change which
  end is the richer.

Added on 26 November 2026, at the author's choice of all three, to be tried one
at a time ([Experiment 66](a-world-of-equals.md)). Each needs the stakes placed
all at once ([`allocation`](#allocation) = full).

### pool

Whose stakes on a [node](the-world.md#agents-and-tokens) count as one side's in
the [game](one-iteration.md#phase-2-the-game):

- `off`: nobody's; every staker is a side of its own, as since the simple
  engine.
- `genotype`: every stake by agents with one brain, one genotype, counts as
  one side's.
- `family`: every stake by agents of one family counts as one side's: every
  genotype descended from one family tag ([`tag_rate`](#tag_rate)).

The side with the most takes the node, and the owner keeps it if its own side
wins. A brain sees one more input: whether a candidate is on its side. First
played in pilot worlds ([Other contests: a lottery, and alliances](another-game.md)),
where families of 150 to 490 agents rose and fell like empires; moved into the
engine on 11 November 2026, so that such a world keeps its frames and archive
and can be contested. It needs the stakes placed all at once ([`allocation`](#allocation) = full).

### islands

What an [agent](the-world.md#agents-and-tokens) is.

- off: an agent is one node with a brain of its own, as since the simple
  engine.
- on: an agent is an **island**. An island is a set of nodes that are joined
  to one another and share one brain. A node that is not a node of an island
  is a **foreign** node to it.

The idea is the author's, of 3 December 2026. On 4 December the author
answered eight open questions about it, and asked for most answers to be
switches, so that the combinations can be played against each other. What
every world of islands does:

- **The start.** The founders are taken in a random order. A founder that is
  in no island yet starts one, together with those of its neighbours that are
  in none. So an island starts as a node and what is left of its
  neighbourhood, and no number says how large it is. Each island starts with
  one new brain.
- **What the brain sees.** The brain is asked once for every node of its
  island, with one column for the node and one for each neighbour, as a brain
  is asked for its one node without islands. It sees nine things more. For
  every candidate: is this another node of my island? For its own island:
  how many tokens it holds, how many nodes it has, how many foreign islands
  it touches, and how many foreign nodes it touches. And the same four
  numbers of the island each candidate belongs to, so a brain can tell a
  giant neighbour from a single node.
- **The game.** If only a node's own island staked on it, there is no
  contest: the tokens have moved inside the island, at no risk. Any other
  node is contested by the world's own rule ([`contest`](#contest),
  [`allow_revolutions`](#allow_revolutions), [`incumbency`](#incumbency)).
  The node joins the island that wins it and keeps every token staked on it.
  A node that no one stakes on starves, as always.
- **A split.** After every [cleanup](one-iteration.md#cleanup) the engine
  looks at every island. An island is in one piece while each of its nodes
  can be reached from every other through its own nodes. A link that was cut,
  a node that died or a node that another island won can leave it in several
  parts. One part stays the island and keeps the brain. Every other part
  becomes an island of its own, with a copy of the brain.

A plan writes `"islands": true` for the first value of every switch below,
or a table of the switches that differ, for example
`"islands": {"stakes": "alone", "tokens": "island"}`. A switch at its first
value is left out, so that one world has one name.

| switch | values | what it decides |
|---|---|---|
| `births` | **joined**, mutant, always | what a child is |
| `stakes` | **summed**, alone | how an island's stakes on one node count |
| `tokens` | **node**, island | whose tokens a node stakes |
| `keeps` | **nodes**, tokens | which part of a split island keeps the brain |
| `split` | **changed**, chance | how the copy of a part that leaves is changed |
| `mutation` | **island**, node, births, split | when brains change |

- **`births`.** *joined*: a child is a new node of its parent's island and
  holds the island's brain. A child that no link joins to the island is split
  off at the cleanup, like any part that is cut off. *mutant*: the child's
  brain is its parent's, copied and changed with the usual chance
  ([`mutation_probability`](#mutation_probability)). If the copy did not
  change, the child is a new node of the island. If it changed, the child is
  a new island of one node. *always*: every child is a new island of one
  node, whether its copy changed or not.
- **`stakes`.** *summed*: the stakes of one island on a node count as one
  offer, whichever of its nodes they come from. *alone*: every node's stake
  counts for itself, as in a world without islands, and the node goes to the
  island of the node that wins it. A large island then cannot win a node by
  many small stakes.
- **`tokens`.** *node*: every node stakes the tokens it holds, on itself and
  on its neighbours. *island*: the island stakes all its tokens as one pile.
  The pile is shared among all the choices of all its nodes by the scores the
  brain gave them. So a node's share is the sum of its scores above zero
  among those of the whole island, whatever the node held itself, and tokens
  go in one game from anywhere in an island to any node it touches. A node
  that goes all-in puts its share on its best choice. What a node must keep
  at home ([`keep_home`](#keep_home)) stays with that node.
- **`keeps`.** *nodes*: the part with the most nodes keeps the brain; between
  parts with equally many nodes the one that holds more tokens. *tokens*: the
  part that holds the most tokens keeps it; between equals the one with more
  nodes. Between parts equal in both it is a draw.
- **`split`.** *changed*: the copy a part takes with it is changed for
  certain, with the world's usual size of a change. *chance*: it is changed
  with the chance a child's brain has, so most parts leave with the same
  brain in a second island.
- **`mutation`.** *island*: brains may change at births, and after a game
  every island's one brain may change once. *node*: brains may change at
  births, and after a game every node's copy of its island's brain may
  change. A node whose copy changed leaves and is a new island of one node;
  what that cuts in two is split. *births*: brains change at births and at
  splits only. *split*: a brain changes only when a part splits off.

Three combinations are refused. `births` = joined with `mutation` = births
is the same world as `mutation` = split, so only that name is taken. `births`
= joined cannot go with [`mix_at_birth`](#mix_at_birth), because a child
takes its island's brain and nothing is mixed. And
[`mutate_on_replication`](#mutate_on_replication) must be off: under islands
a node that is won is no copy, and when brains change is the `mutation`
switch.

Every [frame](runs-and-records.md#what-a-run-records) of such a world says
which island each node belongs to. Every phase's statistics say how many
islands there are, what share of the nodes and of the tokens the island with
the most nodes holds, and how many islands split off. A reproduction phase
also says how many children became islands, and a game under `mutation` =
node says how many nodes left their island.

Everything else works node by node, as before: links and their cutting,
[messages](the-brain.md), gifts, handover, starving, the cull and the tokens
of the dead. Two settings do not go with islands and are refused: stakes
placed a token at a time ([`allocation`](#allocation) other than full), and
[`pool`](#pool), because an island is a pool already. Contests between the
brains of two moments of a world, assays and planted strategies give a brain
to every node, so they refuse a world of islands for now. The form for a new
run has only the switch for islands with every first value; a table of
switches is written in a plan.

Three things are known and not solved. First, summed stakes are the rule
under which one family took a whole world
([Stakes pooled by family](stakes-pooled-by-family.md)), and one island may
do the same; whether stakes counted alone prevent it is not yet played.
Second, under [`cull`](#cull) = largest a part of the last island that is
cut off is cut off from the world too. It dies and does not become an
island, so once one island holds the world only a child that is an island of
its own, or a node that leaves, can start a second. Third, every node of an
island knows the island's four numbers at once, however far away the other
nodes are. That breaks the rule that news travels one link a phase. The
author chose to keep it for the first experiments and to try local knowledge
later. No run of this notebook uses the setting yet.

### game

Whether the [game](one-iteration.md#phase-2-the-game) is played.

- on: every iteration has its two phases, reproduction and the game, as
  since the simple engine.
- off: an iteration is only its reproduction phase. Nobody stakes, no node
  changes hands, and no token is won or lost.

The idea is the author's, of 4 December 2026: a world whose one pressure is
to stay part of the largest piece of the network. Without the game:

- **What an agent can die of.** Being cut off from the largest piece
  ([`cull`](#cull)); giving a child its last token; and age, where
  [`max_age`](#max_age) is set. Nobody loses a token to anybody else.
- **When brains change.** At births only. The change every brain may take
  after a game does not happen, because there is no game.
- **Links.** No token crosses a link in a game, so unused links cannot be
  judged after it: [`prune_after`](#prune_after) has to be `reproduction` or
  `never`. In the reproduction phase a link is used when a gift crosses it
  ([`allow_gifting`](#allow_gifting)), and a link counts as used in the phase
  it is made.
- **What a run records.** Still two frames an iteration. The second is a
  frame in which nothing was decided, so that every run can be read the same
  way.

It is refused together with rules that belong to the game or its cleanup:
[`allocation`](#allocation) other than full, [`pool`](#pool),
[`islands`](#islands), [`wealth_guard`](#wealth_guard),
[`source`](#source) and [`sink`](#sink). The brain keeps its outputs for
the stakes; they are not read.

### network

Whether the network changes, as it always has (`free`), or stays the one the
world began with (`fixed`). Under `fixed` the reproduction phase is empty:
nobody looks, has a child, gives or hands a link over. The cleanup removes
nobody, so a node that holds no tokens stays: an empty place with the brain it
last had, which stakes nothing and which any neighbour takes by staking a
single token on it. Only the game moves tokens and brains, and brains change
by mutation after every game (and when copied to a node won, under
`mutate_on_replication`). The statistics then count every node as an agent,
empty ones too; the frames say what each node holds. It is the world of a
spatial game on a fixed graph, the kind that can be studied exactly
([Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md)).
It needs `prune_after` = never, and no `link_cut`, `link_search`,
`link_upkeep`, `link_token`, islands, `max_age`, gifts, mixing at birth,
source, sink or created tokens.

### link_cut

Whether an agent may cut a link by its own choice.

- off: no agent can cut a link. A link ends only when it lapses unused
  ([`prune_after`](#prune_after)), is not paid for
  ([`link_upkeep`](#link_upkeep)), is handed to a child, or loses one of its
  ends.
- either: every iteration, in the reproduction phase, a brain says of each
  neighbour whether to cut the link to it. The link is cut if one of its two
  ends says so.
- both: the same choice, but the link is cut only if both ends say so.

The choice costs nothing. The brain has one more output for it, read like
the choice of a newborn's links, so the setting cannot be changed in a run
that exists. A link that nobody cuts can still lapse unused. The links cut
this way are counted on their own (`linksCut`), not among the pruned ones.

### allow_gifting

Whether agents may give tokens to their neighbours during reproduction. Off,
the brain has neither the gift inputs nor the gift outputs.
[Gifts, with every other rule](what-the-switches-did-in-pilots.md#gifts-with-every-other-rule) turns it on,
beside each of the other rules in turn.

### random_decisions

The control without brains. On, every number a brain would produce is
replaced by an independent draw from the standard normal distribution
(mean 0, standard deviation 1). Every decision is then taken from those
numbers by exactly the same rules. The brains still exist, are still copied
and still mutate; they are just never asked.
[Do the brains matter?](do-the-brains-matter.md) uses it.

### prune_after

After which phase connections that carried no tokens are cut: `blotto` (the
[game](one-iteration.md#phase-2-the-game)), `reproduction`, or `both`. In the game, a connection carries tokens
when one of its two agents stakes at least one token on the other. With
`never` no link is cut for being unused: a link then ends only by a choice
([`link_cut`](#link_cut), [`link_upkeep`](#link_upkeep)), by being handed to
a child, or with one of its ends.

### inactive_window

How long a connection may go unused before it is cut:

- `phase`: it must carry tokens in the phase being judged, or have been made
  in it;
- `iteration`: the phase before counts too.

In B1, with `phase` and with `prune_after` = `blotto`, **every connection that
no tokens crossed in a game is cut at the end of that game**. That includes
the ones a newborn got in the reproduction phase just before.
([`prune_needs`](#prune_needs) can spare some of them.)

### redistribution

Who gets the tokens of the agents a [cleanup](one-iteration.md#cleanup)
removes. There are seven rules:

- `uniform`: every surviving agent has the same chance at every token. The
  pooled tokens are dealt out by one multinomial draw with equal
  probabilities.
- `by_tokens`: each survivor's chance is weighted by what it already holds.
- `poorest`: like water poured on an uneven floor, which fills the lowest
  places first. The poorest survivors are raised to one common level, as high
  as the pool reaches. The whole tokens left over go one each to agents drawn
  at that level.
- `newborns`: the pool goes to the children born this iteration that are
  still alive, each with the same chance at every token.
- `parents`: it goes to those children's parents, once per child, which pays
  for having children.
- `children`: each dead agent's estate stays in the family. It goes to the
  agent's own living children, each with the same chance at every token. An
  estate that finds no living child is dealt out as `uniform` does.
- `local`: each estate flows through the network to the nearest living
  agents. A dead agent passes its tokens to its neighbours one step nearer the
  living, split evenly, and on until they reach them. The network counts as it
  stood before the phase's lapses, so a piece cut off whole flows out across
  the link it lost. An estate with no way to the living goes to the dead
  agent's parent if it lives. Tokens that are no one's estate are dealt out
  as `uniform` does. Added on 24 October 2026, at the author's request.

When no child born this iteration is alive, `newborns` and `parents` deal the
pool out as `uniform` does ([The estate of the dead](measuring-lives.md#the-estate-of-the-dead)).

### tokens_created_per_phase

Tokens added to the pool at every cleanup, and dealt out like the tokens of
the dead. The value 0 keeps the supply fixed. No run of this notebook uses
anything else. Under [`source`](#source) = node the same tokens come in on
one node instead, at the start of every phase.

### cull

Whether a piece of the network cut off from the rest dies.

- `largest`: at every [cleanup](one-iteration.md#cleanup) only the largest
  connected piece lives on. Every smaller piece is removed, however rich its
  agents are, and their tokens are shared out like the tokens of the dead.
  This is the rule since the simple engine.
- `off`: no piece is removed for being cut off. Each piece lives on, on its
  own, and no agent is ever counted as culled.

Added on 3 December 2026, for
the plan *A source and a sink*, where a piece cut off from the
source should run down by itself, with no cull. It needs no other setting.

### source

Where new tokens come in.

- `off`: nowhere of their own. Tokens from
  [`tokens_created_per_phase`](#tokens_created_per_phase) join the pool at
  every cleanup, as they always did.
- `node`: the world has one source, a [node](the-world.md#agents-and-tokens).
  It starts on the first founder's node. At the start of every phase, before
  any agent looks at anything, the agent on that node is given
  `tokens_created_per_phase` tokens, which then do not join the pool. The
  source stays with its node, whoever takes it in the game: a node keeps its
  id. Only when the node itself dies does the source pass on, to the living
  neighbour that holds the most tokens. A tie is drawn at random. A neighbour
  that dies in the same cleanup does not count. With no such neighbour the
  source is lost, and from then on no tokens come in. If the world empties
  and one fresh agent is put in it, that agent's node is the source.

Every frame of a world with a source says which node it is on. Every phase's
statistics say how many tokens came in, and whether the source moved or was
lost. A source with `tokens_created_per_phase` = 0 is allowed: it moves and
can be lost like any other, but it brings nothing. Added on 3 December 2026,
for the plan *A source and a sink*.

### sink

Where tokens leave.

- `off`: nowhere. Nothing but [`tokens_created_per_phase`](#tokens_created_per_phase)
  changes how many tokens a world holds.
- `agents`: in every [game](one-iteration.md#phase-2-the-game), once the
  game is over and before its cleanup, every agent that holds a token pays
  one, and the token leaves the world. An agent left with none starves in
  that cleanup, like any agent with no tokens. Reproduction has no payment.

Every game's statistics say how many tokens were paid. With a source, a sink
or new tokens, the tokens of a world are no longer a fixed sum. The world
keeps books instead: what it holds is what it began with, plus what came in,
less what went out. Added on 3 December 2026, for
the plan *A source and a sink*. It needs no other setting.

## Rules added for open-ended evolution

Nine rules were added for [open-ended evolution](measuring-evolution.md#what-would-count-as-open-ended-evolution "Evolution that keeps producing new things without end, not only up to a plateau.") on 12 October 2026. Each
answers one way a world was seen to fail once its brains could see. A tenth,
`mix_at_birth`, came later from the pilots of
[Brains mixed at birth, units that cost, an eye for raids on kin](what-the-switches-did-in-pilots.md#brains-mixed-at-birth-units-that-cost-an-eye-for-raids-on-kin).
Eight more followed: `buy_life`, `mix_mates`, `self_message`, `child_floor`,
`link_token`, `link_upkeep`, `upkeep_to` and `mate_pays`.

Every one is off in B1, at the old rule, and in every run made before B2, so
those runs are unchanged by them. B2 turns on all nine of the first ones. All
are local: they read an agent, its connections and its neighbours, and nothing
further away.

### mutate_on_replication

Whether a brain changes only when it is copied: into a newborn, or into a
node its owner has just won. Off, every brain in the world may also change
after every game, wherever it sits. That wears an adaptation away within a
few dozen iterations of its making.

### inherited_step

Whether how much a mutation changes is the brain's own. On, every brain
carries a **step**: the number of its numbers one mutation changes, each by
the noise of [`mutation_noise_std`](#mutation_noise_std), with nothing
redrawn. A copy keeps its parent's step. When a brain mutates, its step
first doubles or halves, by an even chance, never below one number nor
above all of them, and the brain is then changed by the new step. Founders
start at the share of their numbers that
[`mutation_sparsity`](#mutation_sparsity) names. So a world can start with
large steps and come to small ones by itself
([A world of equals](a-world-of-equals.md)). Off in both baselines. Not for
binary brains, and not together with [`mutation_numbers`](#mutation_numbers).

### incumbency

How many times over an agent's stake on its own node counts when the game
decides who takes the node, *h*. With *h* = 1, the old rule, a defender needs
to outstake every attacker. With *h* = 1.5, an attacker must stake more than
one and a half times what the defender keeps at home. A defender's 10 tokens
at home then count as 15, so an attacker needs 16 to be the largest staker.
Only the choice of the winner is weighed: the node still ends with the tokens
actually staked on it.

### birth_links

How many of its parent's neighbours a newborn is joined to, drawn at random,
before the links its brain chooses. Above 0, the newborn is also always
joined to its parent. With 0, the newborn has only the links its brain
chooses, and is often a leaf, joined to one agent alone. With 2, every birth
closes triangles. The links are drawn at random rather than by the brain's
liking: a liking for well-connected agents is [preferential attachment](measures-of-the-archived-studies.md#preferential-attachment-and-its-kernel "The well connected gaining new connections faster than the poorly connected."), and
makes [hubs](measuring-networks.md#stars-and-hubs "An agent joined to far more agents than most; a star is a world held together by a single hub.").

### mend_on_death

Whether the neighbours of an agent that dies are joined up again. Picture the
edge of a hole closing: the neighbours close in a ring round the gap.

Precisely, the neighbours fall into groups: those linked to one another,
directly or through other neighbours, form one group. Each group is joined to
the next through its least-connected member (the lowest id among equals).
With three groups or more, the last is also joined back to the first. A
neighbourhood that was one piece gains nothing.

With it on, no death can split the world. So the cleanup, which keeps only
the largest connected piece, never removes a piece cut off by a death.
Cutting unused connections can still split a world, unless
[`prune_needs`](#prune_needs) is at least 1
([A world that cannot break](building-b2-and-the-search-for-a-healthy-rich-world.md#building-b2-a-world-that-cannot-break)).

### prune_needs

How many neighbours the two ends of an unused connection must have in common
for it to be cut. With 0, every unused connection is cut, [bridges](measuring-networks.md#bridges-cut-risk-loops-and-the-core-how-a-network-can-be-cut "A connection that lies on no loop: cut it and the network falls into two pieces.") as readily
as anything else. With 1, the two ends always stay joined through a third
agent, so pruning can never split the world. With 2, they stay joined twice
over, so pruning cannot leave anybody hanging on a single agent either.

### valence

The most connections an agent's brain may choose to hold; 0 means no limit.
The links a newborn is born with (`birth_links`) and the links mending makes
are made whatever the limit. Like any other link, they count towards it. An
agent at its limit cannot have a child: it is crowded. That is what keeps a
dense region from growing denser.

### link_token

A cost for [links](the-world.md#the-network), in place of a cap on them.
Every link holds one token for as long as it stands, and whoever makes it
pays that token:

- a child pays for the links it is born with, out of its endowment;
- a searcher pays for the link to the stranger it found;
- an agent that mends a death ([`mend_on_death`](#mend_on_death)) pays for
  the mend. The dead agent's link to it has just given it a token back.

An agent with no token makes no link. When a link lapses for want of use,
its token goes to one of its two ends, drawn at random. When an agent dies,
each of its links gives its token to the agent at its other end, or, if both
ends die, to the estate of one of them. A link handed to a child
([`allow_handover`](#allow_handover)) keeps its token.

So the tokens agents hold, plus one for every link, always make up the
world's tokens, and the links can never outnumber the tokens. It works with
or without [`valence`](#valence). It was first played in pilot worlds
([Rules without numbers](rules-without-numbers.md#links-that-hold-a-token)),
and moved into the engine on 24 October 2026.

### link_upkeep

Whether an agent can keep a link by paying for it. Every iteration, in the
reproduction phase, each agent's brain says of each neighbour whether to pay
one token to keep their link. The brain's UPKEEP output decides it, read as
the link decision is. An agent pays the links it wants most first, as far as
its tokens go, and never its last token. A link is paid for if either end
pays.

- `off`: the old rule. Only use keeps a link.
- `paid_or_used`: a link lives if it was paid for this iteration, or if
  tokens crossed it. Paying is a second way to keep it.
- `paid_only`: only a link paid for this iteration lives, used or not.

A new link counts as paid for in the iteration it is made in. Where the paid
token goes is [`upkeep_to`](#upkeep_to). Added on 24 October 2026, at the
author's request: a cost of links that the brains decide, against hubs.

### upkeep_to

Where a link's upkeep goes, under [`link_upkeep`](#link_upkeep):

- `end`: to the agent at the link's other end;
- `estate`: into the estate of the dead, shared out with it by the world's
  [`redistribution`](#redistribution) rule.

It needs `link_upkeep`.

### keep_home

The share of an agent's tokens that stays on its own node whatever its brain
says. It is rounded up, and never less than one token. A parent also always
keeps at least one token. Under B2's 0.3, an agent holding 10 tokens keeps 3
at home, and stakes the other 7 as its brain says. One holding 2 tokens keeps
1.

Above 0, no agent can stake or breed itself to death: a world then loses
agents only to age ([`max_age`](#max_age)) and to being cut off. A tiny share
is a floor of one token. A larger one also keeps agents from staking nearly
everything on a single neighbour.

### max_age

The age at which an agent dies, in iterations; 0 means never. Its tokens are
shared out like those of any other dead agent.

### buy_life

Whether an agent that has reached [`max_age`](#max_age) may live on by buying
its life. It pays one token an iteration into the estate of the dead, at the
iteration's first cleanup. The token is shared out with the estate. An
agent that would have to give its last token dies as before. So a rich agent
can live long, and a poor one cannot. In a world whose agents are rich, fewer
die each iteration, so fewer births replace them. It needs `max_age`.

### min_child

The fewest tokens a child can be born with. A parent whose brain would give a
child less has no child.

**B1:** 1, so any child at all. **B2:** 10.

### child_floor

The least a child may start with:

- `fixed`, the old rule: [`min_child`](#min_child) alone;
- `neighbours`: also at least the [median](statistics.md#many-worlds-at-once-the-median-bands-the-settled-life-and-the-spread "The middle value: half of the numbers lie below it and half above.") holding of its parent's neighbours,
  at the moment of the birth. A parent that would give less has no child.

Where births are cheap, a world fills with children, each with a token or
two. Births are cheap, for example, when the estate of the dead is paid to the
newborns. Then almost every agent holds the same few tokens
([Room for the steadiest world](building-b2-and-the-search-for-a-healthy-rich-world.md#room-and-riches-for-the-steadiest-world)). Under
`neighbours`, a child never starts with less than the median holding of the
agents it is born among. So a world can grow only as rich as it is. The rule
reads the parent's neighbourhood and nothing further, and has no number of
its own.

Experiments 32, 36 and 37 tried it
([Births as rich as the neighbours](building-b2-and-the-search-for-a-healthy-rich-world.md#births-as-rich-as-the-neighbours),
[The floor in plain B2 and in B1](building-b2-and-the-search-for-a-healthy-rich-world.md#the-floor-in-plain-b2-and-in-b1)).

### mix_at_birth

Whether a newborn's brain is mixed from two brains before it mutates: its
parent's and a mate's, one of the parent's neighbours drawn at random. With
one hidden layer, each hidden unit comes from one brain or the other, by an
even chance. It comes whole: the weights into it, its bias and the weights
out of it. Each output's bias comes from one or the other in the same way. With more
layers, each unit of every layer comes whole, with its weights in and its
bias. A unit that works can then spread without the rest of the brain it
arose in.

The mixture is a new genotype, unless it is the parent's brain again, as it
is when the mate has the parent's genotype. A parent without a neighbour
gives its newborn a copy. Off, a newborn has a copy of its parent's brain.

The rule was first played in the pilots of
[Brains mixed at birth, units that cost, an eye for raids on kin](what-the-switches-did-in-pilots.md#brains-mixed-at-birth-units-that-cost-an-eye-for-raids-on-kin).
In those pilots and in the batches after them, worlds with it came closest to
a healthy and diverse world ([Healthy and rich](building-b2-and-the-search-for-a-healthy-rich-world.md#healthy-and-rich)).

### mix_mates

Under [`mix_at_birth`](#mix_at_birth), who may be the mate:

- `any`: any neighbour of the parent, drawn at random;
- `parents`: only a neighbour with a living child of its own. An agent counts
  as a parent from the birth of its first child that lives.

A mate passes half of its brain on, and pays nothing for the child. With
`any`, an agent that never breeds still spreads its brain through other
agents' children; with `parents` it cannot. A parent without such a neighbour
gives its newborn a copy of its own brain. It needs `mix_at_birth`.

### mate_pays

Under [`mix_at_birth`](#mix_at_birth), whether the mate pays for the child
too. Once every birth of the phase is made, each mate gives its child as many
tokens as the parent gave it, as far as it can and never its last. A mate's
half of the brain then costs it something, and a child's price is shared. It
needs `mix_at_birth`. It was first played in pilot worlds, where it steadied
the size of mixed worlds ([Who may be a mate](building-b2-and-the-search-for-a-healthy-rich-world.md#who-may-be-a-mate)),
and moved into the engine on 24 October 2026.

### self_message

What an agent writes to itself, which each neighbour reads as one of the four
messages in its column:

- `own`, the old rule: what the agent's own column says;
- `largest`: the largest, number by number, of what it writes to all its
  candidates, itself included.

A brain scores each candidate from that candidate's column alone. So under
`own`, no message can carry news of a third agent. Whether a stranger is next
door reaches a teammate only through what the agent does
([What a brain can compute](what-a-brain-can-compute.md)). Under `largest`, a
mark one column makes ("this neighbour is a stranger") reaches every
neighbour a phase later. Over a few phases, a team can hold a field, such as
each member's nearness to its frontier. It adds no weights and no inputs. But
an agent's message to itself is then at least what it tells any neighbour.

## Links to strangers

Without these three settings, every link an agent makes stays within its own
neighbourhood: a newborn's links go to its parent's neighbours. With them, an
agent can reach further, mostly at a price
([Links to strangers](what-the-switches-did-in-pilots.md#links-to-strangers)).

### link_search

Whether an agent may search beyond its neighbours for someone to link with,
and how. Every step of a jump or a walk costs the searcher one token, paid to
the agent the step enters. So a search moves tokens but never makes or
destroys any, and no agent spends its last token on one. A reach is free. How
much an agent spends is its brain's choice: a share of what reproduction left
it. The share is given by the brain's SEEK head, a pair of its outputs read
like a gift's share ([What a brain says](rules-in-detail.md#what-a-brain-says)).

- **off**: no search.
- **jump**: in one iteration, a walk as many steps long as the tokens spent,
  from the agent's own node. A link is proposed to the agent it ends on, if
  that is a stranger and the searcher wants it.
- **walk**: a scout goes one step further in every iteration its agent pays
  for, on from where it stood. So distance costs time as well as tokens. The
  agent proposes a link to wherever the scout stands when it wants one, and
  the scout then comes home.
- **reach**: a jump whose steps cost nothing. The walk is as many steps long
  as the share of its tokens the agent's brain chooses would pay for. So
  wealth sets how far an agent can reach, without being spent.

Whether a searcher wants a link with the stranger it found is its ACCEPT
head, read like the link decision of a birth.

### link_steering

Which way each step of a search goes:

- **random**: to a neighbour of where the search stands, drawn at random;
- **looking**: the searcher's brain looks at every neighbour of where it
  stands. It steps to the one it would most like a link with, by its ACCEPT
  head, and draws ties at random.

It needs `link_search`.

### link_consent

Who has to agree to a link a search proposes:

- **mutual**: the stranger's ACCEPT head has to say yes as well;
- **forced**: the searcher's yes is enough.

Either way, no link is made to or from an agent at its
[`valence`](#valence). It needs `link_search`.

## The pilots' rules

### proto

Rules that pilot worlds played before the engine had them
([Pilot worlds](runs-and-records.md#pilot-worlds)). On 19 October 2026 they became a setting,
so that the lab can play them where they can be seen. Each is switched on by
name. The engine's own world refuses them: the lab hands a run that names one
to the pilots' own code, frozen beside the engine (`gol_pilot.py`). Such a
run keeps no frames. Before 19 October 2026 no run of the notebook's
experiments named any; Experiments 22 and 24 were the first.

- **came_from**: one input row for each candidate. Is this the node my brain
  came from — the node whose holder took mine, or my parent if I was born
  here?
- **helped_by**: one input row for each candidate: what its stake on my node
  did in the last game. It is the chance I kept my node with every stake,
  minus the chance without its stake.
- **contest = lottery**, **pool**, **tag_rate**, **mate_pays** and
  **link_token**: as the engine settings [`contest`](#contest),
  [`pool`](#pool), [`tag_rate`](#tag_rate), [`mate_pays`](#mate_pays) and
  [`link_token`](#link_token), played here first. The prototype's
  `link_token` needs [`valence`](#valence) 0: the tokens are the limit.
- **kin_sense**: the input row of `pool` without the pooling. Is this
  candidate's brain mine (with a `tag_rate`, my family)?
- **grow**: a brain of one hidden layer of `float16` weights, of which only
  the first units take part. A mutation may switch the next one on or the
  last one off.
- **unit_token**: under `grow`, every unit that takes part holds a token,
  paid by the node it is in.

## How brains change

The three numbers of mutation, and the chance that a change starts a family
([How a brain changes](rules-in-detail.md#how-a-brain-changes)).

### mutation_probability

The probability *p* that a brain changes. It is applied twice: once to a
newborn's copy of its parent's brain, and once to every brain in the world
after every game. Under [`mutate_on_replication`](#mutate_on_replication), the
second is applied instead to every copy of a brain into a node its owner has
won.

### mutation_noise_std

How large a change to one number is: a normal draw with standard deviation
σ/√(fan-in). Here σ is this setting, and the fan-in is the number of inputs
of the layer the number belongs to. So a layer that adds up many inputs gets
smaller changes to each of them. In B1's first hidden layer, with its 154
inputs, a change has a standard deviation of 0.2/√154 ≈ 0.016.

### mutation_sparsity

The share *s* of a brain's numbers that a change touches: each number is
changed with probability *s*. In B1 that is about 1,580 of its 15,795
numbers. The same *s* is also the probability of a rarer **reset**, which
redraws a share *s* of a weight matrix from scratch. Each weight matrix and each bias
vector is treated separately. With *s* = 0, a "change" changes nothing, but
the brain still gets a new genotype number:
[Do the brains matter?](do-the-brains-matter.md) uses exactly this.

### mutation_numbers

How many of a brain's numbers one change touches, when it is to be exactly so
many. Each is changed by the noise of [`mutation_noise_std`](#mutation_noise_std),
and nothing is redrawn. At 0, as in both baselines and every run before 23
November 2026, the count is left to [`mutation_sparsity`](#mutation_sparsity),
which changes a share of all the numbers at once. A brain so changed decides
differently from its parent in a third to two thirds of the situations it
meets; with one number changed, in fewer than one in a hundred
([Are mutants as fit as their parents?](are-mutants-as-fit-as-their-parents.md)).
A mutation parameter; not for binary brains.

### tag_rate

Under [`pool`](#pool) = family, the chance that a brain which mutates starts a
family of its own; otherwise it stays in its parent's family. A copy keeps its
genotype and so its family. A mutation parameter, between 0 and 1; read only
under `pool` = family.

## When a run stops

### extinction_threshold

A run stops, counted as **extinct**, when an iteration ends — after its game
— with this many agents or fewer ([When a world ends](rules-in-detail.md#when-a-world-ends)).

## What a run keeps

Settings that change what a run keeps, never what happens in it.

### archive_every

Every how many iterations a run keeps a whole world, in `archive/` beside its
frames: its network, tokens, ages and every brain. The value 0 keeps none. The
rolling checkpoint is overwritten, and serves only for resuming. These worlds
are kept, for anything that needs the brains of more than one moment. Above
all, that is the [cross-time tournament](measuring-evolution.md#eras-contests-and-invasions-does-a-world-keep-getting-better "Brains of a world at two moments, its eras, played against each other: do the later ones win?") of
[How to tell a world that keeps evolving](how-to-tell-a-world-that-keeps-evolving.md).
A plan asks for it in its `record` block.

**B1 and B2:** 0; a plan sets its own.

### record_lines

Whether a run counts every agent's line of descent as it plays: how often its
brain was copied, at a birth or into a node won; how often its genotype was
changed (once at most a copy, or a phase); how often a birth mixed it with a
mate's; and the same counts at the last kept world. So each kept world says
what every living line went through since the kept world before, and with it
the whole world's counts: how many copies lived through their phase and how
many of them were changed, how many brains stayed on their node through a
game and how many of them were changed. That is the reading of
[Can open-ended evolution happen here at all?](can-open-ended-evolution-happen-here.md#a-line-its-brain-does-not-help-changes-at-the-rate-of-mutation),
made without keeping every frame. It draws no random number and changes
nothing in the world; the counts agree with those read off the frames
(`tests/test_engine.py`). A plan asks for it with `lines` in its `record` block.

**B1 and B2:** off; a plan sets its own.

## Where to go next

- [B1 and B2: the two baselines](b1-and-b2.md): why each baseline has the
  values it has.
- [The starting ring](rules-in-detail.md#the-starting-ring): what the first four settings build.
- [One iteration, step by step](one-iteration.md): where in an iteration each
  rule acts.
- [The lab, the engine and pilots](runs-and-records.md#the-lab-the-engine-and-pilots): how an experiment's plan sets
  these for its runs.

## How our view changed

- **How many neighbours the founders of large worlds start with.** Until
  14 October 2026, the entry for `k_neighbors` said that *k* stays 5, wired
  as 4, below 10,000 founders (*T* < 1,000,000). That was a slip of
  arithmetic: *k* = max(⌊*n*/100⌋, 5) is 5 only below 600 founders. The 1,000
  founders of *T* = 100,000 start with 10 neighbours. A review of the
  whole notebook corrected it on 14 October 2026.
- **What mending prevents.** From 12 to 23 October 2026, the entry for
  `mend_on_death` said that with mending on, the cleanup never removes a piece
  cut off from the world. It never does so *because of a death*. Cutting
  unused connections can still split a world unless `prune_needs` is at least
  1, as [A world that cannot break](building-b2-and-the-search-for-a-healthy-rich-world.md#building-b2-a-world-that-cannot-break) shows. The
  entry was corrected when this page was rewritten, on 23 October 2026.
- **How many settings there are.** Until 12 November 2026, At a glance was
  typed by hand. It missed `tag_rate`, the In short counted 41 settings where
  a plan can set 51, and the rules for open-ended evolution that followed
  `mix_at_birth` were counted as four, not eight. Since then the table is
  made from `book/settings.json` and the baselines' plans, and the entries no
  longer repeat its values; `tag_rate` stands with the numbers of mutation.

<!-- turns -->
---

← [Is a run reproducible?](is-a-run-reproducible.md) · [How the simulation works](../README.md#how-the-simulation-works)

> [!info]- Pages that link here (41)
> [What this notebook is about](what-this-notebook-is-about.md) · [A screen of random worlds](a-screen-of-random-worlds.md) · [How the drawn settings shape a world](how-the-drawn-settings-shape-a-world.md) · [The world: tokens, agents and a network](the-world.md) · [The brain](the-brain.md) · [Questioning the mechanics](questioning-the-mechanics.md) · [Is a run reproducible?](is-a-run-reproducible.md) · [Glossary](glossary.md) · [The rules in detail](rules-in-detail.md) · [B1 and B2: the two baselines](b1-and-b2.md) · [Measuring lives: births, deaths, ages and estates](measuring-lives.md) · [Measuring tokens: inequality and flow](measuring-tokens.md) · [Measuring a network: connections, hubs, distances and cuts](measuring-networks.md) · [Physical inspiration](physical-inspiration.md) · [Computational complexity: what a world costs to run](computational-complexity.md) · [Measuring space: dimension and the random twin](measuring-space.md) · [Do the brains matter?](do-the-brains-matter.md) · [Brains replaced by their average](brains-replaced-by-their-average.md) · [Measuring evolution: genotypes, eras and the open-ended test](measuring-evolution.md) · [Why does evolution level off?](why-does-evolution-level-off.md) · [Does a smaller step restart evolution?](does-a-smaller-step-restart-evolution.md) · [A world of equals](a-world-of-equals.md) · [Agent islands: does one island take the world?](agent-islands.md) · [A world without the game](a-world-without-the-game.md) · [A source and a sink](a-source-and-a-sink.md) · [Rules that remember](rules-that-remember.md) · [What a brain can compute](what-a-brain-can-compute.md) · [Rules without numbers](rules-without-numbers.md) · [How runs are made, recorded and costed](runs-and-records.md) · [Every simulation: what was run, and what was measured](every-simulation.md) · [What B1 is, and what stood in its way](what-the-baseline-world-is.md) · [B1: lives and wealth](b1-lives-and-wealth.md) · [B1: the game and its flows](b1-the-game-and-its-flows.md) · [B1: the network, size and scaling](b1-the-network-size-and-scaling.md) · [B1: brains, lineages and messages](b1-brains-lineages-and-messages.md) · [Building B2, and the search for a healthy, rich world](building-b2-and-the-search-for-a-healthy-rich-world.md) · [Rounds 1 and 2 of the screen, and the criteria they were judged by](rounds-1-and-2-of-the-screen.md) · [What the switches did in pilots (indicative)](what-the-switches-did-in-pilots.md) · [Crews, breeders and B1 raiders: Experiments 33 to 35](crews-breeders-and-b1-raiders.md) · [Measures, atlases and assembly (side studies)](measures-atlases-and-assembly.md) · [Locks and keys](locks-and-keys.md)
<!-- /turns -->

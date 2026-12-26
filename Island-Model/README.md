# Island Evolution: Isolation, Reproduction, and Migration

**Mathematical development:** [Derivations, worked calculations, and assumptions](MATHEMATICS.md). Read alongside this guide for the origin of each objective and search rule, its connection to the implementation, and its application limits. Prerequisites: [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

**Origin: supplemental material; the island model is not a listed course section.**
[Back to the project guide](../README.md)

The island model organizes several evolving populations. It is a population
architecture that can wrap different algorithms, rather than a replacement for
their reproduction rules. This example uses its own small binary genetic
algorithm, preserving the course flight-scheduling transcription.

For fitness obtained by facing peers rather than counting bits, see the
[competitive colosseum](../Colosseum-Model/README.md). Migration, competitive
evaluation, and parent tournament selection are separate mechanisms.

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B Island-Model/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## Run and files

```powershell
python Island-Model/main.py
python -B -m unittest discover -s Island-Model -v
```

[main.py](main.py) provides reproduction, migration, and ancestry reporting.
[test_islands.py](test_islands.py) checks isolation, reconstruction of children,
one/two migrants, simultaneous exchange, copying, sizes, and the migration schedule.
There are no third-party dependencies.

## The small task: OneMax

A candidate is a binary string of length L, with maximized score:

```text
fitness(b) = sum_(j=1..L) b_j, with b_j in {0,1}
```

For `10110`, score is 3 out of 5. The known optimum is all ones; for the
default L=24, it is 24. The problem is deliberately easy so you can focus on
ancestry and exchange instead of a complicated objective.

An individual stores `id`, `genome`, `birth_island`, and `parents`. IDs such as
`I2-G6-N7` mean an individual born on island 2 in generation 6, at child slot 7.
An elite keeps its old ID. A migrant copy also keeps its donor ID, so it remains
possible to see where a parent came from. Copies on different islands can
therefore share the same ID: it tracks ancestry, not a globally unique copy.

## Independent evolution

Four islands start with 12 individuals each. Each island has its own random
generator, seeded as `seed+1009*island_index`. The sources of randomness are
separate even though this teaching simulation executes sequentially.

Before the next scheduled migration, `reproduce()` receives only its own
population. It has no access to another island's parents or an external global
best. With migration interval 5, generations 1 through 5 evolve locally; then
the first exchange happens after generation 5's reproduction.

Logical isolation does not require threads or processes. Parallel execution is
a possible implementation strategy, but would complicate this repeatable trace.
The example makes no parallel speedup claim.

## Reproduction inside one island

One elite is copied unchanged. To produce each other child:

1. Sample three local individuals for a parent tournament; take the highest score.
2. Repeat for the second parent. The two tournaments may choose the same parent.
3. Draw a crossover point k from 1 through L-1.
4. Combine the first parent's prefix and second parent's suffix.
5. Independently flip each bit with probability 1/L.

The equations are:

```text
child_before_mutation = parent_A[:k] + parent_B[k:]
child_j = 1-child_j if U_j < 1/L, otherwise child_j
expected bit flips = L*(1/L) = 1
```

For `A=111000`, `B=000111`, and k=3, crossover produces `111111`. If mutation
flips zero-based position 1, the final child becomes `101111`. One expected
flip does not mean exactly one: zero, two, or more are possible.

One-point crossover is meaningful for these equal-length bit strings. It
would need replacement for tree genomes or neural networks of varying shapes.

## Ring migration: one or two individuals

The default topology is:

```text
island 0 -> island 1 -> island 2 -> island 3 -> island 0
```

At every scheduled exchange, select the best M individuals from each island,
where M is 1 or 2. Copy them into the next island, replacing its M worst
individuals. Population sizes remain unchanged. Migrants are copied rather
than removed from their source; the source keeps its parents available.

For M=2 and 12 individuals, the replacement fraction is `2/12=1/6` per event.
Replacement is unconditional: an incoming individual may be worse than the
resident it replaces. Keeping M below the population size preserves at least
one local best-scoring individual, even when ranking ties exist.

### Why snapshots matter

`migrate()` selects every outgoing set from the pre-migration state before
modifying any destination. Otherwise a copy received by island 1 could be
immediately selected for island 2 in the same event, unintentionally traveling
multiple ring edges. Snapshotting makes exchange synchronous and one-hop.

Both the input populations and outgoing genomes are copied, preventing
cross-island list aliasing. Editing a migrant's genome later cannot change
the donor's genome. Parent IDs, however, are preserved intentionally.

## Following the console trace

The demo prints births from generation 1 and generation 6. For each it shows:

- Both parent IDs and genomes, with `|` marking the crossover point.
- The final child genome and its ID.
- The zero-based positions flipped by mutation.

One actual birth per island/generation is retained in `reproduction_log`. When
possible, the log selects a birth involving a parent with another island's
ID prefix; it does not force reproduction to choose that parent.

For example, the checked generation-6 trace on island 2 includes parent
`I1-G4-N3`, sent from island 1, and local parent `I2-G5-N2`. Their actual
child is `I2-G6-N7`. This connects migration directly to a subsequent birth.

The full migration log shows source, destination, copied IDs, replaced IDs,
and generation. The per-island best-score table is measured after that
generation's migration, if any.

## Parameters and return values

| Argument | Default | Meaning |
| --- | --- | --- |
| `island_count` | 4 | Independent populations |
| `population_size` | 12 | Individuals per island, at least 3 |
| `genome_length` | 24 | Bits per individual, at least 2 |
| `generations` | 30 | Number of local reproduction rounds |
| `migration_interval` | 5 | Local generations between exchanges |
| `migrants` | 2 | Number copied across each ring edge, 1 or 2 |
| `seed` | 7 | Base seed for separate island generators |

Try `run(migrants=1)` for single-individual exchange. To observe a wholly
isolated run for comparison, set the interval greater than the generation
budget. There is no exchange in that run.

With K islands, G generations, interval T, and M migrants, there are
`floor(G/T)` exchange rounds, `K*floor(G/T)` directional log entries, and
`K*M*floor(G/T)` copied individual transfers. Defaults give 6 rounds, 24 log
entries, and 48 transfers. IDs or genomes can repeat across those transfers.

The result contains final `islands`, archived `best`, `best_score`, global
best `history`, `island_history`, `migration_log`, and `reproduction_log`.
The default run reached all 24 ones; all islands had best score 24 by generation
15. That result is not a guarantee for other problems or budgets.

## Applications, tradeoffs, and exercises

Islands can preserve different search histories and exchange useful building
blocks. They can also run on separate workers or use different search settings.
Migration frequency, topology, selection, and replacement policy affect the
balance between independence and information sharing.

Very frequent exchange or many copies can make populations similar quickly.
Very rare exchange can delay the use of discoveries elsewhere. Sending only
the best may repeatedly send identical genomes; this example does not enforce
migrant diversity. More islands are not a proof of better optimization.

Compare one versus two migrants; compare intervals 1, 5, and greater than G.
Follow IDs rather than just scores. If moving this architecture to the course
flight problem, preserve route validity and use its minimized cost convention
instead of OneMax's maximization rule.

The [ESA archipelago documentation](https://esa.github.io/pygmo2/archipelago.html)
explains island exchange as a general architecture. ESA's implementation
supports asynchronous evolution; this local, synchronous ring has explicitly
different scheduling and requires no pygmo dependency.

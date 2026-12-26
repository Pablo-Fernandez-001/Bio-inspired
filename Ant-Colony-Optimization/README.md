# Ant Colony Optimization: Two Route Problems

**Origin: course section 7; reviewed learner transcriptions.** Both notebooks
remain unchanged. The graphs below follow the supplied course images where the
notebook data or copied cells disagree with them.

[Back to the project guide](../README.md)

**Mathematical development:** [Equations, derivations, and worked examples](MATHEMATICS.md).
See also [shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B Ant-Colony-Optimization/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## What must be solved?

Find a low-distance route from **A to D** in the four-node problem, or **A to E**
in the five-node problem. An ant chooses one permitted edge at a time. Short
completed routes reinforce their edges more strongly; evaporation reduces old
pheromone. This is a constructive stochastic search, rather than reproduction
through crossover or mutation.

These examples do not require visiting every node or returning to A. They are
not traveling-salesperson tours. They also prescribe which edge may follow each
incoming edge: connectivity alone does not authorize every possible turn.

## Files and execution

| File | Responsibility |
| --- | --- |
| [main.py](main.py) | Four-node problem comments, graph records, and executable example |
| [five_nodes_problem.py](five_nodes_problem.py) | Five-node problem comments, graph records, and executable example |
| [aco.py](aco.py) | Shared validation, probabilities, route construction, scoring, and search |
| [test_aco.py](test_aco.py) | Regression checks for both problems and mathematical calculations |
| [Four-node notebook](Bioinspired_Artificial_intelligence_algorithms_ACO.ipynb) | Original course cells |
| [Five-node notebook](Bioinspired_Artificial_intelligence_algorithms_ACO_5_nodes.ipynb) | Original course cells |
| [MATHEMATICS.md](MATHEMATICS.md) | Derivations, exact route costs, update order, and limitations |

From the repository root, using only the Python standard library:

```powershell
python Ant-Colony-Optimization/main.py
python Ant-Colony-Optimization/five_nodes_problem.py
python -B -m unittest discover -s Ant-Colony-Optimization -v
```

Importing either example does not run a search or print results. To experiment,
change its `run()` arguments: `ants=5`, `iterations=10`, `evaporation=0.3`,
and `seed=7` are the defaults. Each run creates independent pheromone state and
uses a local random generator, leaving the graph constants and global RNG intact.

## Understand the data before the loop

An edge record is `(name, permitted_next_edges, distance, initial_pheromone)`.
For example, `("AC", ("CB", "CD"), 14, 1)` means travel from A to C for cost 14,
then choose CB or CD. It does not describe an entire route. An empty continuation
tuple means that this edge reaches the destination. The original notebook uses
lists; the examples use immutable tuples to keep input data separate from state.

The engine copies these records into a dictionary indexed by edge name. Each
entry has named `next`, `distance`, and `pheromone` fields, so a lookup does not
scan every edge and a numeric list position cannot silently refer to another field.

| Four-node edge | Cost | Permitted next edges |
| --- | --- | --- |
| AB | 8 | BC, BD |
| AC | 14 | CB, CD |
| AD | 22 | End at D |
| BC | 9 | CD |
| CB | 9 | BD |
| BD | 8 | End at D |
| CD | 10 | End at D |

| Five-node edge | Cost | Permitted next edges |
| --- | --- | --- |
| AB | 5 | BD, BE, BC |
| AC | 6 | CB, CD, CE |
| AE | 30 | End at E |
| BD | 6 | DE, DC |
| BE | 16 | End at E |
| BC | 11 | CD, CE |
| CB | 11 | BD, BE |
| CD | 17 | DE |
| CE | 10 | End at E |
| DE | 4 | End at E |
| DC | 17 | CE |

All initial pheromones are 1. Directions and continuation lists matter: BC and
CB are distinct records, even when their distances agree. The five-node rules
allow `AC -> CB -> BD -> DC -> CE`, which revisits node C. A node-level visited
set would incorrectly remove this permitted route. Validation instead rejects
cycles in the **edge-continuation graph**, ensuring every constructed route ends.

## Follow one iteration

1. `evaporate()` multiplies every pheromone by `1 - evaporation`, or 0.7 by default.
2. `ant()` selects among edges leaving A, then follows the chosen edge's own
   continuation list until the real destination is reached.
3. `selection_probabilities()` uses weight `pheromone / distance`; `choose_edge()`
   samples the normalized weights with a uniform draw and cumulative intervals.
   Logarithms prevent overflow when forming extreme ratios.
4. All ants finish against the same pheromone state. `update_pheromone()` validates
   their paths, computes each total distance once, then adds `1 / total_distance`
   to each traversed edge. A cost-16 route deposits 0.0625 on each of its edges.
5. `run()` preserves the shortest route seen across all iterations. Its history
   records this archive, rather than only the last colony's best route.

Evaporation precedes construction to retain the course order. Deposits occur
after the complete colony, so later ants in that colony do not see earlier ants'
new deposits. The mathematical guide explains why a common evaporation factor
alone does not alter the relative probabilities at that moment.

## Results and what each returned field means

With the default settings in the checked environment:

| Example | Archived best edge sequence | Node route | Distance | Evaluated routes |
| --- | --- | --- | --- | --- |
| Four nodes | AB, BD | A -> B -> D | 16 | 50 |
| Five nodes | AB, BD, DE | A -> B -> D -> E | 15 | 50 |

Exhaustively adding the costs of the 5 and 11 permitted routes, respectively,
confirms these minima independently. Enumeration is a verification reference;
the optimizer is not given the optimal route. A different seed or smaller budget
can miss it. For these tiny graphs, enumeration or a graph shortest-path method
is a better practical solver; the point here is to learn pheromone-based search.

`run()` returns `best_path` and `best_length`, a global-best `history` with one
entry per iteration, `last_paths` and cached `last_lengths` for the final colony,
final `pheromones`, and `routes_evaluated = ants * iterations`. Reporting these
values does not trigger extra searches or route evaluations. Final pheromone
levels are search state, not a proof that the most reinforced edges form the optimum.

## Corrections and checks

The four-node AC continuation now correctly leaves C through CB or CD, and BC
and CB both cost 9 as in the image. The five-node code no longer selects the
nonexistent AD edge from leftover four-node notebook cells. Route construction
follows explicit transitions independently of record storage order; it does not
stop just because a loop over the stored edge list has finished.

Empty, disconnected, incomplete, unknown-edge, and forbidden-transition paths
raise errors instead of receiving an accidental zero or partial cost. Graph
validation checks names, positive finite distances/pheromones, endpoints,
continuations, terminal edges, and continuation cycles. Updates validate all
routes before applying deposits, avoiding partial updates when a route is invalid.
Invalid iteration counts and evaporation rates are rejected.

Tests cover the image data, exact probabilities, roulette boundaries, extreme
finite ratios, 100 completed constructions per graph, route validation, invalid
graphs, exact evaporation/deposits, unchanged state after invalid deposits,
record-order independence, repeatability, archived history, and printed results.

## Applications and limits

The constructive idea can model permitted network paths, production sequences,
or delivery choices when each step has an explicit feasible continuation and a
measurable cost. Real delivery tours need additional capacity, visit, and time
constraints; these examples do not implement them.

This engine supports the supplied acyclic continuation graphs, single-character
node labels, positive costs, fixed heuristic exponents of one, and deposits with
constant Q = 1. It is not a general cyclic-network routing library. Long runs can
drive unreinforced pheromone below floating-point range; this raises an error
rather than silently substituting a new pheromone rule. No performance benchmark
or universal convergence claim is made.

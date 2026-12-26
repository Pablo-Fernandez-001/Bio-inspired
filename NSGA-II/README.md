# NSGA-II: Several Objectives, Several Useful Answers

**Mathematical development:** [Derivations, worked calculations, and assumptions](MATHEMATICS.md). Read alongside this guide for the origin of each objective and search rule, its connection to the implementation, and its application limits. Prerequisites: [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

**Origin: supplemental material added to this repository; not in the course syllabus.**
[Back to the project guide](../README.md)

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B NSGA-II/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## Run and files

```powershell
python NSGA-II/main.py
python -B -m unittest discover -s NSGA-II -v
```

[main.py](main.py) contains the algorithm and demonstration; [test_nsga.py](test_nsga.py)
checks dominance, fronts, crowding, survival, and the resulting search. Only the
standard library is needed, with Python 3.10+ for strict zip comparisons.

## The problem and why one score is insufficient

A candidate has coordinates `[x,y]` in `[0,2] x [-2,2]`. Minimize both:

```text
f1(x,y) = x^2 + y^2
f2(x,y) = (x-2)^2 + y^2
```

Moving x toward 0 helps f1; moving toward 2 helps f2. Nonzero y makes both
worse. The true Pareto set is therefore every `[x,0]` with `0 <= x <= 2`.
Its objective-space front is `(x^2,(x-2)^2)`, not a straight line.

For example, `[0,0]` gives `(0,4)`, `[1,0]` gives `(1,1)`, and `[2,0]`
gives `(4,0)`. None is best in both objectives. The decision maker chooses
among these tradeoffs using information outside this optimization problem.

## Dominance and front rank

For minimization, a dominates b exactly when:

```text
for every objective m: f_m(a) <= f_m(b)
and for at least one m: f_m(a) < f_m(b)
```

Equal vectors do not dominate each other. `(1,2)` dominates `(1,3)`, but
`(1,3)` and `(2,2)` are incomparable. This rule is `dominates()`.

`nondominated_sort()` counts how many points dominate each point and records
which points it dominates. Points with count zero form rank 0. Remove their
influence, find the next zero counts, and repeat to get ranks 1, 2, etc.
Lower rank is preferred. The pairwise implementation takes O(M*N^2) comparisons
for N points and M objectives; this readable example is intended for small populations.

## Crowding distance: maintain a spread of tradeoffs

Within each front, sort by each objective and add a normalized gap:

```text
crowding_i += (f_m(next_i)-f_m(previous_i)) / (max_front f_m-min_front f_m)
```

Endpoints receive infinite distance on nonconstant axes to protect extremes.
An axis with zero range contributes nothing, avoiding division by zero and
arbitrary endpoint preference on that axis. All-identical vectors have zero
crowding here. Ties otherwise follow Python's stable ordering.

For `(0,3),(1,2),(2,1),(3,0)`, each interior point gets `2/3+2/3=4/3`.
Crowding is measured in normalized objective space, not coordinate distance.
It is a local spacing heuristic rather than proof of uniform coverage.

## One generation, function by function

1. Rank the current population and compute crowding for each front.
2. `tournament()` samples two candidates and prefers lower rank, then greater
   crowding. An exact tie keeps the first drawn candidate.
3. Build N children using the variation equations below.
4. Evaluate each child once.
5. `select_survivors()` competes parents and children together: copy whole fronts
   until the next one would exceed N, then take its least crowded candidates.

The final step is elitist environmental selection: old candidates can survive
without being reproduced. It retains a population, not a single best solution.

## Variation used in this example

For each coordinate, draw a separate alpha uniformly in `[0,1]`:

```text
child_j = alpha*parent_A_j + (1-alpha)*parent_B_j
with probability 1/D: child_j += Normal(0, [0.1*(upper_j-lower_j)]^2)
child_j = clip(child_j, lower_j, upper_j)
```

For parent values 0 and 2 with alpha 0.25, the child value is 1.5. Mutation
then supplies exploration outside their immediate blend. Mutation chance and
mutation magnitude are different settings; D=2 gives one changed coordinate
on average, not exactly one in every child.

The nondominated sorting, crowded tournament, and parent-plus-child survival
are NSGA-II mechanisms. Arithmetic crossover and Gaussian mutation are local
teaching choices, replacing SBX/polynomial variation often used with real-coded
NSGA-II. This distinction matters when comparing results with another implementation.

## Settings, work, and output

`run(population_size=60, generations=60, seed=7)` fixes the demonstration bounds
and objectives. The seed initializes a local generator. There are exactly
`N*(G+1)` evaluated vectors, counting initialization, hence 3,660 by default.
Each evaluation calculates both objectives.

Returned fields:

- `population`: final surviving decision vectors.
- `pareto_positions` and `pareto_costs`: rank-zero members, sorted by f1.
- `history`: mean y^2 in the surviving population after each generation.
- `evaluations`: vector evaluation count.

Mean y^2 measures distance from the known Pareto set for this example only.
It does not measure front coverage, and need not decrease monotonically under
NSGA-II's rank/crowding choices. The checked default finished with 60
nondominated candidates and mean y^2 about `8.64e-4`. Nondominated within a finite
population does not mean exactly Pareto-optimal in the continuous problem.

## Where this is applied

Use multiobjective search when objectives conflict: cost versus error, mass
versus strength, or accuracy versus model size. Define their directions and
units explicitly. A maximized metric can be negated for this minimization
dominance convention. Inspect constraints and meaningful tradeoffs before
selecting a final design.

To adapt the code, change `BOUNDS` and `objectives()` together. The sorting and
crowding functions support more than two objectives, but the demonstration,
its y^2 diagnostic, and printed columns are specifically two-dimensional.
Constraints, noise handling, and large-population acceleration are not implemented.

## Source and exercises

The [original Deb et al. paper](https://doi.org/10.1109/4235.996017) describes
NSGA-II's selection framework. The local file defines its particular example
and variation operators.

Try selecting only by f1 and observe loss of tradeoffs; then restore both
objectives. Change population size and compare coverage at equal evaluation
budgets. Treat exact duplicates carefully: their nondominance is valid, but
they do not add a distinct decision option.

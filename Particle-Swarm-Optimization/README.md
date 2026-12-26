# Particle Swarm Optimization: Time Allocation

**Origin: course section 6; reviewed learner transcription.**

[Back to the project guide](../README.md)

**Mathematical development:** [Equations, derivations, and assumptions](MATHEMATICS.md).
That guide derives the objective, its exact optimum, PSO dynamics, and the
differences between the original notebook and the corrected implementation.
See [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md)
for probability, constraints, and evaluation budgets.

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B Particle-Swarm-Optimization/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## Problem and objective

Allocate time to six tasks, subject to nonnegative quantities and a shared
thirteen-hour budget. The same allocation is compared with three desired
profiles. The six coordinates are allocation slots; the model contains no
task-order or prerequisite constraints.

| Profile | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 | Task 6 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 3 | 2 | 1 | 2 | 4 | 2.5 |
| 2 | 1 | 4 | 0 | 2 | 4 | 1.5 |
| 3 | 1.5 | 2.5 | 1 | 2 | 3.5 | 1.5 |

Each profile receives credit only up to its requested time in a coordinate:

```text
credited(x) = sum_profile sum_task min(x[task], requested[profile][task])
fitness(x) = credited(x) / 39
constraints: x[task] >= 0 and sum(x) <= 13
```

Larger fitness is better. The denominator is the sum of all profile requests,
not the allocated time. For six one-hour allocations, credited time is
`6 + 5 + 6 = 17`, giving fitness `17/39`. A direct over-budget call to
`evaluate()` retains the course penalty `0.01`. Invalid dimensions,
nonfinite values, and negative times raise `ValueError`. Actual swarm moves
are repaired before evaluation, so the search evaluates feasible positions.

## Files and execution

| File | Purpose |
| --- | --- |
| [main.py](main.py) | Import-safe objective, particle state, synchronous PSO, and reporting |
| [test_pso.py](test_pso.py) | Regression checks, exact calculations, and headless plotting |
| [Course notebook](%5BENG%5D_PSO_time_allocation_problem.ipynb) | Original course implementation, preserved for comparison |
| [MATHEMATICS.md](MATHEMATICS.md) | Full derivations and implementation boundaries |

From the repository root:

```powershell
python Particle-Swarm-Optimization/main.py
python Particle-Swarm-Optimization/main.py --no-plot
python -B -m unittest discover -s Particle-Swarm-Optimization -v
```

The optimizer uses Python's standard library. Matplotlib is required only when
a plot is requested; NumPy is no longer needed for six-element vector arithmetic.
No dependency is installed automatically. Importing the file does not initialize
particles, run a search, print, or open a figure.

## Explicit particle state

A particle is a dictionary with named fields, replacing the ambiguous three-item
list in the transcription:

| Field | Meaning |
| --- | --- |
| `position` | Current six-dimensional feasible allocation |
| `velocity` | Actual displacement applied in the previous move |
| `value` | Cached objective value of the current allocation |
| `best_position` | Independent copy of its best allocation seen so far |
| `best_value` | Cached score of that historical personal best |

Initialization samples a position in `[0,4)^6` until it meets the budget.
Personal memory starts at that position, as a separate list, and velocity starts
at zero. Four is an initialization limit, not an additional coordinate constraint.

## Functions and one iteration

| Function | Responsibility |
| --- | --- |
| `evaluate(position)` | Score one allocation; replaces the duplicated old evaluators |
| `repair_position(proposal)` | Clip negative times and rescale an over-budget proposal |
| `particle(rng)`, `population(quant, rng)` | Initialize feasible states and cached scores |
| `pbest(particle)` | Return a copy of historical personal memory |
| `gbest(swarm)` | Return a copied `position/value` record of the best personal memory |
| `new_velocity(particle, global_best, rng)` | Compute the inertia, personal, and social contributions once |
| `new_position(position, velocity)` | Apply the displacement and feasibility repair |
| `new_particle(particle, global_best, rng)` | Evaluate the new position and update personal memory |
| `run(population_size, iterations, seed)` | Run the synchronous search and return results/history |
| `plot_results(history)` | Display the complete archived-best curve |
| `main()` | Parse `--no-plot` and print the final results |

Every iteration uses one frozen global-memory position for all particles.
For each particle, two scalar random draws are shared across its six coordinates,
preserving the course's randomness convention:

```text
proposed_v = 0.8*v + 0.5*r1*(personal_best - x) + 0.5*r2*(global_best - x)
proposal   = x + proposed_v
next_x     = repair(proposal)
stored_v   = next_x - x
```

Clipping replaces each negative component by zero. If the remaining total
exceeds thirteen, proportional rescaling uses the entire budget without changing
the positive components' ratios. A small floating-point boundary correction
prevents an allocation rounding slightly above thirteen and receiving the penalty.
This radial repair is an explicit added constraint policy, not Euclidean
projection or a claim that it preserves the notebook's trajectory.

Personal memory changes only when the new score is strictly better. Global
memory then comes from the updated personal memories. Scores already known
are reused. Consequently archived fitness is nondecreasing, even when a current
position is worse than its memory.

## Defaults, results, and interpretation

| Setting | Value |
| --- | --- |
| Swarm size | 20 |
| Iterations | 100 |
| Inertia | 0.8 |
| Cognitive/social coefficients | 0.5 / 0.5 |
| Local random seed | 7 |
| Objective calls | `20*(100+1) = 2020` |
| History entries | 101, including initialization |

`run()` returns `best_position`, `best_value`, `history`, final `population`,
and `evaluations`. It uses its own random generator and leaves global random
state unchanged. Calling `run(..., seed=...)` changes the experiment.

The checked default run starts at fitness `0.7359991587` and reaches
`0.8924314603`, using thirteen hours. Its displayed allocation, rounded to six
decimal places, is `[2.291563, 2.798300, 0.305705, 2.000857, 3.999978, 1.603597]`.
Feasibility and scoring use the full-precision values, not those rounded numbers.

The analytical maximum is `71/78 = 0.9102564103`, attained, for example, by
`[2,2.5,1,2,4,1.5]`. The default swarm leaves a gap of approximately `0.017825`.
That optimum is used only to report and assess the result; it does not initialize
or guide particles. A flat curve does not establish optimality. Different seeds,
budgets, or coefficients can change the outcome.

## Corrections relative to the transcription and notebook

The transcription accidentally wrote the final `2.5` in profile one as two
separate elements. The reviewed profile matches the notebook's six values.
Tuple-style list indexing, missing evaluator arguments, shadowed `pbest`,
global `part`/`p` references, and the malformed history expression are fixed.

The original notebook also keeps an initial position instead of a true historical
best and computes different velocities for movement and storage. The reviewed
script corrects both, initializes one actual position with copied memory, and
adds the stated feasibility policy. These affect search behavior and are more
than formatting changes. The notebook itself is unchanged.

Nine tests cover known objective values and the analytical optimum, invalid
inputs, independent memory, exact scalar velocity arithmetic, budget repair,
single-velocity updates, historical global memory, reproducibility, actual
evaluation counts, and plotting with every history entry.

## Applications and limits

This formulation illustrates continuous resource allocation, such as distributing
study or processing time among competing profiles. PSO can also evaluate
controller gains or simulator parameters when a meaningful score is available.
Those applications need their own units, constraints, and objective.

This allocation model assumes separable capped benefits and equal cost per time
unit. It omits task interactions, integer durations, prerequisites, and scheduling
order. Its concave piecewise-linear objective also permits direct optimization;
the swarm is a teaching method rather than a necessity for solving this model.

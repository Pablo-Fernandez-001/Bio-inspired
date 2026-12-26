# Particle Swarm Optimization: Time Allocation: From Scratch

Course section 6; derived from `../%5BENG%5D_PSO_time_allocation_problem.ipynb`.

[Current project guide](../README.md) | [Full mathematical development](../MATHEMATICS.md) | [Repository guide](../../README.md)

## What this version is

This subfolder contains executable algorithm code using **only Python's standard
library**. It does not import the parent's implementation. Standard modules such
as `random` and `math` provide random draws and elementary functions; selection,
updates, scoring, and bookkeeping remain visible in the source. The current
parent version is preserved so the two can be compared.

Allocate at most thirteen nonnegative hours across six tasks. Three request profiles receive credit up to their requested time. A particle stores position, velocity, current value, and personal historical memory.

## Follow the implementation

1. `evaluate()` totals credited time across the three profiles.
2. `particle()` and `population()` initialize feasible positions and velocity vectors.
3. `new_velocity()` uses inertia plus personal and global attraction, with the course's scalar random factors.
4. `new_position()` proposes one move; `repair_position()` clips negatives and proportionally rescales an over-budget allocation.
5. `new_particle()` evaluates once and updates personal memory only on improvement. `run()` uses one pre-move global snapshot for the entire swarm.

## Equations and why the operations exist

```text
fitness(x) = sum_profile sum_j min(x_j, requested_profile_j) / 39
v_j' = inertia*v_j + c1*r1*(personal_j-x_j) + c2*r2*(global_j-x_j)
x_j' = repair(x_j + v_j')
```

The fitness denominator 39 is total requested time, not the allocated budget. Historical memory matters because a current position can be worse than an earlier one. Repair keeps search evaluations feasible; storing actual displacement records the move after this repair.

The linked mathematical guide defines the symbols, derives the course or
supplement model, and discusses applications. This folder's differences below
take precedence when the parent guide describes external-library output.

## Relation to the original

This is an independent copy of the corrected notebook-based model, without Matplotlib or plot arguments. It preserves the repaired feasibility policy, cached evaluations, historical memories, and course coefficients. Its results match the reviewed parent for the same seed.

## Run and verify

From the repository root:

```powershell
python -S -B Particle-Swarm-Optimization/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -v
```

`-S` disables loading site-packages; these scripts need no pip installation.
The demonstration prints its result and does not download data or open plots.
All code and comments are in English.

## Interpretation and limits

The known model optimum 71/78 is printed only for comparison and is not injected into the swarm. This is resource allocation, not task ordering or prerequisite scheduling. No PSO package is involved.

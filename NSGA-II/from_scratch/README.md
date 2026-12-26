# NSGA-II: Nondominated Sorting and Crowding: From Scratch

Supplement created for this repository; no course notebook exists for this project.

[Current project guide](../README.md) | [Full mathematical development](../MATHEMATICS.md) | [Repository guide](../../README.md)

## What this version is

This subfolder contains executable algorithm code using **only Python's standard
library**. It does not import the parent's implementation. Standard modules such
as `random` and `math` provide random draws and elementary functions; selection,
updates, scoring, and bookkeeping remain visible in the source. The current
parent version is preserved so the two can be compared.

Preserve a set of tradeoffs for the two conflicting objectives defined in the file. A solution is a real vector with two objective values, rather than a single weighted sum chosen beforehand.

## Follow the implementation

1. `objectives()` evaluates both costs.
2. `dominates()` compares all objectives with at least one strict improvement.
3. `nondominated_sort()` constructs fronts by explicit pairwise comparisons.
4. `crowding_distance()` estimates normalized space between neighbors in each front.
5. `run()` selects parents by front and crowding, creates bounded offspring, then `select_survivors()` truncates the combined parent/offspring population.

## Equations and why the operations exist

```text
a dominates b iff all(a_j <= b_j) and any(a_j < b_j)
crowding_i += (objective_next - objective_previous) / (front_max - front_min)
```

Front rank preserves tradeoff quality; crowding preserves spread among similarly ranked points. Boundary points receive infinite crowding so truncation protects extremes. A constant objective contributes no division by a zero range.

The linked mathematical guide defines the symbols, derives the course or
supplement model, and discusses applications. This folder's differences below
take precedence when the parent guide describes external-library output.

## Relation to the original

The complete algorithm was already written using lists, dictionaries, math, and random. This independent copy keeps its explicit sorting, crowding, variation, and survivor policy. It imports no multiobjective optimization package.

## Run and verify

From the repository root:

```powershell
python -S -B NSGA-II/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -v
```

`-S` disables loading site-packages; these scripts need no pip installation.
The demonstration prints its result and does not download data or open plots.
All code and comments are in English.

## Interpretation and limits

The local variation operators are teaching choices and do not claim to reproduce every production NSGA-II library. The returned nondominated population is an approximation, not automatic proof of the exact Pareto front.

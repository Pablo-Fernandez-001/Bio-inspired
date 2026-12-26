# Optimization Benchmarks: Explicit Evaluation Budgets: From Scratch

Supplement created for this repository; this is an experiment workflow, not another biological algorithm.

[Current project guide](../README.md) | [Full mathematical development](../MATHEMATICS.md) | [Repository guide](../../README.md)

## What this version is

This subfolder contains executable algorithm code using **only Python's standard
library**. It does not import the parent's implementation. Standard modules such
as `random` and `math` provide random draws and elementary functions; selection,
updates, scoring, and bookkeeping remain visible in the source. The current
parent version is preserved so the two can be compared.

Compare uniform random search and ABC on the same bounded Sphere, rotated ellipsoid, and Rastrigin problems, with equal objective-call budgets and several seeds.

## Follow the implementation

1. `BudgetedObjective` validates bounds, counts every call, and archives every evaluated improvement.
2. `execute()` samples random points or calls the independent teaching ABC implementation.
3. `BudgetExhausted` interrupts ABC before an extra evaluation, including during a partially completed cycle.
4. `main()` repeats the problems and seeds, then reports median cost, inclusive-quartile IQR, and successes.

## Equations and why the operations exist

```text
budget = objective_calls_per_problem_per_algorithm_per_seed
IQR = inclusive_75th_percentile - inclusive_25th_percentile
success = I(best_cost < 1e-6)
```

Generation counts do not represent equal work across algorithms. Wrapping the evaluator, rather than checking only after a cycle, makes the call cap exact and preserves discoveries made in an incomplete cycle.

The linked mathematical guide defines the symbols, derives the course or
supplement model, and discusses applications. This folder's differences below
take precedence when the parent guide describes external-library output.

## Relation to the original

This independent copy uses the standard library and loads `Artificial-Bee-Colony/from_scratch/main.py` directly. The algorithm is shared with that teaching project rather than duplicated again or delegated to a package.

## Run and verify

From the repository root:

```powershell
python -S -B Optimization-Benchmarks/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -v
```

`-S` disables loading site-packages; these scripts need no pip installation.
The demonstration prints its result and does not download data or open plots.
All code and comments are in English.

## Interpretation and limits

The comparison is bounded scalar optimization on three toy problems. Five seeds provide descriptive variation, not a statistical proof of general superiority or a runtime comparison. This folder does not force unrelated representations into the benchmark.

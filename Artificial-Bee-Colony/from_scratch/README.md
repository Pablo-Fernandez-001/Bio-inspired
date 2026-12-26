# Artificial Bee Colony: Explicit Search Phases: From Scratch

Supplement created for this repository; no course notebook exists for this project.

[Current project guide](../README.md) | [Full mathematical development](../MATHEMATICS.md) | [Repository guide](../../README.md)

## What this version is

This subfolder contains executable algorithm code using **only Python's standard
library**. It does not import the parent's implementation. Standard modules such
as `random` and `math` provide random draws and elementary functions; selection,
updates, scoring, and bookkeeping remain visible in the source. The current
parent version is preserved so the two can be compared.

Minimize Rastrigin inside bounded real coordinates. Each food source stores a point, its evaluated cost, and an unsuccessful-trial count. The same solver can fit model parameters when a suitable scalar objective is supplied.

## Follow the implementation

1. `new_source()` samples a feasible point and evaluates it.
2. `neighbor()` selects another source and perturbs one coordinate; bounds are enforced explicitly.
3. Employed bees each attempt one greedy improvement.
4. `selection_probabilities()` converts costs to positive recruitment weights; onlookers sample and improve sources.
5. A scout replaces one sufficiently stale source. An external archive preserves every best discovery, including a final scout improvement.

## Equations and why the operations exist

```text
f(x) = sum_j [x_j^2 + 10*(1-cos(2*pi*x_j))]
v_j = x_ij + phi*(x_ij - x_kj), phi ~ U(-1,1)
fitness(cost) = 1/(1+cost) if cost >= 0 else 1+abs(cost)
recruitment_probability_i = fitness_i / sum_source fitness
```

The partner index must differ from the current source; otherwise the difference vanishes. Greedy acceptance resets the trial counter only for an actual improvement. Scout restarts add exploration while the independent archive prevents losing a good historical result.

The linked mathematical guide defines the symbols, derives the course or
supplement model, and discusses applications. This folder's differences below
take precedence when the parent guide describes external-library output.

## Relation to the original

The existing supplement already implements the entire optimizer directly with math and random. Its independent copy needs no substitute package or altered variant. There is no hidden library optimizer behind a new wrapper.

## Run and verify

From the repository root:

```powershell
python -S -B Artificial-Bee-Colony/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -v
```

`-S` disables loading site-packages; these scripts need no pip installation.
The demonstration prints its result and does not download data or open plots.
All code and comments are in English.

## Interpretation and limits

Bound handling, recruitment, and the one-scout-per-cycle policy are deliberate choices. Performance on Rastrigin does not establish superiority on parameter estimation or real engineering tasks.

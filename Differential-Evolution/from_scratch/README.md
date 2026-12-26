# Differential Evolution: Food Proportions: From Scratch

Course section 3; derived from `../Artificial_intelligence_bioinspired_alg_DE%20%281%29.ipynb`.

[Current project guide](../README.md) | [Full mathematical development](../MATHEMATICS.md) | [Repository guide](../../README.md)

## What this version is

This subfolder contains executable algorithm code using **only Python's standard
library**. It does not import the parent's implementation. Standard modules such
as `random` and `math` provide random draws and elementary functions; selection,
updates, scoring, and bookkeeping remain visible in the source. The current
parent version is preserved so the two can be compared.

Choose nonnegative amounts of five foods so modeled nutrient percentages approach the course targets. Each candidate is a five-number vector; smaller percentage error is better.

## Follow the implementation

1. `combination()` and `population()` initialize food vectors.
2. `nutrient_percentages()` computes modeled proportions; `divergence()` sums absolute deviations from targets.
3. `select3()` samples three distinct individuals other than the target, by identity rather than vector equality.
4. `mutation()` builds a trial with the notebook's absolute donor difference and independent crossover decisions.
5. `run()` evaluates all trials against the same old generation, replaces improved targets, and carries cached scores forward.

## Equations and why the operations exist

```text
trial_j = a_j + F * abs(b_j - c_j) if U_j < CR else target_j
error = sum_nutrient abs(modeled_percentage - target_percentage)
```

The ratio objective explains why scaling every food amount equally does not change the nutrient proportions. The absolute difference is the course variant; conventional DE commonly uses a signed difference and a forced trial coordinate. This copy deliberately preserves the course operator.

The linked mathematical guide defines the symbols, derives the course or
supplement model, and discusses applications. This folder's differences below
take precedence when the parent guide describes external-library output.

## Relation to the original

The reviewed course implementation is already explicit standard-library Python. This copy removes Matplotlib output and the plotting flag, retaining the objective, parameters, donor selection, and synchronous replacement. Its numerical results match the reviewed parent for the same seed.

## Run and verify

From the repository root:

```powershell
python -S -B Differential-Evolution/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -v
```

`-S` disables loading site-packages; these scripts need no pip installation.
The demonstration prints its result and does not download data or open plots.
All code and comments are in English.

## Interpretation and limits

Printed amounts are not a clinical diet recommendation. The objective has no total-mass target or complete nutritional constraints. No vector/matrix package or DE library is used.

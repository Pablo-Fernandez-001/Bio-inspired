# Genetic Programming: Expression Trees: From Scratch

Supplement created for this repository; no course notebook exists for this project.

[Current project guide](../README.md) | [Full mathematical development](../MATHEMATICS.md) | [Repository guide](../../README.md)

## What this version is

This subfolder contains executable algorithm code using **only Python's standard
library**. It does not import the parent's implementation. Standard modules such
as `random` and `math` provide random draws and elementary functions; selection,
updates, scoring, and bookkeeping remain visible in the source. The current
parent version is preserved so the two can be compared.

Fit symbolic expressions to observations. Candidates are nested arithmetic trees, with separate training and held-out cases. The grammar and protected arithmetic define which expressions can execute.

## Follow the implementation

1. `random_tree()` creates a depth-bounded expression from valid terminals and operators.
2. `evaluate()` recursively interprets a tree; `mse()` compares its predictions with observations.
3. Fitness adds a node-count penalty to training error, limiting unnecessary expression growth.
4. `paths()`, `subtree()`, and `replace()` make subtree crossover and mutation explicit.
5. `run()` selects and reproduces within depth limits, then reports held-out error separately.

## Equations and why the operations exist

```text
MSE(tree) = sum_i (evaluate(tree,x_i) - y_i)^2 / number_of_cases
selection_cost = training_MSE + 0.001*node_count(tree)
```

A whole tree is executable structure, so an arbitrary numerical vector crossover would not preserve the grammar. Protected division avoids invalid execution, but changes mathematical division near its protected region. The size penalty makes complexity part of selection.

The linked mathematical guide defines the symbols, derives the course or
supplement model, and discusses applications. This folder's differences below
take precedence when the parent guide describes external-library output.

## Relation to the original

This standalone copy keeps the already explicit tree interpreter, operators, and genetic loop. It calls no symbolic-regression library and does not use eval() to execute arbitrary source text.

## Run and verify

From the repository root:

```powershell
python -S -B Genetic-Programming/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -v
```

`-S` disables loading site-packages; these scripts need no pip installation.
The demonstration prints its result and does not download data or open plots.
All code and comments are in English.

## Interpretation and limits

The allowed grammar and protected arithmetic restrict what can be discovered. A formula that fits finite training points is not necessarily the generating law; held-out error provides a separate check.

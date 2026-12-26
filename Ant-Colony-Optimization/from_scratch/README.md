# Ant Colony Optimization: Four and Five Nodes: From Scratch

Course section 7; derived from both original notebooks in the parent folder.

[Current project guide](../README.md) | [Full mathematical development](../MATHEMATICS.md) | [Repository guide](../../README.md)

## What this version is

This subfolder contains executable algorithm code using **only Python's standard
library**. It does not import the parent's implementation. Standard modules such
as `random` and `math` provide random draws and elementary functions; selection,
updates, scoring, and bookkeeping remain visible in the source. The current
parent version is preserved so the two can be compared.

Construct a permitted route from A to D (`main.py`) or A to E (`five_nodes_problem.py`). A route is a sequence of connected edge identifiers, not a tour required to visit every node.

## Follow the implementation

1. Read the graph records and problem comments in either entry point.
2. In the local `aco.py`, `prepare_graph()` validates endpoints, allowed edge continuations, positive costs, and termination.
3. `selection_probabilities()` normalizes pheromone/distance weights; `choose_edge()` performs roulette sampling.
4. `ant()` follows the chosen edge's continuations until the actual destination; `path_length()` validates and sums the completed route.
5. `run()` evaporates, constructs the whole colony, applies batch deposits, and archives the shortest route seen.

## Equations and why the operations exist

```text
weight_e = pheromone_e / distance_e
P(e | choices) = weight_e / sum_choice weight
length(route) = sum_edge distance_e
pheromone_e' = (1-rho)*pheromone_e + sum_ant I(e in route_ant)/length(route_ant)
```

A short immediate edge receives more local heuristic weight, but reinforcement uses complete route cost. Depositing only after every ant finishes prevents an unintended within-colony update order. The eligible set depends on the incoming edge; a node-level visited rule would remove some valid five-node routes.

The linked mathematical guide defines the symbols, derives the course or
supplement model, and discusses applications. This folder's differences below
take precedence when the parent guide describes external-library output.

## Relation to the original

The graph records, shared engine, and both entry points are copied locally, with no import of the parent's engine. The source images remain authoritative for corrected distances and continuations. Both notebooks are preserved as exact originals; stale AD selections are not copied back into executable code.

## Run and verify

From the repository root:

```powershell
python -S -B Ant-Colony-Optimization/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -v
```

`-S` disables loading site-packages; these scripts need no pip installation.
The demonstration prints its result and does not download data or open plots.
All code and comments are in English.

## Interpretation and limits

Both problems use acyclic edge-continuation graphs; physical node labels may repeat. This is a constrained teaching model, not arbitrary cyclic-network routing. Expected minima are 16 and 15; a finite stochastic search is not guaranteed to find them.

Also run `python -S -B Ant-Colony-Optimization/from_scratch/five_nodes_problem.py` from the repository root.

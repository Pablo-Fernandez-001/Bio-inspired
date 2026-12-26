# Island Model: Local Reproduction and Migration: From Scratch

Supplement created for this repository; no course notebook exists for this project.

[Current project guide](../README.md) | [Full mathematical development](../MATHEMATICS.md) | [Repository guide](../../README.md)

## What this version is

This subfolder contains executable algorithm code using **only Python's standard
library**. It does not import the parent's implementation. Standard modules such
as `random` and `math` provide random draws and elementary functions; selection,
updates, scoring, and bookkeeping remain visible in the source. The current
parent version is preserved so the two can be compared.

Maximize the number of one bits in several isolated populations. Every individual has an identity, genome, and parent history, so copying migrants and subsequent reproduction can be traced.

## Follow the implementation

1. `score()` counts one bits; `copy_individual()` copies data without sharing mutable genomes.
2. `reproduce()` selects parents within one island, combines their bits, mutates, and records parent IDs.
3. `run()` advances each island with an independent random stream.
4. Every migration interval, `migrate()` snapshots the best one or two individuals and sends copies around a ring.
5. Incoming migrants replace low-scoring residents; later local reproduction can use their genes.

## Equations and why the operations exist

```text
fitness(bits) = sum_j bits_j
recipient_island = (source_island + 1) mod island_count
migration_events = floor(generations / migration_interval)
```

Snapshotting all emigrants before replacement prevents an individual received this round from immediately traveling a second time. Migrants are copies, not children; the parent IDs of later children reveal whether immigrant ancestry participates in reproduction.

The linked mathematical guide defines the symbols, derives the course or
supplement model, and discusses applications. This folder's differences below
take precedence when the parent guide describes external-library output.

## Relation to the original

The original supplement was already a from-scratch evolutionary implementation. This independent copy exposes the same selection, crossover, mutation, and ring exchange, without a distributed-evolution package.

## Run and verify

From the repository root:

```powershell
python -S -B Island-Model/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -v
```

`-S` disables loading site-packages; these scripts need no pip installation.
The demonstration prints its result and does not download data or open plots.
All code and comments are in English.

## Interpretation and limits

The islands execute sequentially in one Python process. The topology illustrates isolated evolution and gene flow, not measured parallel speedup. Migrant count is deliberately limited to one or two for this lesson.

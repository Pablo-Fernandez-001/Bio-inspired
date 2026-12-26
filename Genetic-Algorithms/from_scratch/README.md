# Genetic Algorithms: Flight Scheduling: From Scratch

Course section 2; derived from `../Course_code_to_colab.ipynb`.

[Current project guide](../README.md) | [Full mathematical development](../MATHEMATICS.md) | [Repository guide](../../README.md)

## What this version is

This subfolder contains executable algorithm code using **only Python's standard
library**. It does not import the parent's implementation. Standard modules such
as `random` and `math` provide random draws and elementary functions; selection,
updates, scoring, and bookkeeping remain visible in the source. The current
parent version is preserved so the two can be compared.

Choose outbound and return flights for six travelers meeting in Rome. A chromosome has two integer flight indices per traveler; this is the same course problem, not a generic binary demonstration.

## Follow the implementation

1. `load_flights()` reads the shared `../flights.txt` dataset. Resolve the path relative to this file so another working directory cannot change the input.
2. `selected_flights()` decodes each pair of genes independently; `fitness_function()` adds prices and waiting time.
3. `genetic_algorithm()` samples a population, sorts cached scores, and retains an elite fraction.
4. `crossover()` combines two schedules at one cut; `mutation()` changes a single bounded index using the course step rule.
5. Evaluate new children, preserve elite scores, and print the best evaluated schedule.

## Equations and why the operations exist

```text
cost = sum(ticket_prices) + sum(latest_arrival - arrival_i)
       + sum(departure_i - earliest_departure)
child = parent_A[:cut] + parent_B[cut:]
```

Waiting is measured per traveler, so coordinating arrivals/departures changes the objective even when ticket prices agree. Adding money and minutes assumes the course's implicit tradeoff of one objective unit per minute. This is a modeling convention, not a unit conversion.

The linked mathematical guide defines the symbols, derives the course or
supplement model, and discusses applications. This folder's differences below
take precedence when the parent guide describes external-library output.

## Relation to the original

The existing reviewed algorithm already implements selection, crossover, mutation, and elitism directly. This independent copy keeps those operations and their corrections; only the dataset path changes. The notebook remains the exact original, including historical errors. The original indexing and bounds fixes are retained.

## Run and verify

From the repository root:

```powershell
python -S -B Genetic-Algorithms/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -v
```

`-S` disables loading site-packages; these scripts need no pip installation.
The demonstration prints its result and does not download data or open plots.
All code and comments are in English.

## Interpretation and limits

No optimizer package, NumPy, or plotting dependency is used. The data file is shared rather than duplicated. Solutions remain heuristic; the flight data and simple waiting objective are not a complete travel-booking model.

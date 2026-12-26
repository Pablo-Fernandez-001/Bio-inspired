# Genetic Algorithms: Flight Scheduling

**Mathematical development:** [Derivations, worked calculations, and assumptions](MATHEMATICS.md). Read alongside this guide for the origin of each objective and search rule, its connection to the implementation, and its application limits. Prerequisites: [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

**Origin: course section 2; the learner maintains the transcription.**

[Back to the project guide](../README.md)

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B Genetic-Algorithms/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## The problem

Six travelers leave different cities and meet in Rome (`FCO`). Each traveler
needs an outbound flight and a return flight. The search tries to reduce both
ticket prices and the time people wait for the rest of the group.

Evolution provides the analogy: a schedule is an individual, its flight choices
are genes, and a population contains many possible schedules. Better schedules
are retained and used to build the next generation.

## Files

| File | Purpose |
| --- | --- |
| [main.py](main.py) | Reviewed, import-safe flight loading, genetic search, and final reporting |
| [Course_code_to_colab.ipynb](Course_code_to_colab.ipynb) | Course notebook explaining the steps in separate cells |
| [flights.txt](flights.txt) | Available flights: origin, destination, departure, arrival, price |

## Representing one answer

A schedule contains 12 integers: two choices for each of the six travelers.

```text
[outbound_1, return_1, outbound_2, return_2, ..., outbound_6, return_6]
```

The numbers are indices into the flight lists, not airport codes or prices.
For example, `[1, 4, ...]` selects the second outbound option and fifth return
option for the first traveler. Indices start at zero.

`flight_domain(flights)` derives each gene's bounds from its route's option count.
The included data gives indices 0-9; different route lengths are supported.

The `flights` dictionary groups options by `(origin, destination)`. Each option
stores `(departure, arrival, price)`, making the selected flight easy to retrieve.

## Understanding the score

The intended objective is:

```text
cost = sum of ticket prices + sum of waiting times in minutes
```

`get_minutes()` converts a clock time such as `08:10` into `490`, so times can be
subtracted. The latest outbound arrival determines when the whole group is
present. Anyone arriving earlier waits. The earliest return departure sets the
reference for calculating waiting before the group leaves.

For example, if two people arrive at 10:00 and 11:00, the first waits 60 minutes.
The code also adds the corresponding return-departure differences.

**Smaller scores are better.** Adding prices and minutes gives them equal
numerical weight in this teaching example; it is a modeling choice, not a
currency conversion or a full travel-planning model.

## Functions and search steps

| Function | Responsibility |
| --- | --- |
| `load_flights(path)` | Read and validate CSV data; default path is beside the script |
| `flight_domain(flights)` | Derive valid indices from actual route lengths |
| `selected_flights(schedule, flights)` | Decode and validate each outward/return pair |
| `get_minutes(hour)` | Cache repeated clock-time conversions |
| `fitness_function(schedule, flights)` | Compute ticket cost plus waiting, without printing |
| `mutation(domain, schedule, probability, rng)` | Return an independent child with at most one bounded one-step mutation |
| `crossover(domain, first, second, rng)` | Combine parents at any internal chromosome cut |
| `genetic_algorithm(domain, objective, ...)` | Search with local randomness and cached elite scores |
| `print_schedule(schedule, flights)` | Display the final itinerary separately from evaluation |

The objective is supplied explicitly, for example
`lambda schedule: fitness_function(schedule, flights)`. File loading is explicit;
importing the module performs no search, data loading, or printing.

## Parameters in this file

| Setting | Default |
| --- | --- |
| Population size | 100 |
| Elitism | 0.2, retaining 20 parents |
| Mutation probability per child | 0.05 |
| Reproductive generations | 100 |
| Local random seed | 7 |

Elite count is `floor(elitism * population_size)` and must leave at least one
elite and room for children. Parent draws use only those elites. Unchanged
elite scores are reused; new children are evaluated immediately, including the
final generation. For deterministic fitness, objective calls are
`N + G*(N-E)`, or 8,100 at defaults, plus one final reporting call in `main()`.

## Running and verification

From the repository root:

```powershell
python Genetic-Algorithms/main.py
python -B -m unittest discover -s Genetic-Algorithms -v
```

The same script also works when launched from another directory because its
data path is resolved relative to the file. Tests cover the included routes,
outward/return indexing, exact waiting cost, mutation bounds, repeatability,
best-evaluated reporting, and invalid settings.

## Corrections relative to the first transcription

The Python implementation now uses Brussels code `BRU`, separate outward and
return genes, and the intended bounded mutation from the notebook. No-mutation
returns a copy rather than `None`. Parent selection excludes the old extra
rank, and crossover permits every internal cut. Repeated debug prints and
unused imports are removed.

The course notebook is unchanged. Its Colab data path still needs adapting when
used elsewhere. The model still assumes same-day clock times; overnight dates,
time zones, accommodation, and a required visit duration are not represented.

## Equations, with the corresponding code

### Encoding and initialization

For traveler `i` (counting from zero), `s[2*i]` selects the outbound option and
`s[2*i+1]` selects the return option. The intended constraint is:

```text
0 <= s[j] <= 9, with s[j] an integer
s[j] is drawn uniformly from {0, ..., 9} at initialization
```

There are `10^12` schedules if all 12 choices have ten independent options.
That explains the motivation for population search rather than manually trying
every schedule. It does not imply that evolution finds the best one.

### Time conversion and waiting

For a time with hours `h` and minutes `m`, `get_minutes()` computes:

```text
T(h, m) = 60*h + m
A = max_i T(outbound_arrival_i)
D = min_i T(return_departure_i)
W = sum_i [(A - T(outbound_arrival_i)) + (T(return_departure_i) - D)]
C = sum_i [outbound_price_i + return_price_i]
J(s) = C + W
```

`A` is the latest group arrival; `D` is the earliest return departure. Every
waiting term is nonnegative under the same-day clock assumptions. `J` is the
value intended by `fitness_function()`; select smaller `J`.

Worked example with two travelers: outbound arrivals are 10:00 and 11:00,
return departures are 17:00 and 18:30, and total tickets cost 400. Then
`A=660`, `D=1020`, `W=(60+0)+(0+90)=150`, and `J=400+150=550`.
The reviewed `fitness_function()` implements this calculation with correct
outward and return indices.

In a real model one might choose `J = alpha*C + beta*W`, with units and weights
representing the actual tradeoff. Those weights are an extension, not current
code. Overnight dates, time zones, and trip duration would also need explicit
representation.

### Elitism, crossover, and mutation

For population size `N` and elite fraction `e`:

```text
elite_count = floor(e*N)
child = parent_A[:k] + parent_B[k:]
P(attempt one-gene mutation of child) = p
```

`k` is the randomly selected crossover point. For example, parents
`[1,2,3,4]` and `[5,6,7,8]` with `k=2` produce `[1,2,7,8]`.
Cutting at an odd position can mix a traveler's outbound and return choices;
the representation allows that.

The notebook's intended mutation decreases an index by one when it is above
the lower bound, otherwise increases it by one. Fixed-value genes stay unchanged.
The probability applies to the child as a whole, with one gene selected when
mutation occurs; it is not applied independently to all twelve genes.

The script chooses uniformly among the preserved elites, with replacement.
This is truncation-based parent selection, not fitness-proportional roulette.

## Applications and when this representation helps

The same structure can represent employee shifts, machine assignments, or
discrete product configurations: a gene chooses one option, and a score measures
the full plan. A crossover is useful only if combining fragments can produce
meaningful candidates. Constraints may require repair or penalties.

For continuous quantities, the differential-evolution folder offers a more
direct numerical representation. For exact scheduling requirements, compare
against constraint or mathematical optimization rather than assuming a genetic
algorithm is necessary.

## How to evaluate changes

Run multiple seeds using `genetic_algorithm(..., seed=...)`, compare the best and
typical costs, and count objective evaluations. A good-looking single schedule
does not establish optimality. Verify every selected index and route exists,
and check the time assumptions before trusting the score.

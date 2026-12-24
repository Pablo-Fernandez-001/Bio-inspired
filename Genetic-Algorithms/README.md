# Genetic Algorithms: Flight Scheduling

**Mathematical development:** [Derivations, worked calculations, and assumptions](MATHEMATICS.md). Read alongside this guide for the origin of each objective and search rule, its connection to the implementation, and its application limits. Prerequisites: [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

**Origin: course section 2; the learner maintains the transcription.**

[Back to the project guide](../README.md)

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
| [main.py](main.py) | Python transcription with intermediate prints and the genetic search |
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

`domain = [(0, 9)] * (len(people) * 2)` gives each gene the allowed range 0–9.
This assumes every route has ten available options; changing the data may
require changing the domain too.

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

| Function | What it does | Why it is needed |
| --- | --- | --- |
| `print_schedule()` | Prints the flights selected by a schedule | Turns numeric genes into a readable itinerary |
| `get_minutes()` | Converts a time string into minutes after midnight | Allows the objective to compare times numerically |
| `fitness_function()` | Calculates ticket cost plus waiting | Gives selection a way to compare schedules |
| `mutation()` | Is intended to adjust one randomly chosen flight index | Explores a nearby schedule |
| `crossover()` | Joins a prefix of one parent with a suffix of another | Reuses parts of existing schedules |
| `genetic_algorithm()` | Creates, evaluates, selects, and reproduces candidates | Repeats the search over multiple generations |

One generation evaluates the population, sorts candidates by increasing cost,
keeps an elite group, and fills the population using crossover and mutation.
Elitism protects useful schedules from being lost while new ones are explored.

## Parameters in this file

| Setting | Meaning |
| --- | --- |
| Population size `100` | Number of schedules explored together |
| Elitism `0.2` | Keeps 20% of the population before reproduction |
| Mutation probability `0.05` | Intended probability of changing one gene in a new child |
| Global generations `500` | Default used by the function definition |
| Final call uses `100` generations | Overrides that default for the actual call at the bottom |

More generations or candidates increase the work performed; they do not prove
that a globally optimal schedule has been found.

## Execution context and current limitations

The script opens `./flights.txt`, relative to the working directory. Its expected
launch location is therefore this folder:

```powershell
cd Genetic-Algorithms
python main.py
```

This is the expected path setup, not a claim that the transcription is fixed.
The current `main.py` has issues that can prevent completion:

- Brussels is written as `BRI` in `people`, while the data uses `BRU`.
- The second loop in `fitness_function()` starts its index at `1` instead of `-1`,
  which shifts choices and eventually accesses beyond the schedule.
- `mutation()` can return `None` when no mutation occurs. Its increment logic can
  also move an index beyond the allowed upper bound.
- `print_schedule()` uses the same index for a traveler's outbound and return
  choices instead of advancing to the return gene.

The notebook is useful for comparing those sections with the transcription.
Its flight path is `/content/flights.txt`, so a Colab session needs the file
uploaded there or the path adapted. Times are treated as same-day clock values;
overnight travel and time zones are not modeled.

Once the transcription is corrected, the intended result is a readable schedule
and its combined cost, not a classification label or an accuracy percentage.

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
The current index error must be corrected before the script implements this
calculation reliably.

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
the lower bound, otherwise increases it by one. The transcription differs, as
listed above. The probability applies to the child as a whole, after choosing
one gene; it is not a 5% probability independently applied to all 12 genes.

The script draws parent indices uniformly from `0` through `elite_count`,
inclusive. For `elite_count=20`, that includes rank 21 as a possible parent;
it is not exactly sampling only the 20 preserved elites. This is also not
roulette-wheel selection: no probability proportional to fitness is calculated.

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

Run multiple seeds after correcting the transcription, compare the best and
typical costs, and count objective evaluations. A good-looking single schedule
does not establish optimality. Verify every selected index and route exists,
and check the time assumptions before trusting the score.

# Differential Evolution: Food Quantities

**Mathematical development:** [Derivations, worked calculations, and assumptions](MATHEMATICS.md). Read alongside this guide for the origin of each objective and search rule, its connection to the implementation, and its application limits. Prerequisites: [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

**Origin: course section 3; the learner maintains the transcription.**

[Back to the project guide](../README.md)

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B Differential-Evolution/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## The problem

Choose amounts of five foods so the modeled nutrient mixture approaches:

- 55% carbohydrates.
- 30% protein.
- 15% lipids (fat).

One candidate is a vector of five numerical quantities, interpreted as grams:

```text
[chicken breast, sweet potato, brown rice, egg, beans]
```

Unlike the flight example's integer choices, these values describe quantities
that can vary continuously. The nutrient coefficients are example data for
learning the algorithm, not a validated nutrition model.

## Files

| File | Purpose |
| --- | --- |
| [main.py](main.py) | Python transcription with vector generation, scoring, mutation, and a loop |
| [Course notebook](Artificial_intelligence_bioinspired_alg_DE%20%281%29.ipynb) | Original cell-by-cell example |

## How the objective works

`divergence()` multiplies each food quantity by coefficients representing its
carbohydrate, protein, and lipid content. It then divides each nutrient total by
the sum of those three totals to obtain percentages.

```text
error = abs(carbohydrate_percentage - 55)
      + abs(protein_percentage - 30)
      + abs(lipid_percentage - 15)
```

**Smaller is better; zero means the modeled proportions match the target.**
For example, 50% carbohydrate, 35% protein, and 15% lipid gives an error of
`5 + 5 + 0 = 10` percentage points.

These percentages are shares of the modeled nutrient mass, not calorie shares
or percentages of total dish weight. Scaling every food amount by the same
positive factor leaves the proportions unchanged. The objective therefore does
not determine a unique portion size, total calories, or a balanced diet.

## Functions and data flow

| Function | Role |
| --- | --- |
| `combination()` | Creates five random starting quantities, each from 0 up to but excluding 200 |
| `population(num)` | Creates several candidate meals |
| `divergence(dish, show=False)` | Scores a candidate and optionally prints its nutrient proportions |
| `select3(parental, population)` | Selects three distinct individuals excluding the target by identity |
| `mutation(parental_vector, three)` | Builds a trial vector using those vectors and the parent |
| `best_vector(pop)` | Returns the candidate with the smallest error |

For each parent, the example chooses vectors `A`, `B`, and `C`. At each coordinate,
it either creates a value from these vectors or keeps the parent's value:

```text
with probability CR: trial[j] = A[j] + F * abs(B[j] - C[j])
otherwise:           trial[j] = parent[j]
```

The difference between `B` and `C` supplies a step size based on the population.
`F` scales that step, while `CR` controls how often coordinates are changed.
The trial replaces its parent only when its divergence is smaller.

The absolute difference is the formula used in this course example. Standard
DE/rand/1 uses the signed difference `B[j] - C[j]`; the absolute value removes
its direction. The example also does not force at least one changed coordinate,
so a trial can be identical to its parent.

## Parameters and results

| Parameter | Value | Meaning |
| --- | --- | --- |
| `CR` | `0.5` | Probability of using the new value at a coordinate |
| `F` | `0.8` | Scale applied to the vector difference |
| Final population size | `5` | Number of meals in the final search loop |
| Iterations | `150` | Number of passes over the population |

The intended output is the best quantity vector, its divergence, and a plot
of divergence over iterations. A falling score means closer target proportions,
not improved classification accuracy.

## Execution and reviewed status

```powershell
python Differential-Evolution/main.py
python Differential-Evolution/main.py --no-plot
python -B -m unittest discover -s Differential-Evolution -v
```

Importing the file performs no search or plotting. `run()` uses a local random
generator and returns `best_vector`, `best_value`, `history`, and
`evaluations`. History includes initialization and each completed generation.
Matplotlib is imported only when a plot is requested.

Donor selection now samples three distinct individuals without replacement and
excludes the target by identity, so equal-valued individuals remain eligible.
Evaluation validates five finite nonnegative quantities and positive modeled
nutrient mass. It is silent unless `show=True`. Each target is processed once
against a snapshot of the old population, with cached parent scores.

The absolute-difference donor and absence of a forced crossover coordinate are
preserved. Initial quantities are below 200, but later quantities are not capped.
This is still a ratio-matching demonstration, not a constrained dietary model.
The original nutrient coefficients are retained; the notebook uses different
rice carbohydrate and bean lipid values, as detailed below.

The earlier nested-list donor bug, shadowed `sum`, in-loop population mutation,
and incorrect plotting import are corrected. Five tests cover the nutrient
calculation, scale invariance, donor identity, exact course mutation, repeatable
search, and objective accounting. With five candidates and 150 generations,
the run makes `5*(150+1)=755` objective calls. The final printed breakdown
adds one reporting evaluation.

## Nutrient equations and units

Let `x_j` be grams of food `j`, ordered as in the candidate vector. Let `c_j`,
`p_j`, and `l_j` be the carbohydrate, protein, and lipid coefficients. The
transcription's coefficient table is:

| Food j | c_j | p_j | l_j |
| --- | --- | --- | --- |
| Chicken breast | 0.05 | 0.23 | 0.05 |
| Sweet potato | 0.24 | 0.02 | 0.0 |
| Brown rice | 0.20 | 0.026 | 0.01 |
| Egg | 0.015 | 0.13 | 0.089 |
| Beans | 0.29 | 0.095 | 0.014 |

These are the numbers in `main.py`, not corrected nutrition data. Its notebook
instead uses `0.26` for rice carbohydrate and `0.14` for bean lipid.

```text
C = sum_j c_j*x_j          carbohydrate grams in the model
P = sum_j p_j*x_j          protein grams in the model
L = sum_j l_j*x_j          lipid grams in the model
S = C + P + L             total modeled nutrient mass
q_C = 100*C/S
q_P = 100*P/S
q_L = 100*L/S
J(x) = abs(q_C-55) + abs(q_P-30) + abs(q_L-15)
```

`sum(x)` is the dish weight, while `S` counts only the modeled nutrients.
They are different quantities. Division requires `S > 0` for a meaningful
nonnegative-quantity meal.

For `x=[100,0,0,0,0]`, the transcription gives `C=5`, `P=23`, `L=5`, and
`S=33`. Therefore `q_C=15.15`, `q_P=69.70`, `q_L=15.15`, approximately.
The objective is about `39.85+39.70+0.15=79.70` percentage points. Doubling
the chicken to 200 grams gives the same percentages and score.

## Mutation, crossover, and replacement equations

For target vector `x_i`, choose three other vectors `a`, `b`, and `c`.
The conventional DE/rand/1 donor and the course donor differ:

```text
conventional donor: v_j = a_j + F*(b_j-c_j)
course donor:       v_j = a_j + F*abs(b_j-c_j)
trial:              u_j = v_j if U_j < CR, otherwise x_i[j]
replacement:        x_i(next) = u if J(u) < J(x_i), otherwise x_i
```

`U_j` is a separate uniform draw for coordinate `j`. `F` has no gram units;
it scales a difference measured in grams. For `a_j=40`, `b_j=10`, `c_j=30`,
and `F=0.8`, conventional DE proposes `24`, while the course formula proposes
`56`. The absolute value therefore changes the search direction.

`CR=0.5` means each of five coordinates has a 50% chance of taking its donor
value. This implementation has probability `(1-CR)^5 = 1/32` of selecting no
donor coordinates at all, even before considering equal values. Conventional
binomial crossover commonly forces one donor coordinate; this version does not.

At least four usable distinct individuals are needed for a target and its three
donors. Changing the task dimension also requires changing the candidate
generator and the objective, not only a population-size setting.

## Applications and modeling choices

This approach fits problems where an evaluator accepts a vector of numerical
parameters: simulation calibration, component dimensions, or controller gains.
It is useful when objective derivatives are unavailable or inconvenient.
It can require many evaluations, so an expensive simulator changes the cost
of a run substantially.

For a practical food-allocation model, decide whether the target is nutrient
mass, energy shares, or absolute intake. Add portion bounds and any required
cost, calorie, or minimum-intake constraints. Those requirements are absent
from this demonstration; a low divergence alone does not satisfy them.

## Interpreting experiments

Record the objective, feasible quantities, and evaluation count for multiple
seeds. Vary `F` to study step size and `CR` to study coordinate mixing, one at
a time. A flat curve can mean convergence, ineffective trials, or a problem
in the implementation; inspect candidates rather than treating the curve as
proof of success.

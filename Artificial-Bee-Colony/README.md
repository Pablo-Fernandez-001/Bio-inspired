# Artificial Bee Colony: Search, Recruitment, and Abandonment

**Mathematical development:** [Derivations, worked calculations, and assumptions](MATHEMATICS.md). Read alongside this guide for the origin of each objective and search rule, its connection to the implementation, and its application limits. Prerequisites: [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

**Origin: supplemental material; not in the course syllabus.**

[Back to the project guide](../README.md)

**Artificial Bee Colony (ABC)** searches for a vector of numerical parameters
that minimizes an objective. This example implements the employed, onlooker,
and scout phases directly in Python so their mechanics are visible. It does
not require an optimization package or any third-party dependency.

The executable demonstration minimizes two-dimensional **Rastrigin**, a function
with many local minima and a known global minimum. A second worked application
uses the same optimizer to fit a line to observations.

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B Artificial-Bee-Colony/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## Files and commands

| File | Purpose |
| --- | --- |
| [main.py](main.py) | Generic bounded ABC optimizer and the Rastrigin demonstration |
| [test_main.py](test_main.py) | Ten checks of the equations, search behavior, bounds, and applications |

From the repository root:

```powershell
python Artificial-Bee-Colony/main.py
python -B -m unittest discover -s Artificial-Bee-Colony -v
```

The example was verified with Python 3.14.3. All imports are from the standard
library: `math` supplies numerical functions, and `random` supplies the local
pseudorandom generator. No data files need downloading.

## 1. What the biological terms mean in code

| Biological analogy | Computational object | Role in this example |
| --- | --- | --- |
| Food source | A vector of candidate parameters | A possible answer to the problem |
| Nectar quality | A positive fitness derived from objective cost | Determines onlooker recruitment |
| Employed bee | One local search attempt for its assigned source | Every source receives attention |
| Onlooker bee | A source selected using fitness probabilities, then searched locally | Better sources attract more attempts |
| Scout bee | Replacement of an abandoned source by a random point | Reintroduces exploration |
| Failure counter | Number of consecutive unsuccessful proposals for one source | Tracks stagnation |
| Colony memory | A separate copy of the best point found so far | Protects the answer when a source is abandoned |

The program does not simulate physical insects, flights, flowers, or time in a
real hive. These roles organize a numerical search. The source dictionaries
store `position`, `value`, and `trials`; bees are actions, not separate objects.

With `N=30` food sources there are 30 employed attempts and 30 onlooker attempts
per cycle. The usual employed-plus-onlooker colony count would be 60. A scout
is an abandonment role, not another permanently allocated population of 30.

## 2. The optimization problem

Let `x` be a vector of `D` coordinates, each with a lower and upper bound:

```text
minimize f(x)
subject to lower_j <= x_j <= upper_j, for j = 1, ..., D
```

For example, `bounds=[(-5.12,5.12),(-5.12,5.12)]` describes a two-dimensional
box. A candidate such as `[1.2,-0.4]` is one food source. Its coordinates are
not probabilities or bee counts; their meaning comes from the objective.

The objective must return a finite numerical cost, be deterministic for this
implementation, and leave its input unchanged. The optimizer minimizes cost;
it does not assume that higher raw values are better.

### The Rastrigin equation

```text
f(x) = 10*D + sum_(j=1..D) [x_j^2 - 10*cos(2*pi*x_j)]
     = sum_(j=1..D) [x_j^2 + 10*(1 - cos(2*pi*x_j))]
```

The code uses the second, equivalent form to reduce subtraction of large
constant terms near the minimum. `math.fsum` adds the coordinate contributions.

The quadratic term pulls the cost upward as a coordinate moves away from zero.
The cosine adds repeated ripples, creating competing local valleys. Each term
is nonnegative in exact arithmetic, and every term is zero at the origin.
Therefore the global minimum is `f([0,...,0])=0`.

Two-dimensional reference values:

| Position | Cost | Explanation |
| --- | --- | --- |
| `[0,0]` | `0` | Known global optimum |
| `[1,-1]` | `2` | Cosines are 1; squared terms sum to 2 |
| `[0.5,0]` | `20.25` | First cosine is -1, contributing `0.25+20` |

This is a search benchmark, not an application dataset. Its known answer lets
us check a run instead of guessing whether a printed result is good.

## 3. Initialization: give the colony a starting population

For source `i` and coordinate `j`, `new_source()` draws:

```text
x_ij = lower_j + U_ij*(upper_j-lower_j), with U_ij uniform in [0,1]
```

It evaluates the new vector once and initializes its failure counter to zero.
The first best point is selected from this initial population.

Bounds must be nonempty, finite, strictly ordered, and have a finite width in
floating-point arithmetic. At least two sources are needed because local search
requires a different partner. Costs such as NaN or infinity are rejected by
`evaluate()` before they can break comparisons and probabilities.

`random.Random(seed)` is local to the run. Repeating the same seed and settings
in the same environment repeats the random sequence without resetting random
state used elsewhere in a larger program.

## 4. Employed phase: explore a neighbor of every source

`neighbor()` chooses another source `k != i`, one coordinate `j`, and a signed
coefficient `phi` uniformly from `[-1,1]`. It copies the current vector and
changes just the chosen coordinate:

```text
v_ij = x_ij + phi*(x_ij-x_kj)
v_iq = x_iq for every q != j
```

The population supplies a step scale: widely separated coordinates allow larger
steps; similar ones produce small steps. The sign of `phi` permits movement
toward or away from the reference. The partner need not be better than the
source, and the proposal does not directly use the best remembered point.

For `x_i=[2,1]`, `x_k=[-1,3]`, `j=0`, and `phi=-0.5`:

```text
v_i0 = 2 + (-0.5)*(2-(-1)) = 0.5
v_i  = [0.5,1]
```

Only the first coordinate changes. Choosing a different partner does not
guarantee a different coordinate value; a zero difference or zero coefficient
can produce an unchanged proposal.

### Boundary handling

The selected coordinate is clipped before evaluation:

```text
v_ij = max(lower_j, min(upper_j, v_ij))
```

If a proposal gives `1.8` for a bound `[-1,1]`, the evaluated coordinate is `1`.
Clipping is a local implementation choice. It is simple, but it can concentrate
proposals at boundaries; reflection or resampling would be different variants.

### Greedy acceptance and the failure counter

`improve()` evaluates the candidate and applies:

```text
if f(v_i) < f(x_i):
    x_i = v_i
    stored_cost_i = f(v_i)
    trials_i = 0
else:
    keep x_i and stored_cost_i
    trials_i = trials_i + 1
```

Equality is a failure to improve, not a success. If the old cost is 4 and the
candidate cost is 3, accept and reset the counter; a cost of 4 or 5 increments
it. These decisions compare objective values directly. Fitness conversion is
needed for recruitment, not for greedy acceptance.

Employed updates are immediate: a later source can use an earlier improved
source as its partner. The phase is sequential rather than a simultaneous
update from a frozen population.

## 5. Onlooker phase: recruit more search effort to better sources

Raw minimized costs cannot be used directly as selection weights: they would
favor larger costs and might be negative. The positive quality mapping is:

```text
fit_i = 1/(1+f_i)   if f_i >= 0
fit_i = 1+abs(f_i)  if f_i < 0
p_i = fit_i / sum_k fit_k
```

Lower costs produce larger fitness. For example, costs `[0,1,5]` give fitness
`[1,1/2,1/6]` and probabilities `[0.6,0.3,0.1]`. A negative cost of `-2`
gives fitness 3, so the optimizer can also handle objectives below zero.

`selection_probabilities()` divides all weights by their largest value before
summing. This keeps the same ratios while avoiding overflow from summing
several large fitness values. Extremely different magnitudes can still lose
very small probabilities through floating-point underflow.

The phase draws `N` source indices with replacement using `rng.choices()`.
One source may receive several onlookers and another none. For the probabilities
above and 30 onlookers, expected visit counts are `[18,9,3]`; an actual random
sample need not equal these expectations.

Every chosen source uses the same neighbor equation and greedy acceptance as
an employed bee. Probabilities are calculated once at phase start and held
fixed until the next cycle, even when positions improve during the phase.
That scheduling choice is explicit so results can be reproduced.

## 6. Scout phase: abandon persistent stagnation

After the two local-search phases, the source with the highest `trials` counter
is considered for replacement:

```text
i_star = index with the largest trials counter
if trials_i_star >= limit:
    replace that source with a fresh uniform random point
    reset its counter to 0
```

This implementation abandons **at most one source per cycle**. Ties use the
first source index. The threshold is `>= limit`; alternative variants may use
a different inequality or replace every eligible source.

`limit=50` means 50 consecutive failed attempts for that source, not 50 cycles.
Several onlookers can increment its counter in one cycle. A successful proposal
resets it. Scout replacement costs one additional objective evaluation.

Small limits encourage frequent restarts but can discard useful regions too
soon. Large limits permit longer refinement but can leave stalled sources in
place. There is no universal correct value; the demo uses 50 for its small task.

## 7. Why best memory must be separate from the population

A good source can stagnate near an optimum, reach the abandonment limit, and
be replaced by a worse random source. The algorithm therefore stores a copy
of the best position and value separately.

The code updates that memory before abandonment and immediately after a scout
discovery. The latter check matters on the final cycle: the last scout might
find the best answer. List copying prevents later changes from corrupting
the remembered point.

The best-so-far history cannot increase for deterministic objectives, although
the current population's best or average cost can increase after a restart.
Archiving the best does not force the colony to keep searching around it.

## 8. Follow one complete cycle

```text
Start with N sources, cached costs, counters, and best memory
    |
    +-- Employed: N neighbor evaluations, one per source
    |
    +-- Compute fitness probabilities from the updated population
    |
    +-- Onlookers: N selected-source neighbor evaluations
    |
    +-- Archive the best source before any abandonment
    |
    +-- Scout: replace at most one stalled source and archive any better discovery
    |
    +-- Record the best cost and begin the next cycle
```

The loop always completes its requested cycle count. The printed tolerance
check describes the final benchmark result; it is not an early-stopping rule.

## 9. Parameters, work, and returned results

| Argument | Default | Meaning / effect |
| --- | --- | --- |
| `objective` | Required | Callable returning the minimized cost of a position |
| `bounds` | Required | One `(lower,upper)` pair per coordinate |
| `food_sources` | `30` | N sources, N employed attempts, and N onlooker attempts |
| `cycles` | `300` | Number of complete cycles; must be a positive integer |
| `limit` | `50` | Positive integer count of failed attempts before scout eligibility |
| `seed` | `7` | Local pseudorandom starting seed |

`food_sources` must also be an integer. Increasing population or cycles usually
increases objective evaluations; it does not guarantee a better final answer.

The returned dictionary contains:

| Key | Interpretation |
| --- | --- |
| `best_position` | A copied coordinate vector for the best evaluated point |
| `best_value` | Its objective cost, smaller is better |
| `history` | Initial best cost followed by the archived best after every cycle |
| `evaluations` | Number of objective calls, including initialization and scouts |
| `scout_resets` | Number of abandoned sources replaced by random points |

For `N` sources, `C` cycles, and `R` replacements:

```text
evaluations = N + 2*N*C + R
0 <= R <= C
history length = C + 1
```

For the default checked run, this is `30 + 2*30*300 + 2 = 18032` calls. Counting
calls is more useful than comparing iteration counts between different methods
when their iterations perform different amounts of work.

The Python implementation also copies D-coordinate vectors for proposals,
samples onlooker indices, and scans sources for best and stalled candidates.
An expensive objective can dominate the runtime; this small benchmark cannot
predict runtime for a costly simulation.

## 10. Checked benchmark results

With the defaults and Python 3.14.3, seed 7 produced:

```text
Initial best cost:   9.0631295728
Cycle 25 best cost:  1.4026435516e-04
Cycle 50 best cost:  7.8283732029e-07
Cycle 300 best cost: 1.4921777329e-68
Best position:      [1.6127022426e-35, -1.2108549243e-34]
Evaluations:        18032
Scout replacements: 2
```

Five separately seeded runs were checked with the same budget:

| Seed | Initial best cost | Final best cost | Evaluations | Scout replacements |
| --- | --- | --- | --- | --- |
| 0 | 3.617296 | 2.940646e-67 | 18031 | 1 |
| 1 | 2.916341 | 6.001050e-69 | 18031 | 1 |
| 7 | 9.063130 | 1.492178e-68 | 18032 | 2 |
| 42 | 11.552932 | 5.169317e-70 | 18030 | 0 |
| 99 | 9.709729 | 3.462527e-66 | 18033 | 3 |

All finished below the demonstration tolerance `1e-6`. These are floating-point
results on a small separable function, not exact-arithmetic certificates or
convergence guarantees. Near zero, the cosine calculation can round to 1, so
very small printed values should not be interpreted as comparable practical
measurement precision. Use an application-appropriate tolerance.

## 11. A practical adaptation: fit a line

Suppose observations follow `y = a*x + b`. The food source becomes `[a,b]`, and
the objective becomes mean squared prediction error:

```text
MSE(a,b) = (1/M) * sum_(m=1..M) (a*x_m + b - y_m)^2
```

Here `M` counts observations and is unrelated to the source count `N`.
For observations `[(-2,-3),(-1,-1),(0,1),(1,3),(2,5)]`, the known line is
`a=2`, `b=1`. Candidate `[1,0]` has residuals `[1,0,-1,-2,-3]`, giving
`MSE=(1+0+1+4+9)/5=3`. Candidate `[2,1]` gives zero error.

Run this Python snippet **from inside the `Artificial-Bee-Colony` folder** so
`from main import ...` selects the local example:

```python
from main import artificial_bee_colony

data = [(-2, -3), (-1, -1), (0, 1), (1, 3), (2, 5)]

def mean_squared_error(parameters):
    slope, intercept = parameters
    return sum((slope*x + intercept - y)**2 for x, y in data) / len(data)

result = artificial_bee_colony(
    mean_squared_error,
    bounds=[(-5, 5), (-5, 5)],
    cycles=100,
    seed=7,
)
print(result["best_position"])
print(result["best_value"])
```

The checked result was approximately `[2.0000000000000027,1.000000000000022]`,
with MSE about `5.04e-28`. The colony rules were unchanged; only the objective
and bounds changed. A direct least-squares calculation is simpler for this
linear problem. This example demonstrates adaptation rather than a reason to
prefer ABC over that analytical solution.

## 12. Where to apply ABC and how to evaluate it

ABC can explore bounded continuous parameters when candidate quality can be
evaluated, including simulation calibration, design dimensions, or controller
gains. Define units, valid ranges, and a meaningful cost before searching.
If there are additional feasibility constraints, this box-bounded implementation
does not automatically enforce them; the model needs repair, parameterization,
or an appropriate constrained-selection strategy.

For a new application, replace `objective`, choose bounds with one entry per
parameter, and retain the source/counter/phase mechanics. Verify the objective
independently with known points. Compare against a simple baseline and use
multiple seeds, evaluation budgets, and task-specific success criteria.

The current implementation assumes deterministic costs and caches them.
For noisy measurements, a single lucky evaluation can pollute best memory;
repeated evaluations and an explicit noise strategy would be needed. High
dimensionality can also make one-coordinate proposals slow to improve coupled
parameters. No claim is made that this demonstration outperforms other optimizers.

## 13. Reading and testing the implementation

Read the functions in this order:

1. `rastrigin()` defines the demo objective.
2. `evaluate()` checks scores; `new_source()` creates a candidate record.
3. `neighbor()` creates a bounded proposal without overwriting its parent.
4. `improve()` implements greedy acceptance and failed-attempt tracking.
5. `selection_probabilities()` prepares onlooker recruitment weights.
6. `artificial_bee_colony()` connects the phases and maintains best memory.
7. `main()` reports progress and the final benchmark result.

The ten tests cover known benchmark values, recruitment probabilities including
negative costs, one-coordinate proposals and clipping, greedy acceptance,
counter updates, scout replacement, best-memory preservation, final-scout
discovery, evaluation accounting, valid bounds, repeatability, invalid scores,
and a separate line-fitting objective.

An unchanged proposal still counts as one evaluated attempt. The limit and
single-scout policy are tested using a constant objective, where no proposal
can improve. This checks abandonment directly rather than hoping a random
benchmark happens to trigger it.

## 14. Sources and the exact variant implemented

The [original Karaboga report](https://abc.erciyes.edu.tr/pub/tr06_2005.pdf)
introduces the bee-colony search model. The author's
[algorithm homepage](https://abc.erciyes.edu.tr/) connects the biological roles
to optimization. The [detailed pseudocode](https://abc.erciyes.edu.tr/pub/PsuedoCode.pdf)
and [worked procedure](https://abc.erciyes.edu.tr/pub/Step%20by%20Step%20Procedure%20of%20ABC.pdf)
give the neighbor, fitness, recruitment, and replacement mechanics.

This repository explicitly chooses one-coordinate changes, clipping, sequential
updates, phase-start onlooker probabilities, strict cost improvement,
`trials >= limit`, at most one scout reset per cycle, and a separate best archive.
These choices define the demonstrated implementation; other ABC variants may
schedule or repair proposals differently. The benchmark and line-fitting
calculations above explain this local code rather than reproducing a published
performance comparison.

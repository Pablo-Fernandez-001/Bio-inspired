# Optimization Benchmarks: Compare Evidence, Not Names

**Mathematical development:** [Derivations, worked calculations, and assumptions](MATHEMATICS.md). Read alongside this guide for the origin of each objective and search rule, its connection to the implementation, and its application limits. Prerequisites: [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

**Origin: supplemental experimental material; not a course algorithm.**
[Back to the project guide](../README.md)

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B Optimization-Benchmarks/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## Run

```powershell
python Optimization-Benchmarks/main.py
python -B -m unittest discover -s Optimization-Benchmarks -v
```

[main.py](main.py) compares the existing bounded ABC optimizer with uniform
random search. [test_benchmarks.py](test_benchmarks.py) verifies budget control,
bounds, archives, and repeatability. No third-party dependencies are needed;
the ABC script is loaded by its path, independently of the working directory.

## A common experimental contract

Both methods use two coordinates in `[-5.12,5.12]^2`, minimize the same scalar
objective, and receive exactly 1,000 objective calls per run. Initialization
and scout discoveries consume calls too. Five seeds are used: 0, 1, 7, 42, 99.
The same seed is a repeatability tool, not a claim that both methods see the
same candidate sequence after their search rules diverge.

The three problems have known zero optimum costs:

```text
Sphere:              f(x,y) = x^2+y^2
Rotated ellipsoid:   f(x,y) = ((x+y)/sqrt(2))^2 + 100*((x-y)/sqrt(2))^2
Rastrigin:           f(x,y) = sum_(z in {x,y}) [z^2+10*(1-cos(2*pi*z))]
```

Sphere is a smooth separable reference, the ellipsoid couples coordinates,
and Rastrigin has repeated local valleys. These test different mechanisms;
they do not represent every application or problem dimension.

## Random search baseline

For each call and coordinate, independently draw:

```text
x_j = lower_j + Uniform(0,1)*(upper_j-lower_j)
```

Retain the best evaluated point. There is no learning, population selection,
or local search. This inexpensive baseline shows whether an optimizer uses
its evaluations more effectively on the tested task.

ABC uses 10 sources, limit 20, and its existing employed/onlooker/scout
implementation. These differ from that folder's standalone defaults and are
explicitly part of this experiment.

## Enforcing exactly the same call budget

`BudgetedObjective` checks the cap before calling the underlying function,
validates bounds and finite cost, increments the counter, and archives the best
evaluated point. If a method asks for call 1,001, `BudgetExhausted` is raised
before that call occurs.

`execute()` handles only that expected stop for ABC; unrelated errors are not
hidden. The wrapper retains discoveries from a partially completed cycle,
including initialization, instead of waiting for the optimizer to return its
own archive. Random search performs exactly the allowed number of draws.

This is an objective-call comparison, not a runtime comparison. Sorting,
sampling, interpreter work, and algorithm overhead can differ. Returned
`history` has one best-so-far cost for each evaluated candidate, not per cycle.

## Reporting equations

For final costs `c_1,...,c_5` across seeds:

```text
reported error = c_i - known_optimum_cost = c_i in these examples
median = central ordered value
IQR = Q3-Q1, with inclusive sample quartiles
success_count = sum_i I(c_i < 1e-6)
```

The median is less driven by one outlier than a mean; IQR shows central
dispersion. Success tolerance is an experimental choice. Five trials are a
small descriptive sample, not a statistical significance analysis.

Checked output at the default budget:

| Problem | Method | Median final cost | IQR | Successes |
| --- | --- | --- | --- | --- |
| Sphere | Random | 2.28966e-2 | 2.18000e-2 | 0/5 |
| Sphere | ABC | 3.48703e-13 | 8.17378e-13 | 5/5 |
| Rotated ellipsoid | Random | 3.20862e-1 | 5.08972e-1 | 0/5 |
| Rotated ellipsoid | ABC | 1.68027e-1 | 1.59793e-1 | 0/5 |
| Rastrigin | Random | 1.26473 | 1.98766 | 0/5 |
| Rastrigin | ABC | 9.84714e-6 | 3.00235e-5 | 2/5 |

ABC's strong Sphere result does not transfer automatically to the tilted
valley. A lower median cost is also different from meeting the success
threshold. These distinctions are why several objectives and seeds matter.

## Why other examples are not inserted into this table

The local CMA-ES is unbounded; restricting it would require a documented
constraint/repair variant. NSGA-II returns vector objectives, GP evolves trees,
and the island example uses binary strings. Treating their scores as if they
were this same scalar box-bounded task would not be a fair comparison.

To add another bounded optimizer, wrap the same objective, keep the same domain,
count every call, preserve any partially completed discoveries, and document
any constraint policy. Multiobjective experiments need different metrics,
including front quality and coverage, rather than an arbitrary scalar winner.

Useful next experiments vary dimension, rotation, bounds, or noise while
keeping the comparison contract explicit. Do not tune exclusively on these
three tasks and then call them an independent performance test.

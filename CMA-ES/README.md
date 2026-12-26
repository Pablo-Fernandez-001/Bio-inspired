# CMA-ES: Learn the Shape of a Numerical Search

**Mathematical development:** [Derivations, worked calculations, and assumptions](MATHEMATICS.md). Read alongside this guide for the origin of each objective and search rule, its connection to the implementation, and its application limits. Prerequisites: [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

**Origin: supplemental material; not in the course syllabus.**
[Back to the project guide](../README.md)

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B CMA-ES/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## Run and scope

```powershell
python -m pip install -r CMA-ES/requirements.txt
python CMA-ES/main.py
python -B -m unittest discover -s CMA-ES -v
```

[main.py](main.py) implements positive-weight, full-covariance CMA-ES.
[requirements.txt](requirements.txt) pins NumPy 2.4.2, the checked version.
NumPy handles arrays and eigendecomposition; it does not implement the search
for us. [test_cma.py](test_cma.py) verifies convergence, covariance, repeatability,
evaluation accounting, and input validation.

This is an unconstrained educational implementation. It does not include active
negative covariance weights, restarts, bounds repair, or production stopping rules.

## The example: a tilted valley

For two coordinates x and y, rotate into new axes:

```text
u = (x+y)/sqrt(2)
v = (x-y)/sqrt(2)
f(x,y) = u^2 + 100*v^2
```

The global minimum is zero at `[0,0]`. Moving along x=y changes the gentle
direction; moving across it is penalized 100 times more. At `[1,1]` the cost
is 2, while `[1,-1]` gives 200. A useful search must coordinate changes in x
and y. The default initial mean is `[3,3]`, giving cost 18, and initial sigma is 1.

## What state is learned

| Code name | Symbol | Role |
| --- | --- | --- |
| `mean` | m | Center of the sampling distribution |
| `sigma` | sigma | Overall step scale |
| `covariance` | C | Relative search shape and coordinate correlations |
| `path_sigma` | p_sigma | Accumulated whitened progress used for step-size control |
| `path_c` | p_c | Accumulated successful directions used for shape adaptation |
| `weights` | w_i | Positive recombination weights of ranked parents |

The actual sampling covariance is `sigma^2*C`; C alone is not the complete
distribution. C initially equals the identity, so initial directions are isotropic.

## 1. Sample candidates and rank them

For dimension n, the local implementation uses:

```text
lambda = 4 + floor(3*ln(n))
mu = floor(lambda/2)
w_i = [ln(mu+0.5)-ln(i)] / sum_(k=1..mu)[ln(mu+0.5)-ln(k)]
mu_eff = 1 / sum_i w_i^2
```

`lambda` is offspring count, not an eigenvalue in these equations; `mu` is the
number selected. Rank 1 gets the largest weight. With n=2, lambda=6 and mu=3.
If all parent weights were equal, mu_eff would be mu; unequal weights reduce it.

Decompose `C = B*diag(d_j^2)*B^T`, then sample:

```text
z_k ~ Normal(0,I)
y_k = B*diag(d_j)*z_k
x_k = m + sigma*y_k
```

Evaluate every x, rank increasing objective cost, and select the best mu.
The normalized mean step and updated center are:

```text
y_w = sum_i w_i*y_selected_i
m_next = m + sigma*y_w
```

Unlike a bit mutation, this moves a whole numerical vector. Ranking uses
objective order, not probabilities proportional to raw costs.

## 2. Adapt the global scale using a whitened path

The inverse square root `C^(-1/2)` removes the current covariance shape from
the successful step. The scale path and sigma update are:

```text
p_sigma_next = (1-cs)*p_sigma + sqrt(cs*(2-cs)*mu_eff)*C^(-1/2)*y_w
sigma_next = sigma * exp((cs/damping)*(norm(p_sigma_next)/chi_n - 1))
chi_n ~= sqrt(n)*(1-1/(4*n)+1/(21*n^2))
```

`chi_n` approximates the expected length of an n-dimensional standard normal
vector. A path longer than that reference grows sigma; a shorter path shrinks
it. For illustration, path/reference ratio 1.5 and cs/damping 0.2 multiply
sigma by `exp(0.1)`, about 1.105.

The code uses the covariance from the sampling generation to whiten the step,
before adapting C. Update order matters.

## 3. Adapt the covariance shape

A gate limits the covariance path contribution when scale-path length is unusually
large. For generation t starting at zero:

```text
h = I(norm(p_sigma_next) / sqrt(1-(1-cs)^(2*(t+1))) / chi_n < 1.4+2/(n+1))
p_c_next = (1-cc)*p_c + h*sqrt(cc*(2-cc)*mu_eff)*y_w
R1 = p_c_next*p_c_next^T + (1-h)*cc*(2-cc)*C
Rmu = sum_i w_i*y_selected_i*y_selected_i^T
C_next = (1-c1-cmu)*C + c1*R1 + cmu*Rmu
```

`a*a^T` is an outer product, creating a matrix from a vector. R1 remembers
success over several generations; Rmu uses the current successful sample
directions. The `(1-h)` term compensates when the gate suppresses a new path
contribution. Positive off-diagonal C entries in the demo indicate correlated
x/y steps, consistent with its x=y valley.

## All adaptation coefficients used in the code

These depend on n and mu_eff, not on manually fitted objective derivatives:

```text
cc = (4+mu_eff/n) / (n+4+2*mu_eff/n)
cs = (mu_eff+2) / (n+mu_eff+5)
c1 = 2 / ((n+1.3)^2+mu_eff)
cmu = min(1-c1, 2*(mu_eff-2+1/mu_eff) / ((n+2)^2+mu_eff))
damping = 1 + 2*max(0, sqrt((mu_eff-1)/(n+1))-1) + cs
```

cc and cs control path memory; c1 and cmu control covariance learning;
damping moderates scale changes. The explicit names in [main.py](main.py)
connect these formulas to the updates. This is the positive-recombination
variant; a reference implementation with active updates can differ.

## Numerical safeguards and limitations

Before sampling, symmetrize C and use a symmetric eigensolver. Eigenvalues are
floored at `1e-30` to avoid invalid square roots/inverses from roundoff. The
reconstructed matrix is used consistently for sampling and updates. Nonfinite
objective values are rejected. A nonpositive/nonfinite sigma or nonfinite C
raises an error rather than returning a silently broken state.

This does not replace input scaling, condition-based stopping, restart policies,
or a numerical analysis of difficult high-dimensional problems. Recomputing
eigenvectors every generation favors readability over runtime; decomposition
has cubic scaling in dimension. Candidates are not clipped to a bounded box.

## Parameters and return values

`run(objective, initial_mean, sigma=1, generations=150, seed=7)` expects a
deterministic scalar minimization objective. The initial mean must be a finite,
nonempty one-dimensional vector. NumPy's local generator supplies samples.

The returned dictionary includes `best_position`, `best_value`, `mean`,
`covariance`, `sigma`, `history`, `evaluations`, and `offspring_count`. Best
memory records evaluated points, not an assumed score for the updated mean.
The initial mean is evaluated once; each generation evaluates lambda samples:
`evaluations = 1 + lambda*generations`, or 901 in the default demo.

`history` includes the initial best followed by one archived best per generation.
It is nonincreasing; sigma, mean cost, and covariance entries need not be.
The checked run ended near `[2.28e-12,2.22e-12]` with cost `1.04e-23`. These
are one run's floating-point values, not a convergence guarantee.

## Applications and reading route

Use this to study numerical design or simulation parameters whose interactions
matter and whose objective gradients are unavailable. Specify coordinate scales,
initial mean, and a realistic evaluation budget. Compare against simpler
methods and multiple seeds. Expensive evaluations can dominate search cost.

Read sampling, ranking, recombination, the whitened path, covariance path, then
the covariance and sigma updates. First run a sphere objective `float(x @ x)`;
then restore the tilted valley and inspect the learned correlation.

The [Hansen tutorial](https://arxiv.org/abs/1604.00772) develops the equations.
The author's [minimal reference implementation](https://cma-es.github.io/epydoc-purecma/purecma-pysrc.html)
provides another code-reading perspective. The local implementation is for
teaching; it makes no claim to replace the maintained pycma package.

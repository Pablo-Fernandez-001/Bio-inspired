# Mathematics of fair optimization comparisons

Read the [README](README.md) for the actual results, commands, and selected
problems. The experiment compares bounded ABC with uniform random search; it
does not rank every algorithm in the repository. See also
[shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

## 1. Define the random quantity being compared

An optimizer's outcome depends on its random stream and evaluation budget.
For algorithm $A$, seed $s$, and budget $B$, define simple regret

$$r_{A,s}(B)=\min_{1\leq b\leq B}f(x_{A,s,b})-f^*.$$

The three benchmark minima are known to be $f^*=0$, so recorded best costs
equal regret in this experiment. For an unknown optimum, best observed cost
can be reported but is not known regret. A negative benchmark regret would
signal numerical effects or a wrong optimum assumption rather than superior
performance beyond a mathematical lower bound.

`BudgetedObjective` records every call before returning to the optimizer,
including discoveries made in a partially completed cycle. Thus histories
$b_e=\min(b_{e-1},f(x_e))$ are comparable at the same evaluation index $e$.
An exception prevents the $(B+1)$-st objective call. The budget is exactly
1000 calls per method/seed/problem, not 1000 generations.

## 2. Derive why the baseline gets stronger with more samples

Let $R_\epsilon=\{x:f(x)-f^*<\epsilon\}$ and let $q$ be its probability
under uniform sampling over the shared box. For independent samples,

$$\Pr(r(B)\geq\epsilon)=(1-q)^B,\qquad
\Pr(r(B)<\epsilon)=1-(1-q)^B.$$

If $q=.001,B=1000$, success probability is approximately .6323, despite no
adaptive learning. This is why an adaptive optimizer should be compared with
a meaningful random baseline at the same budget rather than with one initial
random point.

More generally, if $F(z)=\Pr(f(X)\leq z)$, the minimum of $B$ iid costs has
CDF $1-(1-F(z))^B$. This derivation applies to iid random search, not directly
to ABC's dependent, adaptively proposed candidates.

For Sphere $f(x)=\|x\|^2$ in two dimensions, a sufficiently small success
region is a disk of radius $\sqrt\epsilon$, area $\pi\epsilon$. Inside
$[-a,a]^2$, $q=\pi\epsilon/(4a^2)$ when that disk fits entirely in the box.
With $a=5.12,\epsilon=10^{-6}$, $q\approx2.9961\times10^{-8}$ and 1000 iid
samples succeed with probability about $2.9960\times10^{-5}$. A tight tolerance
can therefore be unlikely for random search even on a smooth objective.

## 3. Landscape mathematics and representation compatibility

Sphere is $\sum_jx_j^2$ with Hessian $2I$, condition number one.
The rotated ellipsoid is $((x+y)/\sqrt2)^2+100((x-y)/\sqrt2)^2$, whose
Hessian has eigenvalues two and 200, condition number 100. Rastrigin adds
periodic wells to quadratic growth; its nonnegative terms establish minimum
zero. See the [CMA-ES derivation](../CMA-ES/MATHEMATICS.md) and
[ABC derivation](../Artificial-Bee-Colony/MATHEMATICS.md) for those calculations.

Both compared methods evaluate the same scalar objective in the same bounded
two-dimensional domain. Comparing unbounded CMA-ES directly would change the
feasible search distribution. NSGA-II returns vectors of costs, islands evolve
binary strings, and GP evolves trees. Equal evaluation counts alone cannot
repair those incompatible problem definitions.

## 4. Derive the reported descriptive statistics

For five sorted seeded outcomes $z_{(1)}\leq\cdots\leq z_{(5)}$, the median is
$z_{(3)}$. Python's inclusive quartile convention uses index
$h=(n-1)p$ in zero-based sorted data and linearly interpolates between adjacent
indices. At $n=5$, $p=.25,.75$ give $Q_1=z_{(2)},Q_3=z_{(4)}$, so
$\operatorname{IQR}=z_{(4)}-z_{(2)}$.

For outcomes $(.01,.02,.03,.10,.50)$, median is .03 and IQR is .08.
The mean is .132, which is more affected by the largest observation. Neither
statistic alone describes the whole distribution. IQR is a spread of observed
outcomes, not a confidence interval around the median.

Success count is $K=\sum_{s=1}^5\mathbf1[r_s(B)<10^{-6}]$ and empirical rate
$\hat p=K/5$. Under independent identically distributed runs with true success
probability $p$, $K\sim\operatorname{Binomial}(5,p)$ and
$\operatorname{Var}(\hat p)=p(1-p)/5$. Five successes out of five do not prove
$p=1$; for example, if $p=.5$, all five succeed with probability $1/32$.
Fixed pseudorandom seeds define reproducible observations, not a formal proof
that trials are statistically independent draws from every possible execution.

## 5. Paired comparisons, timing, and conclusions

Both methods use the listed seeds $(0,1,7,42,99)$. This records matching seed
labels, but does not guarantee matched random candidates: algorithms consume
random draws differently. A paired difference $d_s=r_{A,s}-r_{B,s}$ can be
reported for defined paired trials; interpreting a variance reduction from
common random numbers requires genuinely shared experimental randomness.

An evaluation budget measures objective information, not wall-clock time.
One call may be a few arithmetic operations here or an expensive simulation
elsewhere. Runtime comparisons must additionally control hardware, library
versions, implementation overhead, and measurement procedure. No speed claim
is made by this experiment.

Three toy functions and five seeds support only the stated descriptive results.
They do not establish general superiority, statistical significance, or behavior
on higher dimensions. Tuning hyperparameters using these same outcomes also
changes the experiment: subsequent unbiased evaluation needs fresh problems or
held-out trials. A meaningful application comparison fixes the actual task,
domain, noise model, failure handling, evaluation budget, and success criterion
before examining results.

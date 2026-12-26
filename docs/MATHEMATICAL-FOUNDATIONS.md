# Mathematical foundations and reading map

These notes supply the shared mathematics behind the folder guides. Each folder's
`MATHEMATICS.md` develops its own objective, operators, worked calculations,
assumptions, and applications. Read that file alongside `README.md` and `main.py`.
All derivations below are explanatory calculations; a search rule proposed by an
algorithm designer is labeled as a design choice rather than a physical law.

## 1. A problem comes before an algorithm

A scalar minimization problem is

$$x^*\in\operatorname*{argmin}_{x\in\Omega}f(x).$$

Here $x$ is a candidate, $\Omega$ is the feasible set, and $f$ is the objective.
`argmin` returns positions; `min` returns a value. A maximization score $s$ can
be converted to a minimization objective $f=-s$, which preserves the ordering
in reverse. A chromosome, a vector, a tree, and a neural graph are different
representations of $x$; an operator valid for one need not be valid for another.

Constraints may be explicit, $g_i(x)\leq0$, $h_j(x)=0$, or encoded in the
representation. Keeping twelve tokens while mutating an RPS strategy enforces an
equality constraint by construction. Clipping a numerical coordinate enforces a
box constraint. A penalty $f(x)+\rho\max(0,g(x))^2$ instead changes the objective:
finite $\rho$ does not in general guarantee a feasible minimizer.

The model must define units. Adding ticket dollars to waiting minutes means
implicitly choosing a conversion factor. The dimensionally explicit expression
is $J=C+\lambda W$, where $\lambda$ has units of currency/minute. Changing it
changes the problem, even if the optimization algorithm stays the same.

## 2. Sums, vectors, matrices, and distances

For $x,y\in\mathbb R^d$, $x^Ty=\sum_jx_jy_j$ and
$\|x\|_2=\sqrt{\sum_jx_j^2}$. For a binary string,
$d_H(x,y)=\sum_j\mathbf1[x_j\ne y_j]$. The indicator $\mathbf1[A]$ is one when
$A$ is true and zero otherwise. Hamming distance counts positions, not geometric
distance between image coordinates. Flattening an image does not give its
optimizer any awareness of neighboring pixels unless that is modeled explicitly.

A covariance matrix describes joint variation:

$$C=\mathbb E[(X-\mathbb E X)(X-\mathbb E X)^T].$$

Its diagonal gives variances; off-diagonal entries describe linear dependence.
For $Y=AX+b$, expansion and linearity give
$\mathbb E Y=A\mathbb E X+b$ and $\operatorname{Cov}(Y)=A C A^T$.
This identity explains CMA-ES sampling and the role of coordinate rotations.

## 3. What random operators mean

If $U\sim U[0,1)$, then $\Pr(U<p)=p$ for $0\leq p\leq1$. Thus
`rng.random() < p` implements a Bernoulli event; $p=0$ never triggers.
For independent bit mutations $M_j\sim\operatorname{Bernoulli}(p)$,

$$K=\sum_{j=1}^d M_j\sim\operatorname{Binomial}(d,p),\quad
\mathbb E K=dp,\quad\operatorname{Var}K=dp(1-p),\quad
\Pr(K=0)=(1-p)^d.$$

The expectation follows from linearity, not from a guarantee that exactly $dp$
positions change. The variance and binomial probability require independence.
Choosing exactly one coordinate uniformly is a different operator: then $K=1$.

Positive weights $w_i$ define probabilities $p_i=w_i/\sum_kw_k$. Multiplying
every weight by the same positive $a$ cancels from the ratio. Repeated selection
with replacement yields multinomial counts: for $n$ draws, $\mathbb E N_i=np_i$,
$\operatorname{Var}N_i=np_i(1-p_i)$, and
$\operatorname{Cov}(N_i,N_j)=-np_ip_j$ for $i\ne j$.

For a uniform coordinate $X\sim U[a,b]$, integration gives
$\mathbb E X=(a+b)/2$ and $\operatorname{Var}X=(b-a)^2/12$.
Uniform initialization chooses a distribution over feasible solutions; it is
not an assertion that good solutions are distributed uniformly.

## 4. Selection, proposals, and retained solutions

Write one generation as $P_{t+1}=R(P_t,V(S(P_t)))$: $S$ chooses parents, $V$
creates proposals, and $R$ decides survivors. This is a bookkeeping abstraction,
not a universal implementation order. ABC updates sources immediately, whereas
NSGA-II constructs a whole offspring set before survival selection.

An archive for minimization follows
$b_{t+1}=\min(b_t,\min_{x\text{ newly evaluated}}f(x))$. Therefore
$b_{t+1}\leq b_t$ by definition. This proves only that the recorded best cannot
worsen. It does not prove that the population improves, remains diverse, reaches
an optimum, or retains the archived individual as a parent. Elitism reinserts or
retains individuals; an external archive merely records them.

A useful limiting argument has explicit assumptions. If each generation has
$k$ independent uniform restarts in a **finite** search space of size $M$, the
probability of never drawing a particular optimum after $T$ generations is
$(1-1/M)^{kT}$. It approaches zero as $T\to\infty$, but may remain enormous at a
practical budget. With continuous uniform sampling, a single exact point has
probability zero; discuss an $\epsilon$-quality region of positive volume instead.

## 5. Loss functions and derivatives

For observations $(x_i,y_i)$ and predictions $\hat y_i=h_\theta(x_i)$, squared
error is $L(\theta)=n^{-1}\sum_i(\hat y_i-y_i)^2$. Its derivative is

$$\nabla_\theta L=\frac2n\sum_i(\hat y_i-y_i)\nabla_\theta h_\theta(x_i).$$

This follows from the chain rule. Gradient training uses this derivative;
ABC, GP, and evolutionary evaluation can use the same loss without computing it.
If errors are independent Gaussian with constant variance $\sigma^2$, the negative
log-likelihood is $\text{constant}+\sum_i(\hat y_i-y_i)^2/(2\sigma^2)$.
That assumption gives a statistical reason for least squares. It does not make
squared error the correct objective for every dataset.

For categorical labels and predicted class probabilities $p_{ik}$, independence
gives likelihood $\prod_{i,k}p_{ik}^{y_{ik}}$ for one-hot $y$. Taking the negative
logarithm and dividing by $n$ gives cross-entropy
$L=-n^{-1}\sum_{i,k}y_{ik}\log p_{ik}$. The ANN guide derives its gradients.

## 6. Numerical arithmetic and experimental evidence

Real-number identities do not imply exact floating-point identities.
`1 - cos(t)` loses relative accuracy near zero; division needs a nonzero
denominator; covariance sampling needs nonnegative eigenvalues. A tolerance
must be interpreted in the units and scale of the quantity being tested.
Clipping and protected division are numerical/modeling choices that can change
the mathematical landscape.

Separate three claims: a derivation proves a statement under assumptions; an
implementation implements particular rules; an experiment observes those rules
on specific inputs and seeds. One good seeded run is not a convergence theorem.
Equal generations are rarely equal work: compare objective calls, domains,
representations, stopping rules, and multiple seeds. See the benchmark guide for
the exact statistics used here.

## 7. Study route and detailed derivations

| Topic | Derivation guide |
| --- | --- |
| Flights, selection, crossover | [Genetic Algorithms](../Genetic-Algorithms/MATHEMATICS.md) |
| Nutrient ratios and difference vectors | [Differential Evolution](../Differential-Evolution/MATHEMATICS.md) |
| Neural forward/backward propagation | [Artificial Neural Networks](../Artifitial-Neural-Networks/MATHEMATICS.md) |
| All four immune families | [Artificial immune systems](../Clonal-Selection-Algorithm/MATHEMATICS.md) |
| Position/velocity dynamics | [Particle Swarm Optimization](../Particle-Swarm-Optimization/MATHEMATICS.md) |
| Constructive routes, probabilities, and pheromone | [Ant Colony Optimization](../Ant-Colony-Optimization/MATHEMATICS.md) |
| Evolving network topology | [NEAT](../NEAT/MATHEMATICS.md) |
| Local proposals and recruitment | [Artificial Bee Colony](../Artificial-Bee-Colony/MATHEMATICS.md) |
| Pareto optimality and diversity | [NSGA-II](../NSGA-II/MATHEMATICS.md) |
| Gaussian search adaptation | [CMA-ES](../CMA-ES/MATHEMATICS.md) |
| Expressions and symbolic regression | [Genetic Programming](../Genetic-Programming/MATHEMATICS.md) |
| Isolated evolution and migration | [Island Model](../Island-Model/MATHEMATICS.md) |
| Expected duels and reproduction | [Colosseum Model](../Colosseum-Model/MATHEMATICS.md) |
| Budgets and statistical interpretation | [Optimization Benchmarks](../Optimization-Benchmarks/MATHEMATICS.md) |

The Ant Colony guide covers both reviewed course graphs, their explicit
continuation rules, and independently enumerated reference optima. Original
notebooks remain available for comparison with the corrected Python examples.

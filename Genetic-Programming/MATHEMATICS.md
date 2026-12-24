# Mathematics of expression-tree evolution

Use the [README](README.md) for the complete example and
[shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md) for regression loss.
The algorithm family is described in
[A Field Guide to Genetic Programming](https://digitalcommons.morris.umn.edu/cs_facpubs/1/).
The particular grammar, safeguards, and operator rates below belong to this
repository's symbolic-regression example.

## 1. A tree is a function defined recursively

The grammar is $T::=x\mid c\mid(T+T)\mid(T-T)\mid(TT)\mid\operatorname{pdiv}(T,T)$,
where constants are drawn from $\{-2,-1,0,1,2\}$. A terminal returns $x$ or
$c$; an operator recursively evaluates its two children, combines their values,
then clips the result to $[-10^6,10^6]$. This defines the semantics of every
generated tree. The genotype is nested immutable tuples, not executable Python.

Protected division is

$$\operatorname{pdiv}(a,b)=\begin{cases}a/b,&|b|>10^{-8},\\1,&|b|\leq10^{-8}.
\end{cases}$$

It avoids undefined divisions, but changes the mathematical function. For
example, `pdiv(x,x)` is one everywhere under this rule, including at zero,
where ordinary $x/x$ is undefined. Rewriting expressions using ordinary algebra
is valid only where protection and clipping do not alter the operations.
There is a discontinuity at the protection threshold for general numerators.

## 2. Regression loss and the statistical assumption behind it

Training data are nine inputs $x=-2,-1.5,\ldots,2$ with $y=x^2+x+1$.
For tree $T$, let its interpreted value be $h_T(x)$ and define

$$\operatorname{MSE}(T)=\frac19\sum_{i=1}^9(h_T(x_i)-y_i)^2.$$

If observations followed $y_i=h_T(x_i)+\epsilon_i$ with independent
$\epsilon_i\sim\mathcal N(0,\sigma^2)$, minimizing MSE would maximize
likelihood at fixed variance. Here the data are deterministic, so squared
error is a chosen approximation criterion rather than a verified noise model.
The target formula generates observations; the search grammar receives neither
its coefficients as fitted labels nor its correct tree structure.

The constant tree one gives errors $(-x_i^2-x_i)^2$. Their sum is 59.25,
so MSE is $79/12\approx6.583333$. The expression
$x-(-1-(x x))$ equals $x^2+x+1$ on these inputs and gives zero MSE.
It has three operator nodes and four terminal nodes: seven total.

## 3. Derive the effect of parsimony pressure

The actual minimized score is

$$J(T)=\operatorname{MSE}(T)+\lambda |T|,\qquad\lambda=.001.$$

$|T|$ is node count, obtained recursively as one for a terminal and
$1+|T_L|+|T_R|$ for a binary operator. The seven-node exact expression has
$J=.007$; a ten-node exact equivalent has $J=.010$ and ranks worse.
If a bigger tree adds $\Delta n$ nodes and reduces MSE by $\Delta E$, it is
preferred exactly when $\Delta E>\lambda\Delta n$. Thus parsimony is an explicit
accuracy/size exchange rate, not a guarantee of selecting a smallest exact
formula. Its scale depends on target units: multiplying all targets and
predictions by $a$ multiplies MSE by $a^2$, requiring a corresponding penalty
rescaling to preserve the same preference.

## 4. Subtree operations and depth constraints

Depth is zero for a terminal, otherwise $1+\max(d_L,d_R)$. A full binary tree
of depth $H$ has at most $2^{H+1}-1$ nodes; at $H=5$, at most 63. This bounds
evaluation cost and restricts expressible complexity.

Crossover chooses a uniformly random node path in each parent and replaces
the first parent's chosen subtree by the second's. Uniformity is over nodes,
not depths or distinct algebraic functions. If the resulting depth exceeds
$H$, this implementation returns the first parent unchanged. Rejection makes
realized crossover changes less frequent than the attempted .8 rate.

Mutation chooses a location at path length $d$ and generates a replacement
subtree with maximum depth $H-d$. Every existing unaffected path was already
legal; every new path has length at most $d+(H-d)=H$. This proves the depth
bound is preserved. A fresh subtree stops immediately with probability .25
when depth remains, otherwise branches into a random binary operator; at the
depth limit it must stop. This defines a biased distribution over possible
trees, not uniform sampling over all formulas.

The child crosses with probability .8 and independently mutates with probability
.25. Hence it attempts both with probability .2 and neither with probability
.15. An attempted operation may return an unchanged or equivalent expression.

## 5. Selection, computation, and appropriate applications

Three-way tournaments prefer lower penalized score; two elites survive each
generation. With deterministic evaluation, best penalized score cannot worsen,
although best raw MSE among the selected winners need not obey the same ordering
when tree sizes differ. The run evaluates $N(G+1)=8100$ training-tree scores at
defaults. Each score visits nine observations, and each interpretation costs
$O(|T|)$, so the core work is $O(N(G+1)9|T|)$ for bounded-size trees.

The six held-out inputs are evaluated only after selection ends. Zero error on
those points does not itself prove a function identity on the entire real line.
For the printed seven-node expression, symbolic expansion separately proves the
identity where the interpreter behaves like ordinary polynomial arithmetic.
Outside the studied range, clipping can invalidate that identity.

Applications include discovering interpretable empirical formulas or compact
controllers. The grammar determines what can be found; dimensional consistency,
noise, extrapolation, protected operators, and expression complexity all require
explicit choices. Finding a formula that fits observations does not establish
that it is a causal scientific law.

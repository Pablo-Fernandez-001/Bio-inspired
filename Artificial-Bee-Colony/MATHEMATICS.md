# Mathematics of Artificial Bee Colony

The [README](README.md) covers the executable examples and parameters. This
guide derives the proposals, selection probabilities, benchmark landscape, and
evaluation accounting implemented in `main.py`. Probability prerequisites are
in the [shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

## 1. Food sources represent bounded decision vectors

A source is a vector $x_i\in\prod_{j=1}^d[l_j,u_j]$, its cached cost $f_i$,
and failed-attempt count $t_i$. It is not a bee coordinate in a simulated hive.
Initialize $x_{ij}=l_j+(u_j-l_j)U_{ij}$ with independent uniform $U$.
The biological metaphor divides search effort into local proposals, recruitment,
and abandonment. The mathematical rules are algorithm designs, not derived
equations of bee physiology. See [Karaboga's report](https://abc.erciyes.edu.tr/pub/tr06_2005.pdf)
and the [author's pseudocode](https://abc.erciyes.edu.tr/pub/PsuedoCode.pdf).

## 2. Derive the local proposal's direction and scale

Choose another source $k\ne i$, one coordinate $j$, and $\phi\sim U[-1,1]$.
The unmodified coordinates remain fixed; propose

$$v_{ij}=x_{ij}+\phi(x_{ij}-x_{kj}).$$

Conditioning on the chosen pair and coordinate gives
$\mathbb E[v_{ij}-x_{ij}]=0$ and
$\operatorname{Var}(v_{ij}-x_{ij})=(x_{ij}-x_{kj})^2/3$, since
$\mathbb E\phi=0$ and $\mathbb E\phi^2=1/3$. Thus separation supplies step
scale. Coincident sources produce zero change in that coordinate; neither
recruitment nor repeated selection alone repairs lost spatial diversity.

For $x_i=(2,1),x_k=(.5,3),j=0,\phi=-.4$, the proposal is $(1.4,1)$.
On Sphere its cost falls from five to $2.96$, so `improve()` accepts it and
resets trials. At $\phi=.4$ it becomes $(2.6,1)$ with cost $7.76$, is rejected,
and trials increases. This is greedy selection following a symmetric proposal,
not a proposal guaranteed to point downhill.

The coordinate is clipped to its bounds before evaluation. Clipping collapses
out-of-bounds values onto an endpoint, creating probability mass there and
invalidating the unbounded conditional-mean calculation near a boundary.
Exactly one coordinate is selected for modification; the change can still be
zero. This differs from independent per-coordinate mutation.

## 3. Positive recruitment weights from minimization costs

The implemented transform is

$$w(f)=\begin{cases}(1+f)^{-1},&f\geq0,\\1+|f|,&f<0,\end{cases}
\qquad p_i=\frac{w(f_i)}{\sum_kw(f_k)}.$$

Both branches are positive and decrease as cost increases; both meet at one
when $f=0$. Negative values therefore remain usable as costs. This is a
particular monotone transform, not the only possible selection model.
For costs $(0,1,3)$, weights $(1,.5,.25)$ normalize to
$(4/7,2/7,1/7)$. Among seven onlooker draws the expected visit counts are
$(4,2,1)$, not guaranteed counts. Drawing with replacement can skip a source
or revisit it repeatedly.

The code divides weights by their maximum before summing. This leaves $p_i$
unchanged algebraically and reduces overflow risk. Greedy acceptance depends
only on cost ordering, but recruitment also depends on magnitudes: adding a
constant to all costs can change $p_i$ even when all pairwise rankings stay the
same. Hence ABC as implemented is not invariant to every monotone cost transform.

## 4. Phase order, scouts, and the archive

Each cycle gives every source one employed attempt, then makes $N$ onlooker
attempts using probabilities frozen at that phase's start. Positions update
immediately, so a later proposal can use earlier improvements. Trials count
failed attempts, including equal-cost proposals, rather than elapsed cycles.

If $\max_i t_i\geq L$, the single most stagnant source is replaced uniformly.
At most one scout replacement occurs per cycle. This restores exploration but
can discard a currently good source, so best-so-far is copied before replacement
and compared with the new scout afterwards. The external archive guarantees a
nonincreasing reported cost, not a nonincreasing best among current sources.

Initialization costs $N$ calls, the two search phases $2N$ per cycle, and each
scout one extra. For $G$ cycles and $R$ scout resets,

$$E=N+2NG+R,\qquad0\leq R\leq G.$$

This is exact for a completed run in this implementation. An experiment stopped
midcycle must count actual calls rather than apply the completed-cycle formula.

## 5. Rastrigin: why zero is the global minimum

The demo minimizes

$$f(x)=\sum_{j=1}^d[x_j^2+10(1-\cos(2\pi x_j))].$$

Each square is nonnegative and $\cos(\cdot)\leq1$, so every summand is
nonnegative. At the origin every summand is zero. Since a nonzero coordinate
has positive square, the origin is the unique global minimizer in real arithmetic.
The oscillating term creates many local wells. Its derivatives are

$$\frac{\partial f}{\partial x_j}=2x_j+20\pi\sin(2\pi x_j),\quad
\frac{\partial^2 f}{\partial x_j^2}=2+40\pi^2\cos(2\pi x_j).$$

Curvature changes sign, so the objective is not globally convex. ABC does not
use these derivatives; they explain the benchmark's landscape. Near zero,
$1-\cos(2\pi x)\approx2\pi^2x^2$, so a summand is approximately
$(1+20\pi^2)x^2$. Floating-point cosine can round to exactly one for extremely
small arguments, so near-zero reported digits should not be interpreted as
exact real-number precision.

## 6. Parameter fitting as an actual application

For observations $(t_r,y_r)$ and model $\hat y_r=at_r+b$, a source can be
$x=(a,b)$ and its cost
$f(a,b)=n^{-1}\sum_r(at_r+b-y_r)^2$. ABC searches this cost unchanged.
Derivatives, if desired for comparison, are
$\partial f/\partial a=2n^{-1}\sum_rt_r(at_r+b-y_r)$ and
$\partial f/\partial b=2n^{-1}\sum_r(at_r+b-y_r)$.
Setting both to zero gives the ordinary least-squares normal equations.

When $y_r=2t_r+1$ with at least two distinct inputs, $(a,b)=(2,1)$ achieves
zero error and is identifiable. This simple model has direct linear-algebra
solutions; ABC is educational here. Its practical motivation is stronger for
bounded, nonlinear, simulator-based costs without convenient derivatives.
Bounds, noise, evaluation expense, and multiple-seed outcomes determine whether
the method is suitable for a particular application.

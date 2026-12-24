# Mathematics of Pareto optimization and NSGA-II

Read the [README](README.md) for commands and the
[shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md) for basic notation.
The nondominated sorting and elitist survival follow
[Deb and colleagues' NSGA-II](https://doi.org/10.1109/4235.996017).
Arithmetic crossover and Gaussian mutation are this example's chosen operators,
rather than the paper's SBX and polynomial mutation configuration.

## 1. Why two objectives need a partial order

Minimize $F(x)=(f_1(x),f_2(x))$. Point $a$ dominates $b$, written $a\prec b$,
when $f_k(a)\leq f_k(b)$ for every $k$ and strict inequality holds for at least
one. Equal vectors do not dominate each other. Incomparable vectors each improve
one objective while worsening another. There is no scalar "best" without an
additional preference model, such as a chosen weighted sum or constraints.

The first front contains points dominated by none of the candidates. Remove it
and repeat to get the second front, and so forth. This is a rank relative to the
evaluated set: a point can be nondominated in the population while still being
dominated by an unevaluated feasible point.

## 2. Derive the exact Pareto set for this example

For $(x,y)\in[0,2]\times[-2,2]$, the objectives are

$$f_1=x^2+y^2,\qquad f_2=(x-2)^2+y^2.$$

If $y\ne0$, replacing it with zero lowers both objectives by $y^2>0$.
Therefore every Pareto point must have $y=0$. Along that line, $x^2$ increases
as $x$ moves from zero to two, whereas $(x-2)^2$ decreases. Distinct points
there cannot dominate each other. Hence the exact decision-space Pareto set is
$\{(x,0):0\leq x\leq2\}$, and its objective-space front satisfies

$$\sqrt{f_1}+\sqrt{f_2}=2,\qquad0\leq f_1,f_2\leq4.$$

For example, $(0,0),(1,0),(2,0)$ map to $(0,4),(1,1),(4,0)$.
All are valid tradeoffs. Position $(1,1)$ maps to $(2,2)$ and is dominated by
$(1,0)$ with $(1,1)$ objective values. Distinguish positions from objective
vectors even when the same numbers appear in both.

If one chose scalar preference $\alpha f_1+(1-\alpha)f_2$, differentiation
gives $y^*=0,x^*=2(1-\alpha)$ for $\alpha\in[0,1]$. Thus this particular
front is fully reachable by weights. Nonconvex fronts need not share that
property; NSGA-II does not require selecting one weight first.

## 3. Derive the sorting procedure and its cost

For each point $i$, store $n_i$, the number of candidates dominating it, and
$S_i$, the indices it dominates. Pairwise comparisons establish both. Start
with all $n_i=0$. Removing the current front decrements $n_j$ for $j\in S_i$
of each removed $i$; newly zero counts form the next front. A count becomes
zero exactly when all of its dominators have been removed.

There are $N(N-1)/2$ unordered pairs, each requiring up to $M$ objective
comparisons, giving $O(MN^2)$ work for this sorting implementation. This refers
to ranking overhead, not the expense of objective evaluation.

## 4. Crowding distance is a spacing heuristic

Within one front, sort by objective $m$. For an interior point $i$, accumulate

$$D_i=\sum_m\frac{f_m(i^+)-f_m(i^-)}{f_m^{\max}-f_m^{\min}}.$$

The numerator estimates the space around the point along that objective. The
denominator makes each contribution dimensionless, so an objective's units do
not alone determine crowding. Endpoints on a nonconstant axis receive infinity
to preserve extremes. A constant axis supplies no separation; this code skips
it to avoid division by zero and arbitrary endpoint protection on that axis.

For front vectors $(0,4),(1,1),(4,0)$, the middle point receives
$(4-0)/4+(4-0)/4=2$, and endpoints infinity. Infinity is a ranking sentinel,
not a measured geometric volume. Crowding is neither a probability nor a proof
that the final set is uniformly distributed over the front.

## 5. Selection, variation, and elitist survival

Binary tournaments prefer lower front rank, then greater crowding distance.
For each coordinate, the chosen arithmetic crossover uses
$z_j=\alpha_j a_j+(1-\alpha_j)b_j$ with $\alpha_j\sim U[0,1]$. Before
mutation it lies between the parent coordinate values and remains inside a
box containing both. Independently, each coordinate is perturbed with
probability $1/d$ by $\eta_j\sim\mathcal N(0,[.1(u_j-l_j)]^2)$, then clipped.
The expected number of mutation-selected coordinates is one; it is not exactly
one in every child. At $d=2$ the no-mutation probability is $1/4$.

Combine $N$ parents and $N$ children, compute fronts, retain complete fronts
until the next one does not fit, then fill the remaining slots by crowding.
This makes NSGA-II elitist in nondominated rank, while capacity can still force
some nondominated solutions to be discarded. It does not guarantee that every
previous tradeoff or every diversity measure improves monotonically.

## 6. What the diagnostics and applications mean

The reported history is $N^{-1}\sum_i y_i^2$, a problem-specific distance
diagnostic to the known Pareto line. It is zero for any population on that line,
even if all individuals collapse to one point. Therefore it measures proximity,
not spread across tradeoffs. A useful assessment must examine both convergence
and coverage. With $G$ generations, exactly $N(G+1)$ objective-vector calls are
made here; each call computes both objectives.

Applications include cost versus emissions or error versus model size, where
neither criterion has a universally agreed conversion rate. Define feasible
designs, objective directions and units before applying the method; then a
decision maker still selects among returned tradeoffs. This toy problem's known
front is a validation aid, not information used by survival selection.

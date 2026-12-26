# Mathematics of Particle Swarm Optimization

**Status:** `main.py` is a reviewed, executable time-allocation implementation.
Sections 1–5 develop general PSO theory; sections 6–8 analyze the original course
model and notebook. Section 9 maps the corrected code, historical memory, and
added feasibility repair to their equations. Return to the
[folder guide](README.md) or [shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

## 1. Decisions, state, and memory

Minimize $f(x)$ for $x\in\mathbb R^d$, possibly restricted to a box. Particle
$i$ holds position $x_i^t$, velocity $v_i^t$, and personal-best position
$p_i^t\in\arg\min_{0\leq s\leq t}f(x_i^s)$. A global-best topology uses
$g^t\in\arg\min_i f(p_i^t)$. A neighborhood topology instead chooses $g_i^t$
from only the particles connected to $i$. A neighborhood is a communication
rule; it need not mean nearby coordinates in decision space.

The candidate is $x$, the score is $f(x)$, and velocity is a proposed change in
candidate coordinates per iteration. Velocity is not a gradient. Memory stores
an observed position, rather than an average over positions.

## 2. Origin and meaning of the update

A common inertia-weight variant chooses, independently per coordinate,

$$v_{ij}^{t+1}=\omega v_{ij}^t
+c_1r_{1,ij}^t(p_{ij}^t-x_{ij}^t)
+c_2r_{2,ij}^t(g_j^t-x_{ij}^t),\qquad
x_{ij}^{t+1}=x_{ij}^t+v_{ij}^{t+1},$$

where $r_1,r_2\sim U[0,1]$. A signed displacement points toward its remembered
position: if $p_j<x_j$, the cognitive contribution is negative. Inertia preserves
some previous motion; $c_1$ weights personal evidence and $c_2$ weights shared
evidence. The random factors vary how strongly those attractions act. These are
designed dynamics inspired by social search, not a force law derived from the
objective or an estimate of $\nabla f$.

The [1995 Kennedy–Eberhart paper](https://staff.washington.edu/paymana/swarm/kennedy95-ijcnn.pdf)
introduces PSO. [Shi and Eberhart's 1998 modification](https://doi.org/10.1109/ICEC.1998.699146)
introduces inertia weighting; the explicit $\omega$
form above should not be attributed unchanged to that original paper. The local
script uses inertia .8, both attraction coefficients .5, and a global topology.

## 3. One complete scalar iteration

Take $f(x)=x^2$, $x=3,v=-.4,p=2,g=0$, and choose
$\omega=.7,c_1=c_2=1.5,r_1=.2,r_2=.8$. Then

$$v'=.7(-.4)+1.5(.2)(2-3)+1.5(.8)(0-3)
=-.28-.30-3.60=-4.18,$$

$$x'=3-4.18=-1.18,\qquad f(x')=1.3924.$$

Although it overshoots zero, its cost is below $f(p)=4$, so its personal best
becomes $-1.18$. If another particle already supplied $g=0$, global best remains
zero. The current position can overshoot or worsen; remembered best cost cannot
worsen under deterministic evaluations and correct comparisons.

At each iteration the implementation must decide when shared best is updated.
Synchronous evaluation moves everyone using an old shared state. Immediate
updates allow later particles to see improvements found earlier in the same
iteration. These define different stochastic algorithms.

## 4. A limited stability calculation

To understand attraction, freeze both memories at the same point $x^*$ and
replace the random sum $c_1r_1+c_2r_2$ by a constant $\phi$.
With $e_t=x_t-x^*$,

$$\begin{pmatrix}e_{t+1}\\v_{t+1}\end{pmatrix}
=\begin{pmatrix}1-\phi&\omega\\-\phi&\omega\end{pmatrix}
\begin{pmatrix}e_t\\v_t\end{pmatrix}.$$

The matrix has trace $1-\phi+\omega$ and determinant $\omega$. Its eigenvalues
solve $\lambda^2-(1-\phi+\omega)\lambda+\omega=0$. For real coefficients,
the strict second-order Schur conditions reduce to

$$|\omega|<1,\qquad \phi>0,\qquad \phi<2(1+\omega).$$

For example, $\omega=.7,\phi=1.5$ gives complex roots of magnitude
$\sqrt{.7}\approx.83666$, hence decaying oscillations in this frozen model.
Replacing random factors by their means suggests $\phi=(c_1+c_2)/2$, but this
does **not** prove stochastic mean-square stability, stability with changing
memories, or convergence to a global optimum. The calculation explains a local
dynamical mechanism under stated simplifications, rather than a parameter recipe
with a universal guarantee.

## 5. Bounds, scales, stopping, and applications

An update can leave its feasible box. Clipping gives
$x'_j=\min(u_j,\max(l_j,x_j+v'_j))$, but the velocity still needs a policy:
leave it unchanged, zero it, reflect it, or otherwise repair it. These choices
produce different behavior at a boundary. Velocity caps likewise change the
dynamics; an initial domain is not automatically a maintained constraint.

Coordinates with different units need meaningful scaling. Setting
$z_j=(x_j-l_j)/(u_j-l_j)$ maps a nondegenerate box to $[0,1]^d$; motion and velocity
must then be expressed in that coordinate system. A dimensionless coefficient
does not make meters and milliseconds interchangeable.

An initialization with $N$ evaluations followed by $G$ full moves costs
$N(G+1)$ evaluations if each new position is evaluated once and memories reuse
stored scores. Stop at a budget, a known benchmark tolerance, or an explicit
stagnation rule; a flat history alone does not certify optimality.
PSO is useful to study for bounded continuous controller or model calibration
when objective evaluations are available without gradients. It does not directly
represent flight-table indices, expression trees, or permutations; such domains
need deliberately different operators.

## 6. Derive the course notebook's time-allocation objective

The notebook stores six allocated times $x=(x_1,\ldots,x_6)$ and three desired
profiles, as the rows of

$$H=\begin{pmatrix}
3&2&1&2&4&2.5\\
1&4&0&2&4&1.5\\
1.5&2.5&1&2&3.5&1.5
\end{pmatrix}.$$

Its fitness assumes the same proposed six-part allocation is compared with all
three profiles. For task $j$ and profile $k$, credited time is
$\min(x_j,H_{kj})$: extra time beyond that profile's requirement adds no benefit.
The intended feasible region is $x_j\geq0$ and $\sum_jx_j\leq13$.
The notebook's actual `evaluate()` and `evaluate_simple()` implement the score
below for its original inputs. The reviewed `evaluate(position)` uses the same
benefit and over-budget penalty, but rejects negative or nonfinite coordinates:

$$F(x)=\begin{cases}
\displaystyle\frac1{39}\sum_{k=1}^3\sum_{j=1}^6\min(x_j,H_{kj}),
&\sum_jx_j\leq13,\\[3pt]
.01,&\sum_jx_j>13.
\end{cases}$$

This is a **maximization** score. The denominator is
$\sum_{k,j}H_{kj}=14.5+12.5+12=39$, the total requested time across profiles.
It normalizes credited time against requested time, not against the thirteen
allocated hours. The profiles are used as given; multiplying by three counts
benefit to three profiles, rather than claiming thirty-nine hours were allocated.
With $x=(1,1,1,1,1,1)$, the first and third profiles each receive six credited
units, the second five because its third requirement is zero. Therefore
$F=17/39\approx.435897$ and total allocated time is six.

The function does not reject negative coordinates, although negative time has
no scheduling meaning. Initialization samples in $[0,4)^6$ and rejects until
both generated position vectors have sums at most thirteen. Later updates do
not enforce nonnegativity or upper bounds. The .01 over-budget score is a
chosen flat penalty, not a projection into the feasible region. These facts
must be separated from the intended constrained mathematical problem.

## 7. Derive an attainable optimum for this particular allocation model

Let $b_j(x_j)=\sum_k\min(x_j,H_{kj})$. This is increasing and piecewise linear
for nonnegative $x_j$, with decreasing slope: each unsatisfied positive
requirement contributes slope one until its threshold. Consequently
$b_j'(x_j)=\#\{k:H_{kj}>x_j\}$ away from breakpoints, and $b_j$ is concave.
Maximizing the summed benefit under a common unit-time budget means filling
the highest marginal-benefit segments first.

The slope-three segments are task 1 up to one, task 2 up to two, task 4 up to
two, task 5 up to 3.5, and task 6 up to 1.5. They consume ten time units and
yield benefit thirty. Task 3 initially has slope two because one profile requests
zero there. Remaining slope-two segments are task 1 from one to 1.5, task 2
from two to 2.5, task 3 from zero to one, and task 5 from 3.5 to four. They
consume 2.5 units and yield five more benefit units. The remaining .5 time units
can be spent on any available slope-one segment, yielding .5 further benefit.

Thus the maximum numerator is $30+5+.5=35.5$, giving

$$F^*=\frac{35.5}{39}=\frac{71}{78}\approx.9102564103.$$

One attaining allocation is $(2,2.5,1,2,4,1.5)$, which sums to thirteen and
credits $(12.5,11,12)$ across the three profiles. This is an analytical bound
and a feasible witness, not a seeded PSO result. Score one is infeasible:
satisfying every requirement would need coordinatewise maxima
$(3,4,1,2,4,2.5)$, totaling 16.5. Multiple allocations attain the optimum because
the final marginal benefit can be distributed among several slope-one segments.

An independent upper-bound certificate makes the optimality claim explicit.
Each concave $b_j$ has a supporting line of slope one at that allocation:
$b_j(z)\leq z+\beta_j$, with
$\beta=(2.5,4.5,1,4,7.5,3)$. These constants come from maximizing
$b_j(z)-z$ at its slope-one segment or breakpoint. Since $\sum_j\beta_j=22.5$,
every feasible allocation satisfies
$\sum_jb_j(x_j)\leq\sum_jx_j+22.5\leq35.5$. The exhibited allocation attains
this upper bound, which proves optimality under the stated model.

The sorted-segment reasoning is valid here because benefits are separable,
piecewise linear and concave, and every unit of each task consumes the same
budget. It does not apply unchanged to tasks with prerequisites, indivisibility,
interactions, or several resource constraints. This simple allocation problem
also has direct optimization formulations; PSO is a teaching search method here.

## 8. Map the notebook state and identify departures from standard PSO

The notebook's `particle()` returns `[pos1, pos2, vel]`, where the first two
vectors are initialized independently and velocity starts at zero. Its `pbest()`
returns whichever of `pos1` and `pos2` scores higher, favoring the first on ties.
`new_particle()` keeps the original `pos1` forever. Consequently `pbest()`
compares the initial and current positions; it does not preserve the best of
all previously visited positions. A once-good intermediate solution can be lost.
`gbest()` scans these current two-way comparisons, so it too lacks a separate
historical archive. These semantics differ from the personal-best definition
in section 1.

`new_velocity()` uses the inertia-weight form with $\omega=.8,c_1=c_2=.5$,
but draws just two scalar random factors per call and shares them across all
six coordinates. Section 2 used independent coordinatewise factors, a different
randomness convention. A synchronous generation constructs every new particle
using the old population, which is a consistent population-update choice.

There is also a concrete velocity inconsistency: `new_position()` computes
$x'=x+v'_a$ using one call to `new_velocity()`, while `new_particle()` calls
`new_velocity()` again to store $v'_b$. The fresh random factors usually give
$v'_a\ne v'_b$. Thus stored velocity need not equal the displacement that
actually produced the stored position. A consistent PSO step computes one
velocity, uses it for position, and stores that same vector. This is documented
as a notebook limitation; the original notebook is preserved, while the reviewed
Python script computes a single proposal per move and stores the applied displacement.

Finally, `graph` records the selected best **before** each move; the final
post-move population is not included in that plotted sequence. The plot is not
an archived best-so-far curve and need not be monotone. Evaluation is recomputed
many times by helper calls, rather than cached once per particle, so the standard
$N(G+1)$ call formula in section 5 is not the notebook's actual evaluation count.

## 9. Corrected executable state, feasibility, and accounting

The reviewed Python representation uses named fields rather than numeric list
offsets. For particle $i$, `position` is $x_i$, `velocity` is its last applied
displacement, `value` is cached $F(x_i)$, `best_position` is $p_i$, and
`best_value` is cached $F(p_i)$. Initialize one feasible position, copy it into
memory, and set velocity to zero. Randomness is local to `run()`.

For maximization, the personal-memory update is

$$p_i^{t+1}=\begin{cases}x_i^{t+1},&F(x_i^{t+1})>F(p_i^t),\\
p_i^t,&\text{otherwise},\end{cases}\qquad
g^{t+1}\in\operatorname*{argmax}_{p\in\{p_1^{t+1},\ldots,p_N^{t+1}\}}F(p).$$

Ties keep the previous memory. Independent list copies prevent later movement
or a caller modifying a returned best vector from changing the stored memory.
`gbest()` returns a copied position plus its cached score. It is recomputed once
after initialization and once after each complete swarm move, not inside every
particle's velocity calculation.

The raw velocity uses the same coefficients and scalar draws as the notebook:

$$\widetilde v_i=.8v_i+.5r_1(p_i-x_i)+.5r_2(g-x_i),\qquad
y_i=x_i+\widetilde v_i.$$

All particles in one iteration use the same old $g$. Each particle independently
draws its own two scalars $r_1,r_2$; all six coordinates of that particle share
them. This differs from independently drawing each coordinate's attraction.
For example, $x_j=1,v_j=.2,p_j=.5,g_j=0,r_1=.2,r_2=.8$ gives
$\widetilde v_j=.16-.05-.4=-.29$.

Unlike the notebook, the executable code repairs proposals before evaluation:

$$a_{ij}=\max(0,y_{ij}),\qquad S_i=\sum_ja_{ij},\qquad
x_i^{t+1}=\begin{cases}
a_i,&S_i\leq13,\\
\dfrac{13}{S_i}a_i,&S_i>13.
\end{cases}$$

When $S_i=0$, the first branch applies without division. Every repaired
coordinate is nonnegative. In the second branch their sum is thirteen in exact
arithmetic. Ratios between positive coordinates are preserved under that radial
rescaling. It is not the Euclidean projection onto the feasible simplex and it
does change the stochastic search trajectory. If floating-point rescaling leaves
a tiny positive budget excess, the code removes it from the largest coordinate
and moves that value one representable step toward zero.

For proposal $(-2,10,4,2,3,1)$, clipping gives $(0,10,4,2,3,1)$, sum twenty.
Rescaling yields $(0,6.5,2.6,1.3,1.95,.65)$, sum thirteen. The stored velocity
is then

$$v_i^{t+1}=x_i^{t+1}-x_i^t,$$

so momentum reflects the displacement actually applied, including repair. It
is not an independently redrawn velocity or an unrealized out-of-domain proposal.
Initialization still samples from $[0,4)^6$ with rejection above the budget;
four remains an initialization limit, not a permanent coordinate upper bound.

Each accepted initial particle is evaluated once. Each subsequent move evaluates
one new position and reuses both current and memory scores. Consequently
$E=N+NG=N(G+1)$, exactly 2020 calls at $N=20,G=100$. Rejected initialization
draws are not objective evaluations. History has $G+1=101$ archived-best scores,
including initialization and the final post-move swarm, and cannot decrease.

The checked seed-7 result is $F=0.8924314603$, below the independently derived
optimum $71/78$. Its gap is approximately .017825, and its time allocation is
feasible. This observation verifies a run under these rules; neither the repaired
feasible state nor monotone memory proves global convergence in a finite budget.

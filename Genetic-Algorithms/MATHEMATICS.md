# Mathematics of the flight-scheduling genetic algorithm

Read the [implementation guide](README.md) for execution and reviewed corrections,
and the [shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md) for probability
notation. These equations describe the flight model implemented by the reviewed
script. The original notebook is preserved for comparison.

## 1. Derive the representation from the decisions

For traveler $i\in\{0,\ldots,5\}$, choose one outward flight and one return
flight. If every route has ten options, store

$$x=(o_0,r_0,o_1,r_1,\ldots,o_5,r_5),\qquad o_i,r_i\in\{0,\ldots,9\}.$$

The outward choice is `schedule[2*i]`; the return choice is
`schedule[2*i+1]`. There are $10^{12}$ possible schedules under this assumption.
The general count is $\prod_i n_i^{\rm out}n_i^{\rm ret}$ when route lengths
differ. An integer gene is a table index, not a departure time or a price.
The data table maps genotype $x$ to the actual travel plan.

## 2. Derive waiting time from the meeting policy

Convert a same-day time to minutes with $T(h:m)=60h+m$. Let $a_i$ be outward
arrival, $d_i$ return departure, and $c_i^{\rm out},c_i^{\rm ret}$ their prices.
If the group leaves the arrival airport together after everyone arrives, its
departure time is $A=\max_i a_i$. Traveler $i$ waits $A-a_i\geq0$.

If the group reaches the airport together for the earliest return departure,
that common arrival time is modeled as $D=\min_i d_i$. Traveler $i$ then waits
$d_i-D\geq0$. Adding individual waits gives

$$W=\sum_{i=0}^5[(A-a_i)+(d_i-D)],\quad
C=\sum_{i=0}^5(c_i^{\rm out}+c_i^{\rm ret}),\quad J=C+\lambda W.$$

The script uses $\lambda=1$ implicitly, so one additional minute for one person
costs the same as one additional currency unit. This is a preference choice,
not a biological or mathematical constant. $W$ is measured in person-minutes.
For two illustrative travelers arriving at 09:00 and 10:00 and departing at
17:00 and 18:00, $A=600,D=1020,W=60+0+0+60=120$. If their combined tickets cost
400, $J=520$ at $\lambda=1$, or 460 at $\lambda=0.5$.

This model omits dates, overnight flights, minimum airport processing time,
accommodation, and a required visit duration. A real schedule would additionally
need, for example, $D-A\geq H$ for a required shared stay $H$, using absolute
date-times. The code does not enforce that constraint. Thus cheap low-wait
solutions are good only according to the simplified objective.

## 3. Why selection changes reproduction frequencies

Evaluate and sort $J(x_{(1)})\leq\cdots\leq J(x_{(N)})$. Truncation elitism
retains $E=\lfloor eN\rfloor$ individuals. The intended uniform parent rule over
these elites is $\Pr(\text{parent}=x_{(i)})=1/E$ for $i\leq E$, zero otherwise.
With $N=100,e=0.2$, twenty survive directly and eighty children fill the rest.
Two parents per child would mean 160 parent draws, or eight expected uses per
eligible parent. Actual use varies; uniform draws can repeat a parent.

The first transcription used inclusive `randint(0, number_elitism)`, allowing
21 possible parents when twenty were retained. The reviewed script chooses
only among retained elites. Neither rule is fitness-proportional roulette.

If the same objective is deterministic and the best individual is retained
unchanged, $\min J(P_{t+1})\leq\min J(P_t)$. This is the exact guarantee of
elitism; it does not imply improvement at every generation or global optimality.

## 4. Crossover and mutation are chosen search operators

For cut $c$, single-point crossover produces
$z_j=x_j$ for $j<c$, otherwise $z_j=y_j$. The script draws
$c\in\{1,\ldots,11\}$ for length twelve, including every internal cut.
The earlier transcription excluded eleven. A cut may separate one traveler's flight pair.
The representation permits this, even though it can disrupt a useful pairing.

The intended course mutation chooses one uniformly random gene and, with
probability $p_m$, changes it by one while respecting bounds. Hence at most one
gene changes and $\mathbb E K=p_m$, rather than $12p_m$. At $p_m=0.05$, eighty
children yield four expected mutation events per generation. Always moving +1
would bias the proposal toward higher table indices; the course notebook uses
a downward move when possible and an upward move at the lower bound. Neither
implies a preference for cheaper flights because table ordering is not the cost.

The reviewed implementation always returns an independent child, fixes the
outward/return indexing, uses `BRU`, and derives gene bounds from route lengths.
These repairs correct implementation faults without changing the cost equation.
For fixed-value genes, a selected mutation cannot move; the expectation of actual
changes is then reduced by the fraction of such genes.

## 5. Cost, application, and what to measure

Fitness takes $O(T)$ work for $T$ travelers; sorting costs $O(N\log N)$ per
generation. The reviewed implementation caches the scores of $E$ unchanged
elites and evaluates every child, including the final generation. Thus $G$
reproductive generations cost $N+G(N-E)$ objective calls before reporting.
At defaults this is $100+100(100-20)=8100$. The best returned candidate has
already been evaluated. Score reuse assumes a deterministic objective that
does not modify its candidate; a noisy evaluator would need a different policy.

The representation is useful for discrete selection from catalogs: schedules,
assignments, or component choices. To apply it elsewhere, first replace the
decoder and objective, derive constraints, and check whether single-point
crossover preserves meaningful combinations. The course notebook is the source
for this particular travel example; the waiting equations above are derived
directly from its modeled group policy.

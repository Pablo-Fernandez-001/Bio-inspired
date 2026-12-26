# Ant Colony Optimization: Mathematical Development

[Operational guide](README.md) | [Shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md)

These are two course path-construction examples. Pheromone weighting and inverse
route-length deposits are modeling choices inspired by Ant System. The original
[Dorigo, Maniezzo, and Colorni paper (1996)](https://doi.org/10.1109/3477.484436)
provides the primary algorithm reference; its traveling-salesperson formulation
must not be confused with the restricted source-to-destination problems here.
The derivations below describe the actual Python implementation.

## 1. Representation, feasible routes, and the objective

Let an edge e have endpoints u(e), v(e), positive distance d_e, positive pheromone
tau_e, and a specified set N(e) of permitted following edges. Initial choices
are S = {e: u(e) = A}. A feasible route r = (e_1, ..., e_H) satisfies

$$
e_1\in S,\qquad e_{h+1}\in N(e_h),\qquad
v(e_H)=z,
$$

where z is D or E. Each permitted transition must also satisfy
v(e_h) = u(e_{h+1}). Only arrival at z may have an empty continuation set.
The objective is

$$
\min_{r\in\mathcal R}L(r),\qquad L(r)=\sum_{h=1}^{H}d_{e_h}.
$$

In plain text: minimize the sum of the costs of a complete permitted route.
The sum follows from additive travel costs; it assumes there is no extra turn
cost, congestion interaction, or time-dependent edge cost. Distances have one
consistent unit. The examples give numerical costs without specifying a physical
unit, so the output should not invent kilometers or minutes.

`prepare_graph()` validates records before constructing state; `path_length()`
checks every transition and the actual destination before summing. An unknown
edge is an error, not a zero-distance edge. Positive distances ensure every
complete nonempty route has positive cost and its reciprocal is defined.

### Edge states are not just physical vertices

Continuation constraints depend on the incoming edge: reaching C through AC
allows CB or CD in the four-node example, while reaching C through BC allows
only CD. The search therefore operates on edge states linked by N, rather than
an unrestricted adjacency list on node labels. Acyclic edge-state transitions
imply that a route cannot repeat an edge state; a finite route has H <= E, where
E is the number of records. Terminal validation then ensures every route ends
at the destination. Physical nodes may repeat: the five-node route
AC, CB, BD, DC, CE visits C twice and is deliberately permitted.

The cycle check is a scope restriction that guarantees termination for these
examples. It does not prove that arbitrary network routing problems have no cycles.

## 2. From heuristic weights to probabilities

Define local desirability eta_e = 1/d_e: a cheaper next edge receives a larger
heuristic weight. A common ACO form is

$$
w_e=\tau_e^\alpha\eta_e^\beta,\qquad
p(e\mid C)=\frac{w_e}{\sum_{j\in C}w_j},\quad e\in C.
$$

C is the current eligible set, not all stored edges. The code fixes alpha = beta
= 1, giving w_e = tau_e/d_e. Alpha and beta are not exposed parameters in this
implementation. Normalizing positive weights makes their sum one; the
normalization is a probability construction, not a law of ant biology or a
proof of optimal search behavior.

For two eligible edges,

$$
\frac{p(e\mid C)}{p(j\mid C)}
=\frac{\tau_e}{\tau_j}\frac{d_j}{d_e}.
$$

Equal pheromones therefore favor shorter immediate edges. Doubling an edge's
pheromone doubles its probability ratio to another edge; it does not generally
double its absolute probability because the normalizing denominator also changes.
Weights share units of pheromone per distance, which cancel in p.

### Initial numerical probabilities

All initial pheromones are one. For four-node starters AB, AC, AD:

$$
Z=\frac18+\frac1{14}+\frac1{22}=\frac{149}{616},\qquad
(p_{AB},p_{AC},p_{AD})=\left(\frac{77}{149},\frac{44}{149},\frac{28}{149}\right).
$$

For five-node starters AB, AC, AE:

$$
Z=\frac15+\frac16+\frac1{30}=\frac25,\qquad
(p_{AB},p_{AC},p_{AE})=\left(\frac12,\frac5{12},\frac1{12}\right).
$$

These equalities are checked in `test_aco.py`. They do not say that half of a
finite colony must choose AB: independent random draws fluctuate.

### Stable computation and roulette selection

Directly computing tau/d can overflow even when each input is finite. Define

$$
\ell_e=\log\tau_e-\log d_e,\quad a=\max_{j\in C}\ell_j,\quad
p(e\mid C)=\frac{\exp(\ell_e-a)}{\sum_{j\in C}\exp(\ell_j-a)}.
$$

Dividing every weight by exp(a) cancels the same factor in numerator and
denominator. Each exponent is nonpositive, and at least one shifted weight is
one, preventing exponential overflow and a zero total. Extremely small relative
weights can still underflow to zero in floating-point arithmetic; numerical
stability does not make finite arithmetic exact.

For ordered choices e_1, ..., e_K, set F_i = sum_{j<=i} p(e_j). Draw U uniformly
from [0,1) and select the first i with U < F_i. The interval's length is p(e_i),
which derives the desired selection probability. The final-choice fallback
handles a rounded sum slightly below one. Canonically sorting the initial
choices makes seeded results independent of record storage order; continuation
order remains the explicit order in the problem records.

## 3. Probability of a complete path

While pheromones are frozen within a colony, a route probability is the product
of its successive conditional probabilities:

$$
P(r\mid\tau)=p(e_1\mid S)\prod_{h=1}^{H-1}p(e_{h+1}\mid N(e_h)).
$$

This follows from the chain rule and the implemented choice rule. For the
four-node optimum AB, BD, the second choice compares BD = 8 against BC = 9:

$$
P(AB,BD\mid\tau_0)=\frac{77}{149}\frac{1/8}{1/8+1/9}
=\frac{693}{2533}\approx0.27359.
$$

For the five-node optimum AB, BD, DE:

$$
P(AB,BD,DE\mid\tau_0)=\frac12
\frac{1/6}{1/6+1/16+1/11}
\frac{1/4}{1/4+1/17}
=\frac{748}{3549}\approx0.21076.
$$

With M independent ants and frozen pheromone, the probability that at least one
finds a specified route of probability p is 1 - (1-p)^M. This is a single-colony
statement. After deposits, probabilities change; multiplying the same initial
failure probability across every iteration would describe a different process.
Local transition products are not generally proportional to 1/L(r): heuristic
choices see the next edge, whereas reinforcement uses the complete route cost.

## 4. Evaporation and reinforcement

For evaporation rate rho in [0,1), before constructing iteration t's colony:

$$
\tau^-_{e,t}=(1-\rho)\tau_{e,t}.
$$

At rho = 0.3, a level of 1 becomes 0.7. With no deposits for k iterations,
repeated multiplication gives tau_{e,t+k} = (1-rho)^k tau_{e,t}; after ten
iterations the fraction retained is 0.7^10 = 0.0282475249. For 0 < rho < 1,
the real-valued half-life solves (1-rho)^k = 1/2:

$$
k_{1/2}=\frac{\log(1/2)}{\log(1-\rho)}\approx1.94336
\quad\text{when }\rho=0.3.
$$

This is decay without reinforcement, not a prediction of a reinforced edge's
observed trajectory. Rho = 0 gives no decay; rho = 1 is excluded because it would
remove all positive weights before selection.

Each ant k completes route r_k of length L_k. With Q = 1, the implemented update is

$$
\Delta\tau_{e,t}=\sum_{k=1}^{M}\frac{Q}{L_k}\,n_e(r_k),\qquad
\tau_{e,t+1}=(1-\rho)\tau_{e,t}+\Delta\tau_{e,t},
$$

where n_e counts traversals. Here acyclic edge states mean n_e is zero or one;
the code still adds a deposit per traversal. Shared edges receive contributions
from every ant using them. Choosing Q/L is a heuristic reward that favors short
routes; it is not a gradient of L. If distance has physical units and pheromone
is dimensionless, Q must carry matching distance units. Setting Q = 1 presumes
a fixed numerical cost scale; changing distance units without adjusting Q can
change the reinforcement-to-initial-pheromone balance.

For an initial four-node graph, rho = 0.3, and a colony consisting of AB,BD
(length 16) and AD (length 22):

```text
tau_AB(next) = tau_BD(next) = 0.7 + 1/16 = 0.7625
tau_AD(next) = 0.7 + 1/22 = 0.745454545...
tau_AC(next) = 0.7                  # unused by this colony
```

The deposit ratio (1/16)/(1/22) = 22/16 favors the shorter route. Deposit size
does not depend on an individual edge's cost once the complete route is scored.

### Why update order matters

The implementation evaporates, constructs all M routes, validates and scores
each once, then deposits. All ants therefore see the same pheromone snapshot.
Because (1-rho) is common to every edge, it cancels in the normalized selection
probabilities at the evaporation step. In exact arithmetic, constructing this
colony immediately before evaporation would give the same probabilities if
deposits still occurred afterwards. Depositing after every individual ant would
change later ants' probabilities and is not the implemented rule.

Proposed evaporation/deposit values are checked before committing each update.
Nonfinite or vanished levels raise an error. No floor, cap, or restart rule is
silently added; such rules would define a modified search process.

## 5. Best-so-far memory and exact reference solutions

Let b_0 = infinity. After iteration t's completed routes:

$$
b_{t+1}=\min\left(b_t,\min_{1\le k\le M}L(r_{k,t})\right).
$$

Thus b_{t+1} <= b_t by the definition of minimum. `history` records these values,
and `best_path` is copied when the archive improves. This guarantees that a
previously found route is retained, not that the global optimum has been found.
The final colony and final pheromones may tell a different story from the archive.

All permitted routes in the supplied graphs can be enumerated independently:

| Four-node route | Sum | Cost |
| --- | --- | --- |
| AB, BD | 8 + 8 | **16** |
| AB, BC, CD | 8 + 9 + 10 | 27 |
| AC, CD | 14 + 10 | 24 |
| AC, CB, BD | 14 + 9 + 8 | 31 |
| AD | 22 | 22 |

| Five-node route | Sum | Cost |
| --- | --- | --- |
| AB, BD, DE | 5 + 6 + 4 | **15** |
| AB, BD, DC, CE | 5 + 6 + 17 + 10 | 38 |
| AB, BE | 5 + 16 | 21 |
| AB, BC, CD, DE | 5 + 11 + 17 + 4 | 37 |
| AB, BC, CE | 5 + 11 + 10 | 26 |
| AC, CB, BD, DE | 6 + 11 + 6 + 4 | 27 |
| AC, CB, BD, DC, CE | 6 + 11 + 6 + 17 + 10 | 50 |
| AC, CB, BE | 6 + 11 + 16 | 33 |
| AC, CD, DE | 6 + 17 + 4 | 27 |
| AC, CE | 6 + 10 | 16 |
| AE | 30 | 30 |

This complete enumeration establishes optimal costs 16 and 15 for these exact
constraints. The optimizer does not consult this table. Default seed-7 runs find
these optima while evaluating 50 routes each; a successful run is experimental
evidence, whereas enumeration establishes the finite reference minimum.

## 6. Work, parameter effects, and applications

M ants and G iterations generate exactly MG routes. Each complete route is scored
once; output uses cached lengths. Repeated routes still count as separate
evaluations. More ants explore more constructions per pheromone snapshot; more
iterations permit more feedback rounds. Equal MG alone does not imply identical
search dynamics. Increasing rho weakens old evidence more quickly relative to
new deposits. A seed enables reproducibility in a matching environment, not a
guarantee of robustness across seeds or Python versions.

Let S denote the total number of stored continuation references, H the maximum
route length, and D the maximum number of choices at a step. Dictionary lookup
avoids scanning all edge records. Graph validation costs O(E + S); a route uses
O(HD) choice work and O(H) scoring/deposit work. Total search time is
O(G[E + M H(D + 1)]), with O(E + S + MH + G) retained memory for graph state,
the current colony, and history. This describes operation counts, not measured
wall-clock speed. Validation uses recursive DFS and targets these small graphs.

For constrained network paths or production sequences, N(e) encodes legal next
actions and L encodes the accumulated task cost. Changing the application means
defining those choices, units, and constraints explicitly. Delivery tours need
visit/capacity/time-window state; arbitrary cyclic networks need a termination
and feasibility policy beyond this engine. Positive additive costs, fixed
exponents, and acyclic edge transitions are assumptions here, not universal ACO
requirements. No finite-budget optimum guarantee follows from pheromone feedback.

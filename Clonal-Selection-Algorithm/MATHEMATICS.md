# Mathematics of the four immune examples

The [README](README.md) explains execution, functions, and reviewed transcription
changes. This document develops the equations for `main.py` and each `[Extra]`
script. Read the [shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md) first
if indicators, expectations, or conditional probabilities are unfamiliar.

## 1. A common binary representation does not imply a common task

Each image is $a\in\{0,1\}^{121}$, flattened from $11\times11$. The fixed
digit eight is $t$. Hamming distance and affinity satisfy

$$d_H(a,t)=\sum_{j=1}^{121}\mathbf1[a_j\ne t_j],\qquad
A(a,t)=\sum_{j=1}^{121}\mathbf1[a_j=t_j]=121-d_H(a,t).$$

Each position either agrees or disagrees, which proves the last equality.
A random independent fair-bit image has $A\sim\operatorname{Binomial}(121,.5)$,
so $\mathbb E A=60.5$, variance $30.25$, and standard deviation $5.5$.
Exact matching at random has probability $2^{-121}$ per image. The optimizer
receives the full target through its evaluator: this is reconstruction/search,
not learning a classifier of unseen digits.

Flattening uses $j=11r+c$ for zero-based coordinates. Reshaping requires all
121 values. Losing one row changes the representation; it is not a display-only
change when scores are computed over a different number of pixels.

## 2. Clonal selection: selection and exact reproduction budgets

`selected()` retains the four highest affinities. This is deterministic
truncation selection. For selected scores $A_1,\ldots,A_k$ and clone budget $C$,
ideal real-valued allocations are $q_i=C A_i/S$ with $S=\sum_i A_i$.
They sum to $C$, but clones must be integers. Independent rounding does not
preserve that sum. The reviewed `cloning()` uses largest remainders:

$$n_i^{(0)}=\lfloor q_i\rfloor,\quad
R=C-\sum_i n_i^{(0)},\quad
n_i=n_i^{(0)}+\mathbf1[i\text{ is among the }R\text{ largest remainders}].$$

Since $\sum_iq_i=C$, the leftover $R$ is a nonnegative integer below $k$.
Adding exactly $R$ copies therefore gives $\sum_i n_i=C$. The implementation
uses `divmod(C*A_i, S)` to obtain floor and remainder in exact integer arithmetic;
equal remainders retain selection order. For scores $(90,60,30)$ and $C=7$,
quotas are $(3.5,2.3333,1.1667)$, floors $(3,2,1)$, and the leftover goes to
the first parent: $(4,2,1)$. When $S=0$, there is no score preference; equal
integer division and ordered leftovers replace the undefined ratio.

This proportional allocation is a design rule, not a consequence of an immune
law. A clone is an independent copy of the pixel list. Mathematical replication
means equal initial values, not shared mutable storage.

## 3. Hypermutation: derive its expected effect

`hypermutation()` gives every bit of a clone the same probability

$$p=\alpha\left(1-\frac A{121}\right),\qquad0\leq\alpha\leq1.$$

The normalized error is $1-A/121$; multiplying by $\alpha$ sets its scale.
This chosen linear schedule mutates poorer matches more and gives an exact
match probability zero. During a single clone mutation, $p$ is computed from
the original clone, not recomputed after each bit changes.

Write $L=121$ temporarily. Of $A$ matching bits, an expected $Ap$ are broken;
of $L-A$ mismatching bits, an expected $(L-A)p$ are repaired. Therefore

$$\mathbb E[A'\mid A]=A-Ap+(L-A)p=A+p(L-2A),\qquad
\mathbb E[K\mid A]=Lp.$$

At $A=100,\alpha=.1$, $p=.1(21/121)=.01735537$ and the expected number of
flips is 2.1, but expected affinity is only $98.62893$. More correct bits are
available to break than incorrect bits to fix. Improvement comes from selecting
fortunate mutants among many proposals; an individual mutation is not directed
repair. The exact no-change probability is $(1-p)^{121}$.

More precisely, repaired bits $U\sim\operatorname{Binomial}(L-A,p)$ and broken
bits $V\sim\operatorname{Binomial}(A,p)$ are independent, with $A'=A+U-V$.
Thus $\Pr(A'>A)=\Pr(U>V)$, and reaching the exact target in one mutation has
probability $p^{L-A}(1-p)^A$. These expressions explain why many clones and
selection matter even when expected affinity decreases.

`run_algorithm()` creates 25 mutated clones and five fresh random antibodies,
maintaining population size thirty. The archive satisfies
$B_{g+1}=\max(B_g,\max_{a\in P_{g+1}}A(a,t))$; the current population maximum
may fall because parents are not retained automatically. The archive is never
reinserted as an elite. With five independent fresh bit strings each generation,
the probability that these restarts alone miss the target for $G$ generations
is $(1-2^{-121})^{5G}$, negligible progress at practical budgets. This finite-space
argument does not describe the much more effective selected clonal proposals.

## 4. Negative selection: derive detector acceptance and coverage

The `[Extra]_negative_selection_main.py` task is detecting nonself. Let $S$
be stored normal patterns and $r=55$ the Hamming radius. Accept detector $d$ iff

$$\min_{s\in S}d_H(d,s)>r.$$

At inference, declare $x$ anomalous iff at least one detector satisfies
$d_H(d,x)\leq r$. These inequalities have different roles: training excludes
detectors whose recognition balls contain a stored self pattern; inference asks
whether a sample falls inside any retained detector's ball. Equality is rejected
at training and recognized at inference, which ensures no exact training-self
pattern is recognized by an accepted detector.

A Hamming ball contains

$$V(L,r)=\sum_{k=0}^r\binom Lk$$

binary strings: choose which $k$ positions differ, with a unique flipped bit at
each chosen position. For one self pattern and a uniform random detector,
acceptance probability before duplicate rejection is
$1-V(L,r)/2^L$. With multiple self patterns, excluded balls may overlap; their
volumes cannot simply be added. For $L=4,r=1$, one ball contains $1+4=5$ of
sixteen strings, so acceptance probability is $11/16$.

Training-self protection does not imply protection of every nearby normal
variant. With $s=0000,d=1100,r=1$, the detector is accepted because its distance
to self is two. Yet $x=1000$ is only one change from self and one from the
detector, so it triggers an alarm. Conversely, finitely many detector balls can
leave anomalous regions uncovered. Detector radius and count control this
coverage/specificity tradeoff; there is no threshold making it disappear.

The selection idea originates in
[Forrest and colleagues' negative-selection work](https://www.cs.unm.edu/~forrest/publications/virus.pdf).
This example uses full-string Hamming distance; it is not the original
contiguous-bit matching rule. It illustrates novelty detection with a defined
self set, not a deployable intrusion detector or a universal image classifier.

## 5. Immune network: suppression as packing in Hamming space

`[Extra]_immune_network_main.py` optimizes affinity to the same target. For each
parent it creates eight clones with

$$p=\max\left(\frac1L,\ .2\left(1-\frac AL\right)\right),$$

then chooses the best among the parent and its clones. The floor $1/L$ gives
one expected bit flip per clone even near perfection. Keeping the unmodified
parent prevents mutation alone from losing its score.

Suppression sorts these candidates by affinity, then greedily retains a candidate
only if its distance from every already retained candidate exceeds three.
The result is pairwise separated: $d_H(a_i,a_j)>3$. This is a greedy packing
condition, not the globally largest or globally optimal diverse set. The first,
highest-affinity candidate is retained, so the global current best survives
suppression. Up to 25 retained candidates plus five random newcomers form the
next generation; suppression can leave fewer than 25 candidates, so population
size is not necessarily thirty.

A useful packing bound follows because radius-one balls around strings at
distance at least four are disjoint: $N(1+L)\leq2^L$. This upper bound explains
the geometric meaning of separation, but it does not predict the size returned
by this greedy, score-biased population. The code is an optimization-oriented
immune-network teaching variant, not an implementation of the original aiNet
data-clustering algorithm. See the [immune-network paper](https://doi.org/10.1142/S1469026801000238)
for the broader algorithm family.

## 6. Dendritic cells: signals, integration, and the actual boundary

`[Extra]_dendritic_cells_main.py` assigns **context** to an antigen identifier
over a stream. Its synthetic image adapter computes normalized difference
$d=d_H(x,t)/L$, then $P=\max(0,2d-1),D=d,S=1-d$. These are engineered signals;
the core DCA receives them rather than discovering image normality itself.

Per observation, a cell accumulates costimulation $C$, mature evidence $M$, and
semimature evidence $Q$:

$$\Delta C=2P+D+2S,\qquad
\Delta M=2P+D-3S,\qquad\Delta Q=3S.$$

Each coefficient is a teaching weight, not a fitted parameter. A cell migrates
when cumulative $C$ reaches its independently drawn threshold $T\sim U[3,10]$.
All antigen IDs observed during that window receive context
$c=\mathbf1[M>Q]$. Different thresholds create overlapping windows. Safe
observations also advance $C$, so safe cells eventually present their contents.

Subtract the evidence channels to expose the decision:

$$\Delta(M-Q)=2P+D-6S=2\max(0,2d-1)+7d-6.$$

For constant $d\leq.5$, this is $7d-6<0$. For constant $d>.5$, it is
$11d-8$, positive only when $d>8/11\approx.72727$. Therefore a cell seeing a
single unchanging pattern gives mature context only beyond that boundary.
For clean $d=0$, increments are $(\Delta C,\Delta M,\Delta Q)=(2,-3,3)$.
For inverted $d=1$, they are $(3,3,0)$. At threshold seven, a purely clean
window migrates after four observations and a purely inverted window after
three. Mixed windows can label some safe IDs with dangerous context and vice
versa because the decision belongs to the window.

For identifier $a$, let $n_a$ count all presentations and $m_a$ mature ones:

$$\operatorname{MCAV}(a)=\frac{m_a}{n_a},\qquad
\widehat y_a=\mathbf1[\operatorname{MCAV}(a)>.5].$$

Repeated IDs contribute repeated presentations, and the same stream feeds every
cell, so votes are correlated. MCAV is a context fraction, not a calibrated
anomaly probability. End-of-stream flushing presents incomplete windows too;
this finite-demo convention changes boundary effects. The family is introduced
by [Greensmith, Aickelin and Cayzer](https://doi.org/10.1007/11536444_12);
these particular signals, weights, and flushing rules define this local example.

## 7. Choosing the right immune formulation

Clonal selection and this network variant are optimizers with access to a
target-based score. Negative selection learns a set of detectors from stored
self patterns. DCA aggregates externally defined context signals over time.
In an application, establish which data are available at training and inference,
what constitutes normality, what loss an error causes, and whether time order
matters. Shared biological vocabulary and the same binary image do not make
these four tasks interchangeable.

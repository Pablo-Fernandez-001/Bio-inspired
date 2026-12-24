# Mathematics of topology evolution in NEAT

Use the [README](README.md) for all pinned configuration values and
[shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md) for notation. This
folder uses `neat-python==2.0.0`; its implementation is distinguished from the
[original Stanley–Miikkulainen paper](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf).

## 1. What the genome computes

A genome encodes node genes, connection endpoints, weights, enabled flags, and
historical identifiers used to align inherited connections. For the configured
feedforward network, evaluate required nodes in topological order:

$$z_j=b_j+r_j\sum_{i:(i,j)\text{ enabled}}w_{ij}a_i,\qquad
a_j=\sigma(5z_j),\quad \sigma(u)=\frac1{1+e^{-u}}.$$

Response $r_j$ is fixed at one here. The library clips the scaled activation
argument to a finite interval; the README describes its numerical convention.
Changing $b_j$ shifts activation thresholds; changing $w_{ij}$ changes incoming
contributions; adding a node changes the family of functions representable.
Stored genes not connected to a required output need not affect its output.

## 2. Why the starting topology cannot separate XOR

Initially the only output is a sigmoid of $b+w_1x_1+w_2x_2$. Classifying at
output .5 is equivalent to thresholding this affine expression at zero. XOR
requires, ignoring strictness at ties,

$$b<0,\quad b+w_1>0,\quad b+w_2>0,\quad b+w_1+w_2<0.$$

Adding the two middle inequalities gives $2b+w_1+w_2>0$; adding the first and
last gives $2b+w_1+w_2<0$, a contradiction. A nonlinear hidden structure can
overcome this linear-separation restriction. This is why structural mutation
has a concrete role in this example rather than merely increasing parameter count.

## 3. Fitness from the four supervised observations

For XOR labels $y_i\in\{0,1\}$ and scalar outputs $o_i\in[0,1]$,

$$E=\sum_{i=1}^4(o_i-y_i)^2,\qquad F=4-E.$$

Maximizing $F$ minimizes the unaveraged squared error; $0\leq F\leq4$.
A constant output .5 gives $E=4(.5)^2=1$, hence $F=3$.
Outputs $(.1,.9,.9,.1)$ for inputs $(00,01,10,11)$ give $E=.04,F=3.96$.
The target $F\geq3.9$ means $E\leq.1$. A misclassified case at threshold .5
would contribute at least .25, so this fitness target implies all four labels
are correct in exact arithmetic. The converse fails: weakly correct outputs
may have much larger error. All four XOR cases are training cases; there is no
separate generalization sample in this Boolean demonstration.

## 4. Weight and structural mutation

The configured weight rule perturbs with probability .8 by
$w'=\operatorname{clip}(w+\eta,-30,30)$, $\eta\sim\mathcal N(0,.5^2)$;
with probability .1 it replaces by a clipped $\mathcal N(0,1)$ draw; otherwise
it keeps the old weight. These are mutually exclusive branches in this version,
not an independent .8 test followed by a .1 replacement test. Bias uses .7/.1.

A node-addition mutation splits an edge $i\to j$ of weight $w$: disable it,
add $i\to h$ with weight one and $h\to j$ with weight $w$. If $h$ were identity,
this would preserve the contribution $wa_i$. With the configured sigmoid node,
it becomes $w\sigma(5(b_h+a_i))$, so exact function preservation is not guaranteed.
Connection addition must respect feedforward acyclicity; attempted mutations
can fail when no legal change is available. With `single_structural_mutation=False`,
the structural attempts are not a categorical choice of exactly one operator.

Historical alignment prevents crossover from treating arbitrary positions in
two variable-length genomes as equivalent genes. In this library, matching
genes can inherit parental attributes; unmatched genes come from the selected
fitter-parent genome (ties use the library's tie rule). Crossover is discrete
inheritance, not numerical averaging of entire adjacency matrices.

## 5. Why species need a distance, and which distance is used

The original paper combines excess genes $E$, disjoint genes $D$, and average
matching-weight difference $\bar W$:
$\delta=c_1E/N+c_2D/N+c_3\bar W$. It normalizes structural counts so sheer
genome size does not always dominate comparison. Coefficients and threshold
define a protection mechanism for differing structures; they are design choices.

Version 2.0.0 instead adds separately normalized node and connection distances.
For each category $G\in\{\text{nodes},\text{connections}\}$, its form is

$$d_G=\frac{c_D U_G+\sum_{g\text{ matching}}d(g_1,g_2)}
{\max(|G_1|,|G_2|)},\qquad\delta=d_{\rm nodes}+d_{\rm connections},$$

with an empty category contributing zero. $U_G$ counts unmatched genes across
both genomes. Connection distance is
$c_W(|w_1-w_2|+\mathbf1[enabled_1\ne enabled_2])$.
Node distance includes absolute bias, response and time-constant differences,
plus indicators for differing activation and aggregation functions, scaled by
$c_W$. Most of these are fixed in this experiment. Thus the paper's formula is
not a literal substitute for the installed library's calculation. See the
[versioned genome code](https://github.com/CodeReclaimers/neat-python/blob/v2.0.0/neat/genome.py)
and [gene code](https://github.com/CodeReclaimers/neat-python/blob/v2.0.0/neat/genes.py).

## 6. Reproduction across species and application

For surviving species $s$, this implementation computes

$$a_s=\frac{\overline F_s-F_{\min}}
{\max(1,F_{\max}-F_{\min})}.$$

The extrema are over individuals in surviving species. For means 3.0 and 3.5,
with extrema 2.8 and 3.8, adjusted values are .2 and .7. Ideal proportional
shares would be $2/9$ and $7/9$, but actual allocation includes size smoothing,
rounding, minimum species sizes, and elites. A species' best fitness tracks
stagnation; mean fitness drives this allocation. These are separate statistics.
See the [versioned reproduction code](https://github.com/CodeReclaimers/neat-python/blob/v2.0.0/neat/reproduction.py).

NEAT fits tasks where both controller topology and parameters are unknown and
fitness can be measured by simulation. That requires defining observations,
actions, episode returns, and repeatable evaluation conditions. Species can
protect immature structures, but neither speciation nor XOR success guarantees
efficient control learning or superiority to gradient-based training.

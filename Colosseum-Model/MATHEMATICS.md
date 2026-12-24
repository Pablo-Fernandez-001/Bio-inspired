# Mathematics of competitive evolution in the colosseum

"Colosseum" is an informal teaching name, not a standardized optimization
algorithm. The [README](README.md) explains the executable competition. These
notes derive its expected duels, population-relative fitness, reproduction,
and separate game-theoretic diagnostic. Probability notation is introduced in
the [shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

## 1. From integer genomes to randomized policies

A genome $g=(g_R,g_P,g_S)$ has nonnegative integer counts summing to $T=12$.
It defines action probabilities $p=g/T$, so $p_R+p_P+p_S=1$.
The genotype space has

$$\binom{T+2}{2}=\binom{14}{2}=91$$

distinct strategies: the stars-and-bars count of distributing twelve identical
tokens among three labeled bins. Arbitrary real probability vectors are not all
representable, but the uniform policy is exactly representable when $3\mid T$.
An ID distinguishes competitors even when they share a genome.

## 2. Derive expected duel utility

For row and column actions ordered Rock, Paper, Scissors, use

$$A=\begin{pmatrix}0&-1&1\\1&0&-1\\-1&1&0\end{pmatrix}.$$

If opponents independently sample actions with probabilities $p$ and $q$, the
joint event $(i,j)$ has probability $p_iq_j$. Summing outcome times probability
gives expected row-player payoff

$$u(p,q)=\sum_{i,j}p_iA_{ij}q_j=p^TAq.$$

The code computes this expectation exactly up to floating-point rounding; it
does not sample one hand. Because $A^T=-A$, $u(q,p)=-u(p,q)$ and
$u(p,p)=0$. For $p=(.5,.25,.25)$ against pure Rock,
$u=.25-.25=0$; against pure Paper it is $-.5+.25=-.25$; against pure Scissors
it is $.5-.25=.25$. There is no universal ranking compatible with all duels:
Rock beats Scissors, Scissors beats Paper, and Paper beats Rock.

Expected utility zero does not require equal policies. For example, the uniform
policy draws in expectation against every policy. These expected draws are
different from a sampled match ending in the same action.

## 3. The league's actual evolutionary fitness

For competitor $i$, each of its $N-1$ encounters contributes three points if
$u_{ij}>\epsilon$, one if $|u_{ij}|\leq\epsilon$, and zero otherwise, where
$\epsilon=10^{-12}$. Thus

$$F_i=\sum_{j\ne i}\left(3\mathbf1[u_{ij}>\epsilon]
+\mathbf1[|u_{ij}|\leq\epsilon]\right).$$

Ties in points are broken by summed utility $U_i=\sum_{j\ne i}u_{ij}$, then
by ID for deterministic ordering. The utility sum over all competitors is zero
because each encounter contributes $u$ and $-u$; league points do not sum to
zero. A decisive match awards three total points while a draw awards two.
This scoring convention values wins over a pair of draws.

There are $\binom N2=N(N-1)/2$ pairings per round robin. At $N=12$, 66 matches
per evaluation and 21 evaluated populations for twenty reproductive generations
give 1386 league matches. At fixed three-action policy size, a duel has constant
arithmetic cost; league evaluation is quadratic in population size.

The same genome's $F_i$ changes when opponents change. Two individuals preserved
as elites can have lower points next generation. Hence a rising fitness history
across generations is not an objective-independent progress guarantee.

## 4. Derive the exploitability diagnostic

For fixed $p$, utility is linear in opponent mixture $q$:
$u(p,q)=\sum_jq_j u(p,e_j)$. A weighted average cannot be below its smallest
entry, and putting all mass on its minimizing pure action attains that entry.
Therefore

$$\min_{q\in\Delta_3}u(p,q)=\min_j u(p,e_j),\qquad
e(p)=\max(0,-\min_j u(p,e_j)).$$

For RPS the three pure-opponent payoffs are
$(p_P-p_S,\ p_S-p_R,\ p_R-p_P)$. They sum to zero, so at least one is
nonpositive. Exploitability lies between zero and one. Uniform
$p=(1/3,1/3,1/3)$ makes all three zero; pure Rock has worst payoff $-1$,
so exploitability one. For genome $(6,3,3)$, exploitability is .25.
This diagnostic measures worst-case vulnerability independently of the current
league. It is recorded but **never used for parent selection**.

The distinction is visible in a league of pure Rock, pure Paper, pure Scissors,
and uniform. Each pure strategy wins once, loses once, and draws against uniform:
four points. Uniform draws three times: three points. League selection therefore
ranks exploitable pure policies above the minimax policy under these rules.
Competitive success against current opponents is not the same as robustness
against every possible opponent.

## 5. Reproduction is multinomial inheritance plus token transfer

The parent pool is the best half of the league, with at least two eligible
parents. Two elites survive. Choose parents independently with replacement.
For parents $g^{(a)},g^{(b)}$ with equal total $T$, token sampling uses weights
$g^{(a)}+g^{(b)}$, equivalent to probabilities

$$\pi=\frac{g^{(a)}+g^{(b)}}{2T}
=\frac{p^{(a)}+p^{(b)}}2,\qquad G'\sim\operatorname{Multinomial}(T,\pi).$$

Hence $\mathbb E G'_j=T\pi_j$, variance $T\pi_j(1-\pi_j)$, and covariance
$-T\pi_i\pi_j$ between different action counts. Negative covariance follows
from sharing the fixed token budget: increasing one count leaves fewer tokens
for the others. Pure Rock and pure Paper parents give $\pi=(.5,.5,0)$,
expected counts $(6,6,0)$, and count standard deviation $\sqrt3$ for either.
The child is a random recombination, not necessarily the arithmetic mean genome.

With probability .4, mutation chooses a nonempty source action and a different
destination, then transfers one token: $G''=G'-e_s+e_d$. Nonnegativity and
total $T$ are preserved. Conditional on mutation, count-vector $L_1$ distance is
two and policy $L_1$ distance is $2/T$. Unconditional expected policy change
due to this mutation alone is $.4(2/T)=1/15$ for $T=12$.

## 6. Brackets and appropriate uses

The final knockout bracket uses shuffled pairings and one survivor per played
duel. Each played duel removes exactly one competitor, so reducing $N$ to one
requires $N-1$ played matches regardless of byes. Expected ties are resolved
by a recorded fair lottery. A separate generator prevents bracket reporting
from changing the reproductive random stream.

A bracket champion can differ from the league champion because opponents,
pairing order, and tie rules differ. Neither title certifies minimum
exploitability. This example is suitable for learning competitive evaluation,
coevolution, and strategy inheritance; real adversarial agents need carefully
chosen opponent sets and external evaluation. The term "colosseum" contributes
no additional convergence theorem beyond the precisely stated rules above.

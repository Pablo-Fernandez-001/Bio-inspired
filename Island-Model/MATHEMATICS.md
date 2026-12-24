# Mathematics of isolated evolution and migration

The [README](README.md) explains ancestry traces and commands. The island model
organizes multiple populations; it is not a different fitness function or a
special crossover rule. This implementation is synchronous and sequential;
libraries such as [pygmo's archipelago](https://esa.github.io/pygmo2/archipelago.html)
also support other execution models. See [shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

## 1. Derive OneMax and its mutation behavior

Each individual is $x\in\{0,1\}^L$, with maximized fitness
$s(x)=\sum_{j=1}^Lx_j$. The unique optimal genome is all ones, score $L$.
For independent fair initialization, $s\sim\operatorname{Binomial}(L,.5)$.
At $L=24$, mean score is twelve and standard deviation $\sqrt6$.

After crossover, mutate each bit independently with $p=1/L$. Then
$\mathbb E K=Lp=1$ and $\Pr(K=0)=(1-1/L)^L$, approaching $e^{-1}$ as
$L\to\infty$. "One expected flip" therefore leaves many children unchanged.
If the pre-mutation child has $s$ ones, the same repair/break calculation as
in clonal selection gives

$$\mathbb E[s'\mid s]=s+p(L-2s).$$

Above half ones, mutation alone worsens expected score. Selection preserves
successful exceptions; mutation is an exploration operator, not a directed
instruction to write more ones.

## 2. Local parent choice and reproduction

Each island selects parents only from its own current population between
migrations. A tournament samples three distinct individuals and returns the
highest score. Under a unique ranking and population size $N$, rank $r$
(one is best) wins a tournament with probability

$$\Pr(r\text{ wins})=\frac{\binom{N-r}{2}}{\binom N3},$$

using zero when fewer than two worse individuals exist. To win, that individual
must be included and the other two must both be worse. The best wins with
$3/N$. Ties change individual-level probabilities because sampled order can
resolve equal scores, so the unique-ranking formula is an illustrative case.

For parents $a,b$ and internal cut $c\in\{1,\ldots,L-1\}$, the pre-mutation
child is $z=a_{:c}\Vert b_{c:}$, then $x'=z\oplus m$, where $\Vert$ means
concatenation and $m_j$ are independent Bernoulli mutation indicators.
For $a=111000,b=000111,c=3$, $z=111111$. Flipping zero-based position one
then gives $101111$, score five. Parent lists remain unchanged. Logged IDs show
which individuals contributed; identical genomes do not imply identical lineage.

One elite per island survives reproduction. With $N=12$, eleven offspring
are created locally per generation. Separate pseudorandom streams seed island
$i$ with `seed + 1009*i`; this makes the simulation reproducible and avoids
shared generator state, without proving mathematical independence of PRNG streams.

## 3. Migration is a simultaneous population operation

Let $P_i$ be island $i$ before exchange and $M_i=\operatorname{Top}_m(P_i)$
its outgoing one or two best individuals. Ring migration sends $M_i$ to
$(i+1)\bmod K$, replacing that destination's $m$ worst residents:

$$P_i'=\big(P_i\setminus\operatorname{Worst}_m(P_i)\big)
\uplus\operatorname{Copy}(M_{(i-1)\bmod K}).$$

Here $\uplus$ denotes population multiset insertion: duplicate genomes are
allowed, and `Copy` preserves ancestry IDs while copying genome storage.
Every outgoing set is selected from a pre-exchange snapshot. Therefore a newly
received migrant cannot immediately be exported onward in that same event.
Without snapshots, a loop over islands could accidentally create multi-hop
propagation within one nominal migration step.

Population size remains $N-m+m=N$ on each island. With $K=4,N=12,m=2$,
each event copies eight individuals and replaces $1/6$ of each destination.
Thirty generations and interval five give six events, 24 directed island
transfers, and 48 individual copies. Originals are not removed from source
islands. Migration is copying/replacement; reproduction happens later through
ordinary local parent selection and crossover.

## 4. Propagation speed, diversity, and limits

Under this synchronous directed ring, information can traverse at most one
edge per migration event. If a beneficial genotype remains among outgoing
elites and survives elsewhere, reaching every island requires up to $K-1$
events after its first availability at an event. With interval $\tau$, that
is up to $(K-1)\tau$ generations measured from that event. Loss, tied selection,
or new mutations can prevent this favorable propagation scenario.

The recipient replaces worst residents unconditionally. A migrant from a weak
island can be worse than a replaced resident on a stronger island. Thus migration
does not guarantee improvement of destination means. Here the local maximum
survives: $N\geq3$ and $m\leq2<N$, so worst-only replacement cannot remove all
copies of the maximum, and reproduction retains an elite. This is specific to
the implemented replacement policy, not every island algorithm.

Frequent migration can accelerate sharing but homogenize populations, reducing
the independent exploration the islands were intended to preserve. Rare migration
keeps them separate longer but delays useful sharing. OneMax has no deceptive
local optima, so success here does not demonstrate that migration solves harder
landscapes. The model is useful for studying distributed search and genetic
diversity; actual parallel speedup additionally depends on evaluation cost,
communication, and synchronization overhead.

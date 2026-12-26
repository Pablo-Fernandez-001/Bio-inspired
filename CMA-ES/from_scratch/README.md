# Full-Covariance CMA-ES From Scratch

**Supplement created for this repository.** There is no original course notebook
for CMA-ES. This is an independent implementation of the same positive-weight,
unconstrained variant as the parent example.

[Current project guide](../README.md) | [Full CMA-ES derivations](../MATHEMATICS.md) | [Repository guide](../../README.md)

## What replaces NumPy?

The parent already implements the optimizer itself; NumPy supplies arrays and
symmetric eigendecomposition. Here `dot()`, `matvec()`, nested lists, and
`symmetric_eigen()` expose those numerical operations too. No matrix package or
CMA-ES library is imported. `random.Random.gauss()` generates scalar normal
draws; its stream differs from NumPy's generator, so equal seeds do not produce
identical trajectories across the two versions.

The task is the same rotated valley:

$$
u=(x+y)/\sqrt2,\quad v=(x-y)/\sqrt2,\quad f(x,y)=u^2+100v^2.
$$

The optimum is [0,0] with cost zero; movement across the valley is one hundred
times more costly in quadratic curvature than movement along it.

## Explicit symmetric eigendecomposition

For finite symmetric matrix C, seek orthonormal B and eigenvalues lambda such
that C = B diag(lambda) B-transpose. `symmetric_eigen()` repeatedly picks the
largest off-diagonal entry C_pq and rotates its two coordinates:

$$
\theta=\tfrac12\operatorname{atan2}(2C_{pq},C_{qq}-C_{pp}),\quad
c=\cos\theta,\quad s=\sin\theta.
$$

The rotated diagonal entries are:

$$
C'_{pp}=c^2C_{pp}-2scC_{pq}+s^2C_{qq},\qquad
C'_{qq}=s^2C_{pp}+2scC_{pq}+c^2C_{qq},\quad C'_{pq}=0.
$$

The other affected rows/columns and accumulated eigenvector columns rotate
with the same orthogonal transform. Orthogonality preserves eigenvalues while
progressively removing off-diagonal entries. Stop at relative off-diagonal
tolerance `1e-14`; a bounded iteration count raises an error if it cannot converge.
This transparent largest-entry Jacobi implementation targets small matrices,
not optimized large-scale linear algebra. Its repeated entry searches have
different runtime costs from the parent's compiled eigensolver.

Tests reconstruct 1D, 2D, and 3D matrices from B and lambda and independently
verify B-transpose B = I. The search floors covariance eigenvalues at `1e-30`
before square roots, preserving the parent's numerical repair rule.

## Follow one generation in run()

1. Decompose covariance C and build scales D_i = sqrt(lambda_i).
2. Sample z with independent standard-normal coordinates; calculate
   `step = B D z` and `candidate = mean + sigma*step` explicitly.
3. Score the offspring, sort their costs, and recombine the best half with
   normalized logarithmic weights.
4. Whiten the weighted step with C^(-1/2), updating the scale evolution path.
5. Update the gated covariance path, then add rank-one and rank-mu terms.
6. Update sigma with an exponential rule and archive the best evaluated point.

The main recurrences, with every constant derived in the parent guide, are:

$$
m'=m+\sigma\sum_iw_iy_i,\qquad
p_\sigma'=(1-c_\sigma)p_\sigma+
\sqrt{c_\sigma(2-c_\sigma)\mu_{\rm eff}}C^{-1/2}\sum_iw_iy_i,
$$

$$
C'=(1-c_1-c_\mu)C+c_1[p_c'p_c'^T+(1-h)c_c(2-c_c)C]
+c_\mu\sum_iw_iy_iy_i^T,
$$

$$
\sigma'=\sigma\exp\left[\frac{c_\sigma}{d_\sigma}
\left(\frac{\|p_\sigma'\|}{\chi_n}-1\right)\right].
$$

All sampled steps refer to the old mean and sigma. Re-centering them on the new
mean would change the covariance information. In the source, outer products are
the visible nested products `path_c[i]*path_c[j]` and `step[i]*step[j]`.

## Run, output, and limits

From the repository root:

```powershell
python -S -B CMA-ES/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -k cma -v
python -B -m unittest discover -s tests -p test_from_scratch.py -k eigensolver -v
```

The default two-dimensional run samples six offspring for 150 generations and
evaluates the initial mean once: 901 objective calls. Output includes best point,
cost, covariance, sigma, and call count. The checked seed-7 run reaches cost below
`1e-10`; tests also check repeatability and monotonically improving archived cost.
That result is not a guarantee for other objectives or seeds.

Applications include moderate-dimensional simulator calibration with interacting
parameters. This teaching version has no bounds, restarts, active covariance
updates, or adaptive termination. It prioritizes visible numerical operations;
use the parent mathematical guide for assumptions, effective parent count,
covariance gates, constant formulas, and interpretation of sampling covariance.

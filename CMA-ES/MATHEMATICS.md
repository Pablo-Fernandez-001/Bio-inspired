# Mathematics of the full-covariance CMA-ES example

The [README](README.md) describes execution and omissions. This is positive-weight,
unconstrained CMA-ES, without active covariance updates, restarts, or automatic
termination. The rules follow the
[author's tutorial](https://arxiv.org/abs/1604.00772); the derivations below
explain their statistical roles and the exact local implementation.
See [shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md) for covariance.

## 1. Derive correlated Gaussian proposals

At generation $t$, sample independent $z_k\sim\mathcal N(0,I_n)$ and set

$$y_k=B D z_k,\quad x_k=m+\sigma y_k,\quad
C=B D^2B^T,\quad B^TB=I.$$

$D$ contains square roots of covariance eigenvalues. From
$\operatorname{Cov}(Az)=A\operatorname{Cov}(z)A^T$, proposals have mean $m$
and actual covariance $\sigma^2 C$. Matrix $C$ determines shape and orientation;
$\sigma$ determines global scale. Eigenvalue four means standard-deviation
scale two along that eigenvector before multiplication by $\sigma$.

For $m=(1,2),C=\operatorname{diag}(4,1),\sigma=.5,z=(1,-1)$, the proposal
is $(2,1.5)$. Its sampling covariance is $\operatorname{diag}(1,.25)$, not $C$.
In `run()`, rows store samples, so the same transform appears as
`z @ (basis * scales).T`. Symmetrization and an eigenvalue floor $10^{-30}$
keep finite-precision sampling usable; this is numerical repair rather than
part of an exact-real-arithmetic proof.

## 2. Weighted recombination and effective sample size

Set $\lambda=4+\lfloor3\ln n\rfloor$, $\mu=\lfloor\lambda/2\rfloor$,
rank candidates by increasing cost, and define

$$\widetilde w_i=\ln(\mu+.5)-\ln i,\quad
w_i=\frac{\widetilde w_i}{\sum_{j=1}^\mu\widetilde w_j},\quad
\mu_{\rm eff}=\frac1{\sum_iw_i^2},$$

$$y_w=\sum_{i=1}^\mu w_i y_{i:\lambda},\qquad m'=m+\sigma y_w.$$

Here $i:\lambda$ denotes rank, not original sample index. Positive weights sum
to one, so the new mean lies in the convex hull of selected candidates.
If hypothetical independent steps have covariance $C$, their weighted average
has covariance $(\sum_iw_i^2)C=C/\mu_{\rm eff}$. This derives the effective
parent count. Equal weights give $\mu_{\rm eff}=\mu$; one dominant weight gives
approximately one. Actual rank-selected steps are biased by selection, which
is precisely the information adaptation tries to exploit.

## 3. Derive the evolution path normalization

Whiten the selected mean step with $C^{-1/2}=B D^{-1}B^T$:
$u=C^{-1/2}y_w$. Under the no-selection reference model, its covariance is
$I/\mu_{\rm eff}$. The scale path update is

$$p_\sigma'=(1-c_\sigma)p_\sigma+
\sqrt{c_\sigma(2-c_\sigma)\mu_{\rm eff}}\,u.$$

Why that square root? For a stationary recurrence $p'=ap+b\xi$ with independent
unit-covariance innovations, covariance satisfies $V=a^2V+b^2I$.
Choosing $b^2=1-a^2=c(2-c)$ makes $V=I$. The extra $\mu_{\rm eff}$ factor
cancels the variance reduction from recombination. Starting at zero instead
gives covariance $[1-(1-c)^ {2t}]I$, yielding the finite-start correction
$\|p_t\|/\sqrt{1-(1-c)^{2t}}$ used by the gate.

Consecutive selected steps in similar directions make the path long; frequent
direction reversals make it short. Whitening separates that length signal from
the current covariance shape.

## 4. Step size compares path length with a Gaussian reference

For $Z\sim\mathcal N(0,I_n)$, polar integration gives

$$\mathbb E\|Z\|=\sqrt2\frac{\Gamma((n+1)/2)}{\Gamma(n/2)}.$$

The code uses approximation
$\chi_n=\sqrt n(1-1/(4n)+1/(21n^2))$. At $n=2$, the exact value is
$\sqrt{\pi/2}\approx1.25331$ and the approximation is $1.25427$.
The update is

$$\sigma'=\sigma\exp\left[\frac{c_\sigma}{d_\sigma}
\left(\frac{\|p_\sigma'\|}{\chi_n}-1\right)\right].$$

The exponential preserves positivity. A longer-than-reference path expands
the step size; a shorter path contracts it. Damping slows adaptation. This is
a designed feedback rule, not the derivative of the objective. Under the
ideal reference its log-step change has zero expectation; the step size itself
need not have zero expected change because exponentiation is nonlinear.

## 5. Covariance adaptation from accumulated and individual directions

The gate suppresses the covariance path when the corrected scale path is large:

$$h_\sigma=\mathbf1\left[
\frac{\|p_\sigma'\|}{\chi_n\sqrt{1-(1-c_\sigma)^{2(t+1)}}}
<1.4+\frac2{n+1}\right],$$

$$p_c'=(1-c_c)p_c+h_\sigma\sqrt{c_c(2-c_c)\mu_{\rm eff}}\,y_w.$$

Then, using steps measured relative to the **old** mean and scale,

$$C'=(1-c_1-c_\mu)C
+c_1[p_c'p_c'^T+(1-h_\sigma)c_c(2-c_c)C]
+c_\mu\sum_{i=1}^\mu w_i y_{i:\lambda}y_{i:\lambda}^T.$$

The rank-one term learns a persistent direction across generations. The rank-mu
term learns directions among the current successful samples. An outer product
$yy^T$ is positive semidefinite since $v^Tyy^Tv=(v^Ty)^2\geq0$; nonnegative
weighted combinations preserve that property. The gate correction compensates
for omitted path variance. Without it, repeatedly closing the gate would shrink
covariance for reasons unrelated to useful selected directions.

The second moment here is deliberately measured about the old distribution
mean. It is not a sample covariance centered on the selected mean: a successful
mean displacement itself is evidence about useful search directions.

## 6. All adaptation constants used by the code

Writing $u=\mu_{\rm eff}$, the implementation chooses

$$c_c=\frac{4+u/n}{n+4+2u/n},\quad
c_\sigma=\frac{u+2}{n+u+5},\quad
c_1=\frac2{(n+1.3)^2+u},$$

$$c_\mu=\min\left(1-c_1,\frac{2(u-2+1/u)}{(n+2)^2+u}\right),\quad
d_\sigma=1+2\max\left(0,\sqrt{\frac{u-1}{n+1}}-1\right)+c_\sigma.$$

These are recommended parameterizations balancing adaptation timescales, not
algebraic consequences of minimizing this particular ellipsoid. Smaller $c$
retains longer memory: $(1-c)^k\approx e^{-ck}$ for small $c$, giving an
effective memory horizon on the order of $1/c$ generations. The population
default likewise trades sampling information against evaluation expense.

## 7. Derive the tilted test landscape

Define $u=(x+y)/\sqrt2$, $v=(x-y)/\sqrt2$ and $f=u^2+100v^2$.
Expansion gives

$$f=50.5x^2-99xy+50.5y^2
=\begin{pmatrix}x&y\end{pmatrix}
\begin{pmatrix}50.5&-49.5\\-49.5&50.5\end{pmatrix}
\begin{pmatrix}x\\y\end{pmatrix}.$$

The matrix has eigenvalues one along $(1,1)/\sqrt2$ and 100 along
$(1,-1)/\sqrt2$. The Hessian is twice that matrix, with condition number 100.
Contours are narrow rotated ellipses. A distribution that learns coordinated
$x,y$ movement can explore along the shallow valley without equally large
changes across its steep direction. This explains why full covariance matters.

The implementation evaluates the initial mean once and $\lambda$ samples per
generation, so $E=1+\lambda G$; its updated means are not separately evaluated.
Dense covariance needs $O(n^2)$ storage and this teaching implementation performs
an $O(n^3)$ eigendecomposition every generation. CMA-ES is useful to study for
moderate-dimensional continuous black-box calibration with interacting variables;
its unconstrained sampling here is not interchangeable with a bounded benchmark.

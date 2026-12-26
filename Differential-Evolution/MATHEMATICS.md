# Mathematics of differential evolution and the food model

The [README](README.md) explains execution and corrected transcription errors. The
derivations here distinguish the intended nutrient objective, the course's
variation rule, and standard DE. See also the
[shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

## 1. Derive nutrient totals by linear aggregation

Let $x_j\geq0$ be grams of food $j$, ordered as chicken, sweet potato, rice,
egg, beans. The script's coefficients form the matrix

$$A=\begin{pmatrix}
.05&.24&.20&.015&.29\\
.23&.02&.026&.13&.095\\
.05&0&.01&.089&.014
\end{pmatrix},\qquad
\begin{pmatrix}C\\P\\L\end{pmatrix}=Ax.$$

For instance, .23 grams of modeled protein per gram of chicken times 100 grams
of chicken contributes 23 grams of protein. Linear addition assumes nutrient
density does not depend on portion size or interactions between ingredients.
These are course coefficients, not a validated nutritional database.

Set $S=C+P+L$. When $S>0$, fractions of **modeled macronutrient mass** are
$q=100Ax/S$. Since $\sum_kq_k=100$, only two of the three ratios are independent.
The target is $t=(55,30,15)$ and the scalar objective is

$$f(x)=\|q-t\|_1=|q_C-55|+|q_P-30|+|q_L-15|.$$

For $x=(100,0,0,0,0)$, $Ax=(5,23,5)$ and $S=33$. Thus
$q=(15.1515,69.6970,15.1515)$ and $f=79.6970$ percentage points.
The denominator is not total food mass: water, fiber, and other material are
absent from $S$. It is also not energy. An approximate energy-share model would
instead normalize $(4C,4P,9L)$, which is a different objective and is not used.

## 2. Consequences of ratio normalization

For any $a>0$, $q(ax)=100aAx/(aS)=q(x)$, so $f(ax)=f(x)$. The current
objective cannot distinguish a tiny dish from a huge one with the same mixture.
An energy target, cost, or fixed total mass would be needed to identify portion
scale. The zero vector is outside the ratio objective's domain because $S=0$.

More structure is visible by writing $s_j=\sum_k A_{kj}$. Then

$$\frac{Ax}{S}=\sum_j\alpha_j\frac{A_{:j}}{s_j},\qquad
\alpha_j=\frac{s_jx_j}{\sum_\ell s_\ell x_\ell},\quad
\alpha_j\geq0,\quad\sum_j\alpha_j=1.$$

Therefore achievable nutrient ratios lie in the convex hull of the individual
foods' normalized nutrient columns. A target outside that hull cannot have zero
error under nonnegative quantities, regardless of optimizer. Exact target
feasibility can also be written $(A-t\mathbf1^TA/100)x=0$, with $x\geq0,S>0$.
This exposes a structured mixing problem; it does not require DE specifically.

## 3. Derive the effect of a difference-vector proposal

Standard DE/rand/1 proposes a donor

$$v=x_{r_1}+F(x_{r_2}-x_{r_3}),$$

using distinct donor indices, normally excluding the target index. Population
differences supply directions and scales already present in the search. If
independent donors have covariance $\Sigma$, then
$\operatorname{Cov}(x_{r_2}-x_{r_3})=2\Sigma$ and its mean is zero. This is a
distributional illustration; finite-population sampling without replacement
introduces dependence. It explains why diversity loss shrinks differential
steps, without claiming a gradient is being computed.

For $A=(2,4), B=(5,1), C=(1,3),F=.8$, the signed donor is $(5.2,2.4)$.
The course instead uses $A+F|B-C|=(5.2,5.6)$ coordinate by coordinate. Taking
absolute values removes the sign symmetry and biases changes upward relative
to the base vector. This is an important variant, not the conventional signed
DE/rand/1 operator. The original formulation is described by
[Storn and Price](https://www.cp.eng.chula.ac.th/~prabhas/teaching/ec/ec2024/paper/storn_price_de.pdf).

## 4. Crossover, replacement, and constraints

Binomial crossover chooses donor coordinate $v_j$ with probability $CR$,
otherwise target $x_j$. Conventional DE also forces a randomly selected
coordinate to come from $v$. The course code omits that forced coordinate;
at $d=5,CR=.5$, $\Pr(\text{no donor coordinate})=(1-.5)^5=1/32$.
With forcing, the expected number of donor-selected coordinates is
$1+(d-1)CR$; without forcing it is $dCR$. Donor-selected coordinates can still
equal target coordinates numerically.

Greedy replacement in this script is
$x_i^{t+1}=u_i$ if $f(u_i)<f(x_i^t)$, otherwise $x_i^t$.
Each retained target cost cannot worsen. The reviewed script creates the whole
next population separately, using old-generation targets and donors. Cached
parent scores avoid repeated evaluation, and every target receives exactly one
trial per generation. The old remove/append traversal has been corrected.

Initialization samples coordinates in $[0,200)$, but mutation does not enforce
that range. Initialization bounds alone are not search constraints. Negative
food quantities invalidate the mixing interpretation; zero $S$ invalidates the
ratio. A constrained implementation must choose a repair, rejection, or feasible
parameterization and explain its effect on proposals. The current evaluator
rejects negative or nonfinite quantities and zero nutrient mass. The course's
absolute-difference proposals preserve nonnegativity from valid nonnegative
parents, but still impose no portion cap. Nested-list donor selection and the
shadowed `sum` name are corrected; all donor individuals are distinct by identity.

## 5. Application and interpretation

DE is appropriate to study for real-valued black-box objectives, including model
parameter calibration and design variables with a well-defined evaluator. Its
population differences do not make categorical indices continuous, nor do they
enforce domain constraints automatically. Here the modeled mass-ratio error is
the quantity optimized; claims about balanced diets, energy requirements, or
unique optimal portions would go beyond that model.

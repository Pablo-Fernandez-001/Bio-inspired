# Mathematics of the MNIST dense network

Read the [README](README.md) for environment and verification limits. These notes
derive the unchanged network computations in the reviewed script. Preprocessing
has offline tests; full training still requires TensorFlow and MNIST, and has
not been rerun in the current environment.
Notation prerequisites are in the [shared foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

## 1. Input representation and trainable dimensions

An image $I\in\{0,\ldots,255\}^{28\times28}$ becomes a vector
$a^{(0)}\in[0,1]^{784}$ with $a^{(0)}_{28r+c}=I_{rc}/255$ for zero-based row
$r$ and column $c$. Division rescales numerical inputs; it does not estimate
statistics from the test set. Flattening preserves pixel values but gives a
dense network no built-in translation invariance or convolutional neighborhood.

For a column-vector convention, layer $\ell$ computes

$$z^{(\ell)}=W^{(\ell)}a^{(\ell-1)}+b^{(\ell)},\qquad
a^{(\ell)}=\phi_\ell(z^{(\ell)}).$$

$W^{(1)}$ has shape $397\times784$, $W^{(2)}$ shape $397\times397$, and
$W^{(3)}$ shape $10\times397$. Keras stores Dense kernels with the transposed
orientation relative to this convention. Each output unit has one bias, giving

$$784(397)+397+397(397)+397+397(10)+10=473631$$

trainable parameters. The choice $397=(784+10)/2$ is a course design heuristic;
there is no theorem deriving the best hidden width from input/output averages.

## 2. Why nonlinear hidden units are necessary

ReLU is $\phi(z)=\max(0,z)$, applied componentwise. If both hidden layers were
linear, composition would reduce to a single affine map:
$W_3(W_2(W_1x+b_1)+b_2)+b_3=\widetilde W x+\widetilde b$.
Nonlinearity lets different input regions activate different linear pathways.
For $z\ne0$, $\phi'(z)=\mathbf1[z>0]$; at zero the derivative is undefined,
and implementations choose a subgradient convention, typically zero.

## 3. Softmax and cross-entropy from a probability model

Ten logits $z_k$ become normalized positive class weights

$$p_k=\frac{e^{z_k}}{\sum_{j=0}^9e^{z_j}}.
\qquad
p_k=\frac{e^{z_k-m}}{\sum_j e^{z_j-m}},\quad m=\max_j z_j.$$

The second equality follows by canceling $e^{-m}$, and avoids large positive
exponents. Adding the same constant to every logit cannot change the prediction.
For one-hot label $y$, the modeled label likelihood is $\prod_kp_k^{y_k}$.
Taking its negative logarithm gives $\ell=-\sum_ky_k\log p_k=-\log p_c$ for
the true class $c$. Over a batch of size $B$, $L=B^{-1}\sum_i\ell_i$.
This is the multinomial likelihood model used by categorical cross-entropy.

For two illustrative classes with logits $(0,\log3)$, $p=(1/4,3/4)$.
If the second class is correct, $\ell=-\log(.75)=.287682$. A confident wrong
prediction produces a larger loss than an uncertain wrong prediction. Accuracy
instead uses $B^{-1}\sum_i\mathbf1[\arg\max_kp_{ik}=c_i]$ and ignores confidence.
Neither score alone establishes calibrated probabilities on new data.

## 4. Derive the output gradient rather than memorize it

Differentiate softmax using the quotient rule:

$$\frac{\partial p_k}{\partial z_j}=p_k(\mathbf1[k=j]-p_j).$$

Then apply the chain rule to cross-entropy:

$$\frac{\partial\ell}{\partial z_j}
=-\sum_k\frac{y_k}{p_k}p_k(\mathbf1[k=j]-p_j)
=-y_j+p_j\sum_ky_k=p_j-y_j.$$

The last step requires $\sum_ky_k=1$. For the two-class example the logit
gradient is $(.25,-.25)$: gradient descent decreases the incorrect logit and
increases the correct one. For a mean batch loss each example contributes its
gradient divided by $B$. Libraries commonly fuse logits and cross-entropy to
avoid explicitly taking a logarithm of a rounded-to-zero probability.

## 5. Derive backpropagation through dense layers

Define $\delta^{(\ell)}=\partial\ell/\partial z^{(\ell)}$ for one example.
For the output, $\delta^{(3)}=p-y$. Since
$z_j^{(\ell)}=\sum_iW_{ji}^{(\ell)}a_i^{(\ell-1)}+b_j^{(\ell)}$,

$$\frac{\partial\ell}{\partial W^{(\ell)}}
=\delta^{(\ell)}(a^{(\ell-1)})^T,\qquad
\frac{\partial\ell}{\partial b^{(\ell)}}=\delta^{(\ell)},$$

$$\delta^{(\ell)}=
((W^{(\ell+1)})^T\delta^{(\ell+1)})\odot\mathbf1[z^{(\ell)}>0]
\quad(\ell=1,2).$$

The matrix transpose collects contributions from every downstream unit; the
Hadamard product $\odot$ applies each ReLU derivative. Average these parameter
gradients over examples in the batch. Autodifferentiation carries out these
chain-rule operations; it does not replace the objective with a different one.

## 6. Adam: moment estimates, their bias, and the parameter step

Let $g_t=\nabla_\theta L_t$. The conventional Adam equations are

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t\odot g_t,$$

$$\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t},\qquad
\theta_{t+1}=\theta_t-\alpha\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

For a constant expected gradient $\mu$ and $m_0=0$, expanding the recurrence
gives $\mathbb E m_t=(1-\beta_1)\mu\sum_{j=0}^{t-1}\beta_1^j
=\mu(1-\beta_1^t)$. Division removes this initialization bias under that
stationary assumption. The same argument applies to the second raw moment.
$v_t$ estimates a squared gradient, not the centered variance. The square-root
denominator rescales each coordinate, while $\epsilon$ avoids a zero denominator.
Moment decay rates and learning rate are algorithm choices; they do not follow
from the cross-entropy derivative. See [Kingma and Ba](https://arxiv.org/abs/1412.6980).

With $g_1=2,\beta_1=.9,\beta_2=.999$, $m_1=.2,v_1=.004$, so
$\hat m_1=2,\hat v_1=4$, and the first scalar step is approximately $-\alpha$.
This is an illustrative calculation, not a report of local framework defaults.
The script requests `optimizer='adam'` without pinning TensorFlow; defaults and
epsilon placement must be checked for the version actually used.

## 7. Batch training, evaluation, and actual application

With 60000 training images and batch size 128, one epoch has
$\lceil60000/128\rceil=469$ updates, assuming the final partial batch is kept.
Fifty epochs give 23450 updates, not fifty. The held-out 10000 images evaluate
generalization; repeatedly choosing architecture from their performance would
turn them into a development set and require a new final test set.

For a new image, repeat shape, scale, polarity, alignment, and background
conventions used by training. The code's resize/grayscale/normalization steps
alone do not guarantee an arbitrary photo matches MNIST's distribution.
The application here is ten-class digit recognition. Unlike the clonal example,
this model learns from many labeled images and outputs a class distribution.

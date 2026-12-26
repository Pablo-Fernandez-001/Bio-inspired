# Dense Neural Network From Scratch

**Course section 4.** The original reference is the
[MNIST notebook](../Bio_inspired_Artificial_Intelligence_Algorithms_Artificial_Neural_Networks.ipynb).

[Current project guide](../README.md) | [Course mathematics](../MATHEMATICS.md) | [Repository guide](../../README.md)

## What is implemented here?

`main.py` implements dense layers, ReLU, stable softmax, cross-entropy,
backpropagation, mini-batch averaging, and Adam with ordinary lists and loops.
There is no NumPy, TensorFlow, Keras, OpenCV, or imported neural-network engine.
`math` supplies elementary functions, and `random` supplies initialization and
shuffling. The parent TensorFlow implementation and notebook remain unchanged.

The course problem remains digit classification: 784 normalized pixels produce
ten class probabilities. Architecture `784 -> 397 -> 397 -> 10` is supported and
is the default when local MNIST data is requested. The executable offline demo
uses `784 -> 12 -> 12 -> 10` and ten synthetic segment glyphs so a first run is
small and requires no dataset. These are different experiments: synthetic
training accuracy is not MNIST test accuracy.

## Representation and forward pass

`Network.sizes` lists layer widths. `weights[layer][neuron]` stores one row of
incoming weights **followed by that neuron's bias**. Appending input 1 converts
the affine operation into one explicit dot product. `forward()` retains each
layer's activation because the backward pass needs those values.

For hidden layer l:

$$
z_j^{(l)}=b_j^{(l)}+\sum_i W_{ji}^{(l)}a_i^{(l-1)},\qquad
a_j^{(l)}=\max(0,z_j^{(l)}).
$$

The final layer uses softmax. With m = max_j z_j:

$$
p_j=\frac{\exp(z_j-m)}{\sum_k\exp(z_k-m)},\qquad
L=(m-z_y)+\log\sum_k\exp(z_k-m).
$$

Subtracting m preserves normalized ratios while avoiding exponential overflow.
The loss formula is the log-sum-exp form of `-log(p_y)`, so it remains usable if
a very small displayed probability rounds to zero. Integer label y implicitly
selects one entry of the one-hot target; constructing a separate one-hot list
would produce the same gradient.

## Backpropagation without an automatic differentiation library

`gradients(inputs, label)` computes every derivative before any weight changes.
For softmax with cross-entropy, the output derivative simplifies to:

$$
\delta_j^{(L)}=p_j-\mathbf1[j=y],\qquad
\frac{\partial L}{\partial W_{ji}^{(l)}}=\delta_j^{(l)}a_i^{(l-1)},\qquad
\frac{\partial L}{\partial b_j^{(l)}}=\delta_j^{(l)}.
$$

Moving backward through a hidden ReLU layer:

$$
\delta_i^{(l)}=\mathbf1[a_i^{(l)}>0]
\sum_j W_{ji}^{(l+1)}\delta_j^{(l+1)}.
$$

The sum applies the chain rule through all outgoing connections. The indicator
is the ReLU derivative; at exactly zero this implementation chooses derivative
zero. Bias gradients appear as the last coordinate in each gradient row.
The test suite compares every parameter derivative of a small network with
`(loss(w+epsilon)-loss(w-epsilon))/(2*epsilon)`.

## Mini-batches and Adam

`fit()` shuffles example indices, averages per-example gradients over the actual
batch length, then makes one `apply_adam()` call. A short final batch is divided
by its own size, not the requested batch size. History records the mean loss
after each completed epoch.

For averaged gradient g at update t:

$$
m_t=0.9m_{t-1}+0.1g_t,\quad v_t=0.999v_{t-1}+0.001g_t^2,
$$

$$
\widehat m_t=\frac{m_t}{1-0.9^t},\quad
\widehat v_t=\frac{v_t}{1-0.999^t},\quad
w_t=w_{t-1}-\eta\frac{\widehat m_t}{\sqrt{\widehat v_t}+10^{-8}}.
$$

First moments smooth direction; second moments scale updates by gradient
magnitude; bias correction compensates for starting both at zero. The first
step is checked independently in the tests. This is the explicit bias-corrected
Adam convention above; framework implementations can place/scale epsilon
differently. He-style Gaussian initialization also differs from Keras defaults.
No claim of identical TensorFlow trajectories is made.

## Run the offline demonstration

From the repository root:

```powershell
python -S -B Artifitial-Neural-Networks/from_scratch/main.py
python -S -B Artifitial-Neural-Networks/from_scratch/main.py --epochs 30 --hidden 16
```

The script prints architecture, per-epoch loss, and **training glyph accuracy**.
There is no held-out synthetic experiment. The default three epochs demonstrate
updates, not a trained digit recognizer; a low initial accuracy is expected.

## Run the actual course problem with local MNIST data

Place these raw IDX files or their `.gz` counterparts in a local folder:

- `train-images-idx3-ubyte` and `train-labels-idx1-ubyte`;
- `t10k-images-idx3-ubyte` and `t10k-labels-idx1-ubyte`.

`load_idx_pair()` checks magic numbers, counts, 28 by 28 dimensions, full file
lengths, and labels. It flattens row-major pixels and divides each by 255.
Compressed input uses the standard-library gzip reader. No download occurs.

For a small real-data run with reduced hidden width:

```powershell
python -S -B Artifitial-Neural-Networks/from_scratch/main.py --mnist-dir C:/data/mnist --limit 32 --epochs 1 --hidden 16
```

To request the course architecture, batch size, 50 epochs, and full splits:

```powershell
python -S -B Artifitial-Neural-Networks/from_scratch/main.py --mnist-dir C:/data/mnist --limit 60000 --epochs 50 --batch-size 128 --hidden 397
```

That full setting is computationally expensive with Python scalar loops and can
use substantial memory. It is an explicit option, not a verified training result.
The local loader reads the first `limit` examples of each split without random
subsampling. Test data never enters `fit()`; test accuracy is reported separately.

## Verification, applications, and limits

```powershell
python -B -m unittest discover -s tests -p test_from_scratch.py -k dense -v
python -B -m unittest discover -s tests -p test_from_scratch.py -k local_mnist -v
```

Checks cover analytical gradients, Adam, loss reduction, malformed inputs, and
synthetic IDX fixtures. A full local MNIST training run has not been performed.
The code deliberately omits image-file decoding/resizing, plots, GPU acceleration,
checkpointing, regularization, and automatic differentiation. For another
classification task, supply finite feature vectors, matching labels, and layer
sizes; choose train/test splits before training. Full derivations and the course
application discussion remain in the parent mathematical guide.

# Artificial Neural Networks: Handwritten Digit Classification

**Mathematical development:** [Derivations, worked calculations, and assumptions](MATHEMATICS.md). Read alongside this guide for the origin of each objective and search rule, its connection to the implementation, and its application limits. Prerequisites: [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

**Origin: course section 4; the learner maintains the transcription.**

[Back to the project guide](../README.md)

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B Artifitial-Neural-Networks/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## The problem

Learn to classify handwritten digit images into ten classes, from 0 through 9.
The example uses MNIST: 60,000 training images and 10,000 test images, each with
28 x 28 grayscale pixels and a digit label.

Here the learned parameters are connection weights and biases. Training adjusts
them using labeled examples. This differs from the clonal notebook, which already
knows a fixed 8 and searches for a matching binary image.

## Files

| File | Purpose |
| --- | --- |
| [main.py](main.py) | Python transcription of loading, preprocessing, training, and prediction |
| [Course notebook](Bio_inspired_Artificial_Intelligence_Algorithms_Artificial_Neural_Networks.ipynb) | Cell-by-cell version, including a Colab single-image example |

## Data preparation: why the shapes change

1. `mnist.load_data()` returns training and test images with their labels. The
   test split is reserved for evaluating images outside the training set.
2. `reshape(..., 28 * 28)` flattens each image into 784 input values. Dense layers
   accept these vectors rather than processing an explicit two-dimensional grid.
3. `astype('float32')` prepares floating-point inputs for the numerical operations.
4. Dividing by `255` maps pixel values from 0–255 to 0–1. It rescales brightness;
   it does not turn grayscale images into binary pixels.
5. `prepare_labels()` turns an integer label into a one-hot vector. For example,
   digit 3 becomes `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`.

The one-hot format matches the ten output units and the chosen
`categorical_crossentropy` loss.

## Network architecture

```text
784 input values -> 397 ReLU units -> 397 ReLU units -> 10 softmax outputs
```

| Component | Why it is used |
| --- | --- |
| `Sequential` | Connects layers in order, with one layer feeding the next |
| `Dense` | Learns weighted connections from every input to each unit in the layer |
| `relu` | Adds a nonlinear transformation so stacked layers can model more than a linear mapping |
| `softmax` | Converts the ten output scores into nonnegative values summing to one |
| `categorical_crossentropy` | Penalizes predictions that assign little probability to the correct label |
| `adam` | Updates weights and biases during training |
| `accuracy` | Reports the fraction of correctly classified images |

The hidden size `397` comes from `(784 + 10) / 2` in the example. That is a
teaching heuristic, not a requirement or proof of the best architecture.

## Training and evaluation

`network.fit(..., batch_size=128, epochs=50)` processes training examples in
batches of up to 128. One epoch is one pass through the training set. Training
repeatedly compares predictions with labels and adjusts parameters to reduce loss.

`history` stores the training metrics. Lower loss means a better value of the
training objective; higher accuracy means more correct training predictions.
Neither alone proves good performance on unseen images. There is no validation
split or early-stopping step configured in this example.

`model.evaluate(test_x, test_y)` reports loss and accuracy on the held-out test
set. `model.predict(test_x[:1])` computes ten outputs for one illustrative image.
`np.argmax(predictions[0])` selects the class index with the largest output for
the first image. For one-hot labels, `np.argmax(ytest[0])` recovers the true class.

Softmax outputs are model scores interpreted as class probabilities; the largest
value does not guarantee that the prediction is correct.

## Running and predicting a separate image

Use a Python environment compatible with the TensorFlow release you install.
The training dependencies are TensorFlow and NumPy. Matplotlib is required for
plots; OpenCV is required only for `--image`. TensorFlow is not pinned or
installed automatically by this refactor.

```powershell
python Artifitial-Neural-Networks/main.py --help
python Artifitial-Neural-Networks/main.py --epochs 1 --no-plot
python Artifitial-Neural-Networks/main.py --image path/to/digit.png
python -B -m unittest discover -s Artifitial-Neural-Networks -v
```

Default training still uses fifty epochs and batches of 128. `--epochs` and
`--batch-size` allow explicit training budgets. MNIST may download on the first
training run. `--image` is optional; no hardcoded `/content/digit.png` is needed.
The image must exist and decode successfully before training begins.

`load_image()` loads grayscale pixels, resizes to 28 by 28, and calls the same
`prepare_images()` used for MNIST. Its result has shape `(1,784)` and float32
values in [0,1]. Foreground polarity, placement, and background still need to
match the training distribution; resizing alone does not provide that match.

## Function boundaries and checked behavior

| Function | Responsibility |
| --- | --- |
| `prepare_images(images)` | Validate raw batches, flatten, and normalize |
| `prepare_labels(labels)` | Validate digit labels and produce ten-column one-hot arrays |
| `build_model()` | Build and compile the unchanged dense architecture |
| `load_image(path)` | Validate and preprocess an optional external image |
| `run(epochs, batch_size, seed)` | Load MNIST, train, evaluate, and return model and diagnostics |
| `plot_results(result)` | Display training curves and a correctly paired example/label |
| `main()` | Parse command-line arguments and print results |

Importing the module only requires NumPy: it does not download MNIST, initialize
TensorFlow, train a network, or open figures. TensorFlow and plotting imports
occur at their execution boundaries. `keras.Input` and `tensorflow.keras`
replace mixed/legacy Keras imports; NumPy implements the same one-hot encoding
without `np_utils`. The invalid NumPy attribute, reshape-method indexing, and
mismatched example label are corrected. See the
[official Sequential documentation](https://www.tensorflow.org/api_docs/python/tf/keras/Sequential)
and [seed utility](https://keras.io/api/utils/python_utils/).

Offline tests verify shapes, labels, pixel scaling, invalid input, and image
loading. A real model-construction and one-batch training test runs when
TensorFlow is installed and is explicitly skipped otherwise. No full MNIST
training result is claimed for this refactor because the current environment
does not contain TensorFlow. The original notebook remains unchanged.

## The equations behind each stage

### Pixel scaling and one-hot labels

For pixel value `v` and digit label `k`:

```text
x_j = v_j / 255
y_c = 1 if c == k, otherwise 0, for c in {0, ..., 9}
```

A pixel of 128 becomes approximately `0.502`. The label 3 activates output
position 3 in a ten-element vector. This is the role of normalization and
`prepare_labels()`; the original label is not divided by 255.

### Dense layers and ReLU

Each neuron computes a weighted sum plus a bias, followed by an activation:

```text
z_j = sum_i W[j,i]*a_i + b_j
a_j = ReLU(z_j) = max(0, z_j)
```

`a_i` is an input or a previous-layer activation, `W[j,i]` is its connection
weight, and `b_j` shifts the threshold. For inputs `[0.2,0.8]`, weights
`[0.5,-0.25]`, and bias `0.1`, the weighted sum is `0.1-0.2+0.1=0` and
ReLU returns `0`. Changing the bias to `0.3` makes the activation `0.2`.

The first hidden layer computes 397 such outputs from 784 pixels; the next
computes 397 outputs from those 397 values. ReLU makes the composition nonlinear.
Without nonlinear activations, stacking affine dense layers still produces
only a single affine mapping.

With a bias per unit, a dense layer has `(inputs+1)*outputs` trainable parameters:

```text
first layer:  (784+1)*397 = 311645
second layer: (397+1)*397 = 158006
output layer: (397+1)*10  =   3980
total:                       473631
```

The architecture fixes these connections before training; it is the numerical
parameters that change. NEAT instead allows structural changes during evolution.

### Softmax and choosing a class

For the ten output scores (logits) `z_c`:

```text
p_c = exp(z_c) / sum_k exp(z_k)
predicted_class = argmax_c p_c
```

For an illustrative three-class vector `[0,1,2]`, softmax is approximately
`[0.090,0.245,0.665]`, so class index 2 wins. The actual model uses ten classes.
For stable computation, subtracting `max(z)` from every logit before exponentiation
gives the same probabilities without unnecessary overflow.

### Cross-entropy loss

For a batch of `B` examples and one-hot targets:

```text
L = -(1/B) * sum_n sum_c y[n,c] * log(p[n,c])
```

Only the correct class contributes for each example. If its predicted
probability is `0.8`, the single-example loss is `-log(0.8)=0.223`, approximately.
If it is `0.1`, the loss is `2.303`. The logarithm rewards assigning probability
to the correct class even when the final winning class has not changed.

For one example, the derivative of softmax cross-entropy with respect to a logit
is `p_c-y_c`. For a batch mean, each example's contribution is scaled by `1/B`.
Backpropagation uses the chain rule to propagate those derivatives through the
dense layers. ReLU passes a derivative of 1 for positive preactivations and 0
for negative ones; its value at exactly zero requires a convention.

For a dense layer with previous activations `a_prev` and error signal `delta`:

```text
gradient_W[j,i] = delta_j * a_prev_i
gradient_b[j] = delta_j
delta_prev_i = (sum_j W[j,i]*delta_j) * ReLU_derivative(z_prev_i)
```

The output starts with `delta = p-y` for a single example; hidden layers
propagate that error backward using their weights and activation derivatives.
Batch gradients average the contributions. The framework computes these values
internally during `fit()`; the script does not manually implement derivatives.

### Weight updates and Adam

Basic gradient descent would use `w_next = w - learning_rate * gradient`.
The configured optimizer is Adam, which keeps moving averages of the gradient
and its square, for each parameter:

```text
g_t = gradient of the current batch loss
m_t = beta1*m_(t-1) + (1-beta1)*g_t
v_t = beta2*v_(t-1) + (1-beta2)*g_t^2
m_hat = m_t / (1-beta1^t)
v_hat = v_t / (1-beta2^t)
w_next = w - learning_rate*m_hat / (sqrt(v_hat)+epsilon)
```

This is the standard mathematical presentation. `m` smooths gradient direction;
`v` tracks its squared scale; the hats correct initialization bias; `epsilon`
stabilizes division. Framework implementations may arrange epsilon or bias
correction differently. The script passes `'adam'` without setting its numerical
hyperparameters, so those come from its installed framework version.

### Accuracy and training work

```text
accuracy = number of correct argmax predictions / number of evaluated images
training batches per epoch = ceil(60000/128) = 469
```

At 50 epochs this is 23,450 training batches. Accuracy is different from loss:
two models can choose the same classes but assign different probabilities and
therefore have different loss. A high training accuracy with much lower held-out
accuracy suggests poor generalization.

## Applications and adapting the example

A dense classifier can serve as a small baseline for fixed-size feature vectors,
simple digit images, or other labeled patterns. For another task, define its
input representation, number of classes, label encoding, and evaluation split
together. Changing only the number of output units is insufficient if the
images or labels are still prepared for MNIST.

For an image problem, spatial structure and preprocessing matter. A convolutional
model is an alternative when local image patterns should be shared across
positions; this repository's example flattens those positions instead.

Keep training, validation, and test roles separate when extending the experiment:
training adjusts weights, validation guides model choices, and a final test
estimates performance after those choices. Repeatedly tuning on the test results
turns that split into part of development and weakens its value as an independent
check. The current example has training and test sets but no validation setup.

## Follow one complete prediction

Take one 28 x 28 image, flatten and scale it to 784 values, compute both ReLU
hidden layers, compute ten logits, apply softmax, and take the largest position.
During training only, compare that output with the one-hot label and update
weights using gradients. During prediction, weights stay fixed; no labels or
optimizer steps are needed.

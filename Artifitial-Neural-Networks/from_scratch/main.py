"""Dense digit classifier: explicit forward pass, backpropagation, and Adam.

CASE STUDY: map 784 normalized grayscale pixels to ten digit probabilities.
The course architecture is 784 -> 397 -> 397 -> 10, with ReLU and softmax.
Default execution uses tiny synthetic glyphs and smaller layers for offline study;
--mnist-dir uses local MNIST IDX data and defaults to the course architecture.
"""

import argparse
import gzip
import math
from pathlib import Path
import random
import struct


class Network:
    def __init__(self, sizes, seed=7):
        if len(sizes) < 2 or any(not isinstance(n, int) or n < 1 for n in sizes):
            raise ValueError("Provide at least input/output layers with positive integer sizes.")
        self.sizes = list(sizes)
        rng = random.Random(seed)
        # The last coordinate in each row is a bias, multiplied by constant input 1.
        self.weights = [[[rng.gauss(0, math.sqrt(2 / inputs)) for _ in range(inputs)] + [0.0]
                         for _ in range(outputs)] for inputs, outputs in zip(sizes, sizes[1:])]
        self.first = self.zeros()
        self.second = self.zeros()
        self.updates = 0

    def zeros(self):
        return [[[0.0] * len(row) for row in layer] for layer in self.weights]

    def forward(self, inputs):
        if len(inputs) != self.sizes[0] or any(not math.isfinite(x) for x in inputs):
            raise ValueError("Input length must match the network and contain finite values.")
        activations = [list(inputs)]
        for index, layer in enumerate(self.weights):
            previous = activations[-1] + [1.0]
            logits = [math.fsum(w*x for w, x in zip(row, previous)) for row in layer]
            if any(not math.isfinite(x) for x in logits):
                raise ArithmeticError("Network activations overflowed; rescale inputs or learning rate.")
            if index == len(self.weights) - 1:
                maximum = max(logits)
                exponentials = [math.exp(x - maximum) for x in logits]
                total = math.fsum(exponentials)
                activations.append([x / total for x in exponentials])
            else:
                activations.append([max(0.0, x) for x in logits])
        return activations, logits

    def predict(self, inputs):
        return self.forward(inputs)[0][-1]

    def check_label(self, label):
        if not isinstance(label, int) or not 0 <= label < self.sizes[-1]:
            raise ValueError("Label must be an integer output-class index.")

    def loss(self, inputs, label):
        self.check_label(label)
        _, logits = self.forward(inputs)
        maximum = max(logits)
        # Log-sum-exp computes cross-entropy even when a probability underflows to zero.
        return maximum - logits[label] + math.log(math.fsum(math.exp(x - maximum) for x in logits))

    def gradients(self, inputs, label):
        self.check_label(label)
        activations, logits = self.forward(inputs)
        maximum = max(logits)
        loss = maximum - logits[label] + math.log(math.fsum(math.exp(x - maximum) for x in logits))
        delta = activations[-1][:]
        delta[label] -= 1.0  # Softmax plus cross-entropy simplifies to p - one_hot(label).
        gradients = self.zeros()
        for layer in range(len(self.weights) - 1, -1, -1):
            previous = activations[layer] + [1.0]
            gradients[layer] = [[error*x for x in previous] for error in delta]
            if layer:
                delta = [math.fsum(self.weights[layer][j][i]*delta[j] for j in range(len(delta)))
                         * float(activations[layer][i] > 0) for i in range(self.sizes[layer])]
        return loss, gradients

    def apply_adam(self, gradients, rate=0.001):
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("Learning rate must be finite and positive.")
        if (len(gradients) != len(self.weights)
                or any(len(g) != len(w) for g, w in zip(gradients, self.weights))
                or any(len(g) != len(w) or any(not math.isfinite(x) for x in g)
                       for gl, wl in zip(gradients, self.weights) for g, w in zip(gl, wl))):
            raise ValueError("Gradients must be finite and match every parameter.")
        self.updates += 1
        for layer, rows in enumerate(self.weights):
            for j, row in enumerate(rows):
                for i in range(len(row)):
                    gradient = gradients[layer][j][i]
                    m = self.first[layer][j][i] = 0.9*self.first[layer][j][i] + 0.1*gradient
                    v = self.second[layer][j][i] = 0.999*self.second[layer][j][i] + 0.001*gradient**2
                    corrected_m = m / (1 - 0.9**self.updates)
                    corrected_v = v / (1 - 0.999**self.updates)
                    row[i] -= rate*corrected_m / (math.sqrt(corrected_v) + 1e-8)

    def fit(self, data, epochs=3, batch_size=128, rate=0.001, seed=7):
        if (not data or not isinstance(epochs, int) or epochs < 1
                or not isinstance(batch_size, int) or batch_size < 1
                or not math.isfinite(rate) or rate <= 0):
            raise ValueError("Use nonempty data, positive integer counts, and a positive learning rate.")
        for inputs, label in data:
            self.check_label(label)
            if len(inputs) != self.sizes[0] or any(not math.isfinite(x) for x in inputs):
                raise ValueError("All training inputs must be finite and match the input layer.")
        rng, order, history = random.Random(seed), list(range(len(data))), []
        for _ in range(epochs):
            rng.shuffle(order)
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                average = self.zeros()
                for index in batch:
                    _, gradient = self.gradients(*data[index])
                    for layer, rows in enumerate(average):
                        for j, row in enumerate(rows):
                            for i in range(len(row)):
                                row[i] += gradient[layer][j][i] / len(batch)
                self.apply_adam(average, rate)
            history.append(math.fsum(self.loss(x, y) for x, y in data) / len(data))
        return history


def load_idx_pair(image_path, label_path, limit=128):
    """Read local raw/gzip MNIST files; never download data implicitly."""
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Limit must be a positive integer.")

    def read(path):
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as stream:
            return stream.read()

    images, labels = read(image_path), read(label_path)
    if len(images) < 16 or len(labels) < 8:
        raise ValueError("IDX header is truncated.")
    magic, count, rows, columns = struct.unpack(">IIII", images[:16])
    label_magic, label_count = struct.unpack(">II", labels[:8])
    if (magic != 2051 or label_magic != 2049 or count < 1 or count != label_count
            or (rows, columns) != (28, 28)
            or len(images) != 16 + count*784 or len(labels) != 8 + count):
        raise ValueError("Expected matching complete MNIST IDX images and labels.")
    if any(label > 9 for label in labels[8:]):
        raise ValueError("MNIST labels must be digits 0 through 9.")
    return [([pixel / 255 for pixel in images[16 + i*784:16 + (i+1)*784]], labels[8+i])
            for i in range(min(limit, count))]


def demonstration_data():
    # Synthetic segment glyphs make an offline check possible; they are not MNIST.
    patterns = ("1110111", "0010010", "1011101", "1011011", "0111010",
                "1101011", "1101111", "1010010", "1111111", "1111011")
    segments = ((3, 5, 3, 15), (5, 13, 3, 5), (5, 13, 13, 15),
                (13, 15, 3, 15), (15, 23, 3, 5), (15, 23, 13, 15), (23, 25, 3, 15))
    data = []
    for label, pattern in enumerate(patterns):
        pixels = [0.0]*784
        for enabled, (top, bottom, left, right) in zip(pattern, segments):
            if enabled == "1":
                for row in range(top, bottom):
                    for column in range(left, right):
                        pixels[row*28 + column] = 1.0
        data.append((pixels, label))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mnist-dir", type=Path, help="Directory containing local train/t10k IDX files.")
    parser.add_argument("--limit", type=int, default=128, help="Maximum examples per MNIST split.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, help="Width of both hidden layers; MNIST default is 397.")
    args = parser.parse_args()
    if args.mnist_dir:
        def local(name):
            path = args.mnist_dir / name
            return path if path.is_file() else path.with_name(name + ".gz")
        train = load_idx_pair(local("train-images-idx3-ubyte"), local("train-labels-idx1-ubyte"), args.limit)
        test = load_idx_pair(local("t10k-images-idx3-ubyte"), local("t10k-labels-idx1-ubyte"), args.limit)
        hidden = 397 if args.hidden is None else args.hidden
        print("Local MNIST subsets; test examples are not used for fitting.")
    else:
        train, test = demonstration_data(), None
        hidden = 12 if args.hidden is None else args.hidden
        print("Synthetic glyph demonstration only; no MNIST/generalization claim.")
    network = Network([784, hidden, hidden, 10])
    history = network.fit(train, epochs=args.epochs, batch_size=args.batch_size)
    print("Architecture:", network.sizes)
    print("Training loss by epoch:", history)
    evaluation = test if test is not None else train
    correct = sum(max(range(10), key=network.predict(x).__getitem__) == y for x, y in evaluation)
    print(f"{'Test' if test is not None else 'Training glyph'} accuracy: {correct}/{len(evaluation)}")


if __name__ == "__main__":
    main()

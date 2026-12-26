"""MNIST dense classifier with reusable preprocessing and explicit execution.

Architecture, one-hot labels, loss, batch size, and default epochs follow the
course. TensorFlow is imported only when building or training the network.
"""

# CASE STUDY: CLASSIFY HANDWRITTEN DIGITS WITH A DENSE NETWORK
#
# PROBLEM AND INPUTS
# MNIST contains 60,000 training and 10,000 held-out test images.
# Each input is a 28 x 28 grayscale image with an integer label from 0 to 9.
# Learn the relation between pixels and labels; the correct label is available
# during training, but predictions must work without receiving that label.
#
# DEFAULT TRAINING PARAMETERS
# Architecture: 784 inputs -> 397 ReLU -> 397 ReLU -> 10 softmax outputs.
# Loss: categorical cross-entropy; optimizer: Adam.
# Batch size: 128; epochs: 50; random seed: 7.
# Training requires TensorFlow; the first MNIST load may download the data.
#
# INPUT AND OUTPUT FORMATS
# Raw batch: (N, 28, 28), with pixel values in [0, 255].
# Prepared batch: (N, 784), float32 pixels divided by 255.
# Example pixel: 128 becomes approximately 0.502.
# Label 3 becomes [0, 0, 0, 1, 0, 0, 0, 0, 0, 0].
# One prediction is a vector of ten probabilities; argmax selects its class.
# An optional --image file uses the same grayscale/resize/normalization steps.
#
# OBJECTIVE AND EXPECTED RESULT
# Minimize training loss, then measure loss and accuracy on the test split.
# Output includes test metrics, a labeled example, and optional training plots.
# The test set is not used for fitting. A custom image still needs appropriate
# foreground/background, placement, and scale to resemble the training data.

import argparse
from pathlib import Path

import numpy as np


IMAGE_SHAPE = (28, 28)
INPUT_SIZE = 784
NUM_CLASSES = 10
HIDDEN_UNITS = 397


def prepare_images(images):
    """Flatten raw grayscale batches and apply the same scaling at inference."""
    images = np.asarray(images)
    if (images.ndim != 3 or images.shape[1:] != IMAGE_SHAPE or len(images) == 0
            or not np.all(np.isfinite(images)) or np.any(images < 0) or np.any(images > 255)):
        raise ValueError("Images must have shape (N, 28, 28) and finite raw pixels in [0, 255].")
    return images.astype(np.float32).reshape(len(images), INPUT_SIZE) / np.float32(255)


def prepare_labels(labels):
    labels = np.asarray(labels)
    if (labels.ndim != 1 or labels.size == 0 or not np.all(np.isfinite(labels))
            or np.any(labels < 0) or np.any(labels >= NUM_CLASSES)
            or np.any(labels != np.floor(labels))):
        raise ValueError("Labels must be a nonempty vector of integer digit classes 0 through 9.")
    # Always reserve ten columns, even when a small batch omits some classes.
    return np.eye(NUM_CLASSES, dtype=np.float32)[labels.astype(np.int64)]


def build_model():
    from tensorflow import keras

    model = keras.Sequential([
        keras.Input(shape=(INPUT_SIZE,)),
        keras.layers.Dense(HIDDEN_UNITS, activation="relu"),
        keras.layers.Dense(HIDDEN_UNITS, activation="relu"),
        keras.layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def load_image(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"The file cannot be decoded as an image: {path}")
    image = cv2.resize(image, IMAGE_SHAPE, interpolation=cv2.INTER_AREA)
    return prepare_images(image[np.newaxis, ...])


def run(epochs=50, batch_size=128, seed=7):
    if (not isinstance(epochs, int) or epochs < 1
            or not isinstance(batch_size, int) or batch_size < 1):
        raise ValueError("Epochs and batch size must be positive integers.")
    from tensorflow import keras

    keras.utils.set_random_seed(seed)
    (train_images, train_labels), (test_images, test_labels) = keras.datasets.mnist.load_data()
    train_x, test_x = prepare_images(train_images), prepare_images(test_images)
    train_y, test_y = prepare_labels(train_labels), prepare_labels(test_labels)
    model = build_model()
    history = model.fit(train_x, train_y, batch_size=batch_size, epochs=epochs)
    test_loss, test_accuracy = model.evaluate(test_x, test_y, verbose=0)
    # Only one illustrative prediction is needed; evaluation already covers the full test set.
    probabilities = model.predict(test_x[:1], verbose=0)[0]
    return {"model": model, "history": history.history,
            "test_loss": float(test_loss), "test_accuracy": float(test_accuracy),
            "example_image": test_images[0], "expected_label": int(test_labels[0]),
            "predicted_label": int(np.argmax(probabilities)), "probabilities": probabilities}


def plot_results(result):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2)
    for axis, metric in zip(axes, ("loss", "accuracy")):
        axis.plot(range(1, len(result["history"][metric]) + 1), result["history"][metric])
        axis.set(xlabel="Epoch", ylabel=metric.capitalize(), title=f"Training {metric}")
    figure.tight_layout()
    figure, axis = plt.subplots()
    axis.imshow(result["example_image"], cmap="gray", vmin=0, vmax=255)
    axis.set_title(f"Expected: {result['expected_label']}; predicted: {result['predicted_label']}")
    axis.axis("off")
    figure.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Train the course's 784 -> 397 -> 397 -> 10 MNIST network.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50).")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size (default: 128).")
    parser.add_argument("--image", type=Path, help="Optional grayscale digit image to classify after training.")
    parser.add_argument("--no-plot", action="store_true", help="Print results without opening figures.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")
    image = load_image(args.image) if args.image else None
    try:
        result = run(epochs=args.epochs, batch_size=args.batch_size)
    except ModuleNotFoundError as error:
        if error.name != "tensorflow":
            raise
        parser.exit(1, "TensorFlow is required for training. Install it in a compatible Python environment.\n")
    print(f"Test loss: {result['test_loss']:.6f}; test accuracy: {result['test_accuracy']:.2%}")
    print(f"First test digit: expected {result['expected_label']}, predicted {result['predicted_label']}")
    if image is not None:
        probabilities = result["model"].predict(image, verbose=0)[0]
        print(f"External image: {args.image}; predicted digit: {int(np.argmax(probabilities))}")
    if not args.no_plot:
        plot_results(result)


if __name__ == "__main__":
    main()

# Independent teaching version; standard library only. See README.md.
"""Binary negative selection: detect patterns unlike the notebook's digit 8.

1. Define self patterns.
2. Generate detectors and discard those that recognize any self pattern.
3. Use the surviving detectors to detect nonself patterns.

Educational adaptation using Hamming distance instead of r-contiguous matching:
https://www.cs.unm.edu/~forrest/publications/virus.pdf
No alarm does NOT guarantee that the pattern is an 8: coverage has gaps,
and the radius controls sensitivity.
"""

# CASE STUDY: DETECT NONSELF PATTERNS RELATIVE TO A KNOWN DIGIT 8
#
# PROBLEM AND INPUTS
# The same 11 x 11 binary digit 8 as the clonal example is the known self pattern.
# Only normal/self examples define which detectors must be rejected.
# Test inputs are the clean 8, a copy with three flipped pixels, a random image,
# and a fully inverted 8. Each is represented by 121 binary pixels.
#
# DEFAULT PARAMETERS
# Generate 80 detectors; Hamming recognition radius: 55 pixels.
# Allow at most 10,000 generation attempts; the demo uses random seed 7.
# Accept a detector only when its distance from EVERY self pattern exceeds 55.
#
# DATA FORMATS
#     self_patterns = [binary_image_of_length_121]
#     detectors = [detector_0, detector_1, ...]
# Each detector is another 121-bit list, not a predicted class label.
# Samples are paired with a human-readable label for printing.
#
# DECISION AND EXPECTED RESULT
# Flag an anomaly when any detector is within 55 mismatches of the sample.
# The exact stored self image cannot be recognized by an accepted detector.
# Other inputs may or may not trigger an alarm, depending on detector coverage.
# Output lists an alarm/no-alarm decision for each sample.
# This is novelty detection, not optimizing affinity or learning all ten digits.

import random


# The same 11 x 11 antigen as in the clonal selection notebook.
# Each character is a pixel (0 or 1); the loops flatten the rows into 121 bits.
number = [int(bit) for row in (
    "00000000000", "00011111000", "00100000100", "00100000100",
    "00100000100", "00011111000", "00100000100", "00100000100",
    "00100000100", "00011111000", "00000000000",
) for bit in row]


def distance(first, second):
    """Number of differing positions; smaller distance means higher affinity."""
    # Each mismatch adds 1. strict=True catches patterns with different lengths.
    return sum(a != b for a, b in zip(first, second, strict=True))


def antibody(size):
    # Start with a random pattern because we do not know nonself patterns yet.
    return [random.randint(0, 1) for _ in range(size)]


def generate_detectors(self_patterns, quant=80, radius=55, max_attempts=10000):
    """A detector survives only if it recognizes NONE of the self patterns."""
    # quant is the desired number of detectors; radius is the allowed mismatch count.
    # These defaults are demo settings, not fixed rules of negative selection.
    if not self_patterns or not self_patterns[0]:
        raise ValueError("At least one nonempty self pattern is required.")
    size = len(self_patterns[0])
    if any(len(pattern) != size for pattern in self_patterns):
        raise ValueError("Patterns must have the same length.")
    if not 0 <= radius <= size or quant < 1 or max_attempts < 1:
        raise ValueError("Check the radius, detector count, and attempt limit.")
    detectors = []
    # Limit attempts so an impossible request cannot keep searching forever.
    for _ in range(max_attempts):
        candidate = antibody(size)
        # Avoid duplicates and reject candidates close to ANY known self pattern.
        # all(...) requires the candidate to be far from every self pattern.
        if candidate not in detectors and all(
            distance(candidate, own) > radius for own in self_patterns
        ):
            detectors.append(candidate)
            if len(detectors) == quant:
                return detectors
    raise ValueError("Not enough detectors were generated; check the parameters.")


def is_anomaly(sample, detectors, radius=55):
    # One matching detector is enough for an alarm. Use the training radius here too.
    # The sample is compared with detectors, not directly with the reference 8.
    return any(distance(sample, detector) <= radius for detector in detectors)


def main():
    # A fixed seed makes the random choices repeatable while studying the example.
    random.seed(7)
    # Only the clean 8 is used for training; altered patterns are test samples.
    detectors = generate_detectors([number])
    # Copy the list so changing test pixels does not change the training pattern.
    slightly_changed = number[:]
    # sample(...) picks 3 different positions; 1 - bit swaps 0 and 1.
    for index in random.sample(range(len(number)), 3):
        slightly_changed[index] = 1 - slightly_changed[index]
    samples = [
        ("Original 8", number),
        ("8 with 3 altered pixels", slightly_changed),
        ("Random pattern", antibody(len(number))),
        ("8 with all pixels inverted", [1 - bit for bit in number]),
    ]
    # The original checks self protection; the other samples explore detection limits.
    print(f"Negative selection: {len(detectors)} detectors, radius = 55/121")
    for label, sample in samples:
        result = "anomaly detected" if is_anomaly(sample, detectors) else "no alarm"
        print(f"{label}: {result}")


if __name__ == "__main__":
    # Run the demo only when this file is executed, not when tests import it.
    main()

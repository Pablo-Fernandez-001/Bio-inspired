# Independent teaching version; standard library only. See README.md.
"""Dendritic cell algorithm (DCA): context of patterns related to digit 8.

1. Receive antigen identifiers and PAMP, danger, and safe signals.
2. Accumulate signals and antigens in cells with different migration thresholds.
3. Upon migration, present antigens in a mature or semimature context.
4. Calculate MCAV: mature presentations / total presentations per antigen.

Signals in this EXAMPLE are synthetic: they are derived from distance to the 8.
This therefore demonstrates neither independent learning nor a general classifier.
Weights are chosen for teaching; the optional inflammatory signal is omitted.
Reference: Greensmith, Aickelin, and Cayzer, Introducing Dendritic Cells as a
Novel Immune-Inspired Algorithm for Anomaly Detection.
https://doi.org/10.1007/11536444_12
"""

# CASE STUDY: ASSIGN NORMAL/DANGEROUS CONTEXT TO AN ANTIGEN STREAM
#
# PROBLEM AND INPUTS
# Observe the clean binary 8, a version with three flipped pixels, and an inverted
# version. Each pattern is repeated twenty times, giving sixty stream records.
# An antigen ID identifies the observed pattern; separate signals describe context.
# The synthetic adapter uses mismatch fraction d relative to the known clean 8:
#     PAMP = max(0, 2*d-1); danger = d; safe = 1-d.
#
# DEFAULT PARAMETERS
# Ten cells; independent migration thresholds uniformly drawn from 3 to 10.
# The demo uses random seed 7 and classifies MCAV > 0.5 as anomalous.
# Per-observation accumulation:
#     costimulation += 2*PAMP + danger + 2*safe
#     mature        += 2*PAMP + danger - 3*safe
#     semimature    += 3*safe
#
# STREAM AND RESULT FORMATS
#     (antigen_id, PAMP, danger, safe)
# Example clean record: ("Original 8", 0.0, 0.0, 1.0).
# Example inverted record: ("Inverted 8", 1.0, 1.0, 0.0).
# When a cell migrates, all IDs it collected receive that window's context.
# The result maps each antigen ID to its mature-context fraction (MCAV).
#
# DECISION AND EXPECTED RESULT
# MCAV = mature presentations / total presentations for that identifier.
# Print the fraction and the threshold-based normal/anomalous decision.
# Mixed windows and shared streams correlate votes: MCAV is not a calibrated
# anomaly probability. Signals already encode similarity to the clean target;
# this demonstrates context aggregation, not independent image learning.

import random


# Flatten the notebook's 11 x 11 reference image into a list of 121 binary pixels.
number = [int(bit) for row in (
    "00000000000", "00011111000", "00100000100", "00100000100",
    "00100000100", "00011111000", "00100000100", "00100000100",
    "00100000100", "00011111000", "00000000000",
) for bit in row]


def signals(sample, reference):
    """Demo adapter; the DCA receives signals rather than comparing images."""
    # Divide mismatches by image size: 0 means identical and 1 means fully inverted.
    difference = sum(a != b for a, b in zip(sample, reference, strict=True)) / len(reference)
    # PAMP (pathogen-associated molecular pattern) represents strong danger evidence.
    # Here it stays at 0 until more than half the pixels differ from the reference.
    pamp = max(0, 2 * difference - 1)  # Strong evidence of alteration.
    # More differences increase danger; more matching pixels increase safety.
    danger = difference
    safe = 1 - difference
    return pamp, danger, safe


def new_cell():
    # Each cell stores signal totals and the antigen IDs observed during its life.
    # CSM (costimulatory signal) acts as a collection clock, not an anomaly score.
    # Different thresholds let cells collect evidence over different time windows.
    return {"threshold": random.uniform(3, 10), "csm": 0,
            "mature": 0, "semi": 0, "antigens": []}


def present(cell, totals):
    """All collected antigens share this cell's context."""
    # Mature means dangerous context (1); semimature means safe context (0).
    # Compare accumulated evidence, rather than judging only the last observation.
    context = int(cell["mature"] > cell["semi"])
    for antigen in cell["antigens"]:
        # Store [mature presentations, total presentations] for each antigen ID.
        # Repeated IDs count again because these are repeated observations.
        counts = totals.setdefault(antigen, [0, 0])
        counts[0] += context
        counts[1] += 1


def dendritic_algorithm(stream, cell_count=10):
    """The stream contains (identifier, PAMP, danger, safe) tuples."""
    if cell_count < 1:
        raise ValueError("At least one cell is required.")
    # Ten cells provide several collection windows; this is an adjustable demo size.
    cells = [new_cell() for _ in range(cell_count)]
    totals = {}
    for antigen, pamp, danger, safe in stream:
        if not all(0 <= value <= 1 for value in (pamp, danger, safe)):
            raise ValueError("Signals must be between 0 and 1.")
        for index, cell in enumerate(cells):
            # The ID tracks what was observed; the signals determine its context.
            cell["antigens"].append(antigen)
            # All three signals advance the clock: safe cells must migrate too.
            cell["csm"] += 2 * pamp + danger + 2 * safe
            # Danger raises mature evidence, while safe signals reduce it.
            # The weights below are demo choices, not learned parameters.
            cell["mature"] += 2 * pamp + danger - 3 * safe
            # Safe signals also build evidence for the semimature (safe) state.
            cell["semi"] += 3 * safe
            if cell["csm"] >= cell["threshold"]:
                # Migration ends this cell's collection window and records its votes.
                present(cell, totals)
                # Replace it with a fresh cell so collection can continue.
                cells[index] = new_cell()
    # Finite-stream convention: also present the remaining cells.
    # In a continuous stream, they would accumulate until reaching their threshold.
    for cell in cells:
        present(cell, totals)
    # MCAV is the fraction of presentations with mature context, from 0 to 1.
    # It summarizes votes; it is not a calibrated probability of an anomaly.
    return {antigen: mature / total for antigen, (mature, total) in totals.items()}


def main():
    # Keep the experiment repeatable while exploring the signal calculations.
    random.seed(7)
    # Copy the reference before flipping 3 distinct pixels, leaving it unchanged.
    slightly_changed = number[:]
    for index in random.sample(range(len(number)), 3):
        slightly_changed[index] = 1 - slightly_changed[index]
    samples = [
        ("Original 8", number),
        ("8 with 3 altered pixels", slightly_changed),
        ("8 with all pixels inverted", [1 - bit for bit in number]),
    ]
    # Temporal blocks: each pattern is observed repeatedly in the stream.
    # Twenty observations let cells accumulate signals and migrate multiple times.
    # * unpacks the three signal values beside the label into a four-item tuple.
    stream = [(label, *signals(sample, number))
              for label, sample in samples for _ in range(20)]
    scores = dendritic_algorithm(stream)
    print("Dendritic cells: MCAV and context (threshold = 0.5)")
    for label, score in scores.items():
        # A score above 0.5 means a majority of presentations had mature context.
        # This decision threshold is a demo choice and can be adjusted.
        context = "anomalous" if score > 0.5 else "normal"
        print(f"{label}: MCAV = {score:.2f}, context: {context}")


if __name__ == "__main__":
    # Allow tests to import the functions without running the demo.
    main()

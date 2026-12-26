# Independent teaching version; standard library only. See README.md.
"""Binary immune network inspired by opt-aiNet, adapted to the notebook's 8.

Keeps selection, cloning, and hypermutation from the clonal example and adds
antibody-antibody interaction: SUPPRESSION of overly similar nodes.
This preserves diversity in the network's memory.
This is an educational adaptation for a single objective, rather than the
original aiNet clustering algorithm or a neural network.
Reference on immune networks and suppression:
https://doi.org/10.1142/S1469026801000238
"""

# CASE STUDY: RETAIN A DIVERSE SET OF GOOD CANDIDATE IMAGES
#
# PROBLEM AND INPUTS
# Reconstruct the fixed 11 x 11 binary digit 8 while suppressing near-duplicate
# candidates. Every node is a flattened 121-bit image, as in the clonal example.
# Affinity counts pixels matching the supplied target.
#
# DEFAULT SEARCH PARAMETERS
# Start with 30 random images; evolve 100 generations; demo random seed: 7.
# Make eight mutated clones per parent, then retain the best of parent and clones.
# Per-bit mutation rate: max(1/121, 0.2*(1-affinity/121)).
# Suppression rejects a node within three mismatches of an already retained node.
# Keep at most 25 memory nodes and add five random newcomers for the next cycle.
#
# CANDIDATE AND MEMORY FORMATS
#     candidate = [0, 0, 1, ...]  # actual length: 121 bits
#     memory = [candidate_0, candidate_1, ...]
# Node-to-node Hamming distance measures redundancy; target affinity measures
# quality. These are different comparisons even though both compare bit strings.
#
# OBJECTIVE AND EXPECTED RESULT
# Maximize the target match while retaining mutually separated memory candidates.
# Return the final memory and its best-affinity history; print the strongest image.
# Suppression may leave fewer than 25 nodes, so population size can vary.
# This single-target optimization variant is not the original aiNet clustering
# algorithm and does not execute a neural network.

import random


# Flatten the 11 x 11 target image into 121 binary pixels, as in the notebook.
number = [int(bit) for row in (
    "00000000000", "00011111000", "00100000100", "00100000100",
    "00100000100", "00011111000", "00100000100", "00100000100",
    "00100000100", "00011111000", "00000000000",
) for bit in row]


def antibody(size):
    # Each antibody is a possible image; random pixels give us starting candidates.
    return [random.randint(0, 1) for _ in range(size)]


def distance(first, second):
    # Count mismatched pixels. strict=True rejects unequal image sizes.
    return sum(a != b for a, b in zip(first, second, strict=True))


def affinity(candidate, antigen):
    # Matching pixels = total pixels - mismatches. A perfect match scores 121.
    return len(antigen) - distance(candidate, antigen)


def hypermutation(candidate, antigen, factor=0.2):
    # Mutation decreases as affinity improves, but never reaches zero.
    # affinity / length is the matching fraction; 1 minus that is the error fraction.
    # factor controls mutation strength. The floor 1 / length keeps exploration alive.
    rate = max(1 / len(antigen), (1 - affinity(candidate, antigen) / len(antigen)) * factor)
    # Draw separately for each pixel and return a new list, preserving the parent.
    return [1 - bit if random.random() < rate else bit for bit in candidate]


def suppress(population, antigen, radius=3):
    """Among nearby nodes, retain the one with the highest affinity first."""
    memory = []
    # Sort best first so a weaker candidate cannot replace a better nearby node.
    for candidate in sorted(population, key=lambda item: affinity(item, antigen), reverse=True):
        # Keep a node only if it differs by more than 3 pixels from all kept nodes.
        # This antibody-to-antibody comparison is the network's suppression step.
        if all(distance(candidate, other) > radius for other in memory):
            memory.append(candidate)
    return memory


def run_network(antigen, generations=100):
    if not antigen or generations < 1:
        raise ValueError("A nonempty antigen and at least one generation are required.")
    # Population size, clone count, and generation count are adjustable demo settings.
    population = [antibody(len(antigen)) for _ in range(30)]
    # Save the initial best score so we can compare it with later generations.
    history = [max(affinity(item, antigen) for item in population)]
    for _ in range(generations):
        matured = []
        for candidate in population:
            # Try 8 independently mutated copies of each candidate.
            clones = [hypermutation(candidate, antigen) for _ in range(8)]
            # Keeping the parent prevents mutation from losing a good solution.
            best = max([candidate] + clones, key=lambda item: affinity(item, antigen))
            matured.append(best)
        # Select by antigen affinity and suppress similar antibodies.
        # Keep at most 25 memory nodes so adding 5 newcomers stays within 30 nodes.
        memory = suppress(matured, antigen)[:25]
        # suppress returns nodes best first, so index 0 gives the best score.
        history.append(affinity(memory[0], antigen))
        # New nodes explore other regions in the next generation.
        population = memory + [antibody(len(antigen)) for _ in range(5)]
    return memory, history


def main():
    # Repeat the same random experiment each time to make results easier to study.
    random.seed(7)
    memory, history = run_network(number)
    print("Immune network: best antibody affinity")
    for generation in range(0, len(history), 10):
        print(f"Generation {generation:3}: {history[generation]}/{len(number)}")
    print(f"Memory nodes after suppression: {len(memory)}")
    print("Best pattern found (# = 1, . = 0):")
    # Split the flat image back into rows of 11 pixels for console display.
    for start in range(0, len(number), 11):
        print("".join("#" if bit else "." for bit in memory[0][start:start + 11]))


if __name__ == "__main__":
    # Importing functions for tests should not start the demonstration.
    main()

"""Reviewed course transcription: clonal selection toward a fixed binary digit 8.

Immune algorithms also include negative selection, immune networks, and dendritic
cells; those families are implemented separately in the [Extra] files.
"""

# CASE STUDY: RECONSTRUCT ONE KNOWN BINARY IMAGE OF DIGIT 8
#
# PROBLEM AND INPUTS
# The target is an 11 x 11 image, flattened into 121 bits.
# In this drawing, # means 1 and . means 0:
#     ...........
#     ...#####...
#     ..#.....#..
#     ..#.....#..
#     ..#.....#..
#     ...#####...
#     ..#.....#..
#     ..#.....#..
#     ..#.....#..
#     ...#####...
#     ...........
#
# DEFAULT SEARCH PARAMETERS
# Population: 30; selected parents: 4; total clones: 25.
# Add 5 random newcomers after mutation; generations: 100.
# Mutation factor: 0.1; the executable demo seeds random with 7.
#
# CANDIDATE FORMAT
# An antibody is a list of 121 zeros/ones in row-major order.
# Pixel (row, column) is at index 11*row + column, using zero-based indices.
# A scored antibody is [matching_pixel_count, binary_pixel_list].
#
# OBJECTIVE AND EXPECTED RESULT
# Maximize affinity = number of positions matching the fixed target, up to 121.
# Select strong candidates, allocate clones, mutate, and retain an external
# best-so-far image for reporting. That archive is not inserted as an elite.
# Output includes the best image and current/archived affinity histories.
# This searches for one supplied target; it does not train a 0-9 classifier.

import argparse
import random

import numpy as np

# The antigen is the known target, flattened from 11 rows into 121 binary pixels.
# This optimizes one image; it does not train a classifier for digits 0 through 9.
number = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0,
    0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0,
    0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0,
    0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0,
    0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0,
    0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0,
    0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0,
    0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0,
    0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
]


# Keep the course's function names so each step can be compared with the notebook.
def antibody():
    # Random images provide starting candidates without building the answer into them.
    return [random.randint(0, 1) for _ in number]


def population(quant):
    if not isinstance(quant, int) or quant < 0:
        raise ValueError("Population size must be a nonnegative integer.")
    return [antibody() for _ in range(quant)]


def affinity(antibody, antigen):
    """Count matching positions; a perfect target match scores 121."""
    # Unequal lengths would otherwise ignore target pixels or raise an index error.
    if not antibody or len(antibody) != len(antigen):
        raise ValueError("Antibody and antigen must have the same nonzero length.")
    return sum(pixel == target for pixel, target in zip(antibody, antigen))

def affin_antibodies(pop_antibodies):
    # Carry score and pattern together so sorting cannot separate their association.
    return [[affinity(candidate, number), candidate] for candidate in pop_antibodies]


def selected(scored_antibodies, selected_count):
    """Select by score only, leaving equal-score candidates in their original order."""
    if not isinstance(selected_count, int) or not 1 <= selected_count <= len(scored_antibodies):
        raise ValueError("Select between 1 and the number of available candidates.")
    return sorted(scored_antibodies, key=lambda pair: pair[0], reverse=True)[:selected_count]


def cloning(clone_count, bests):
    """Distribute exactly clone_count copies in proportion to integer affinity."""
    if not isinstance(clone_count, int) or clone_count < 0:
        raise ValueError("Clone count must be a nonnegative integer.")
    if clone_count == 0:
        return []
    if not bests or any(not isinstance(pair[0], int) or pair[0] < 0 for pair in bests):
        raise ValueError("Provide selected antibodies with nonnegative integer scores.")
    scores = [pair[0] for pair in bests]
    total = sum(scores)
    if total == 0:
        # No affinity preference exists, so share copies equally instead of dividing by zero.
        counts = [clone_count // len(bests)] * len(bests)
        order = list(range(len(bests)))
    else:
        # Floor proportional allocations, then award leftover copies by largest remainder.
        # Integer arithmetic avoids roundoff; independent round(...) could lose/gain clones.
        allocations = [divmod(clone_count*score, total) for score in scores]
        counts = [whole for whole, remainder in allocations]
        order = sorted(range(len(bests)), key=lambda i: allocations[i][1], reverse=True)
    for index in order[:clone_count-sum(counts)]:
        counts[index] += 1
    clones = []
    for (score, pixels), count in zip(bests, counts):
        for _ in range(count):
            # Copy the pixel list: mutating one clone must not change a sibling or parent.
            clones.append([score, pixels[:]])
    return clones


def hypermutation(clones, factor):
    if not 0 <= factor <= 1:
        raise ValueError("Mutation factor must be between 0 and 1.")
    hypermutated = []
    for _, pixels in clones:
        score = affinity(pixels, number)
        # Preserve more of a good pattern; a perfect match has zero mutation probability.
        rate = (1-score/len(number))*factor
        changed = []
        for bit in pixels:
            # Strict < ensures a zero-probability mutation never happens on a zero draw.
            changed.append(1-bit if random.random() < rate else bit)
        hypermutated.append(changed)
    return hypermutated


def run_algorithm(generations=100, population_size=30, selected_count=4, clone_count=25, factor=0.1):
    """Run the course's replacement cycle and separately archive the best observed image."""
    if (not all(isinstance(value, int) for value in (generations, population_size, selected_count, clone_count))
            or generations < 1 or population_size < 1 or not 1 <= selected_count <= population_size
            or not 1 <= clone_count <= population_size or not 0 <= factor <= 1):
        raise ValueError("Use positive counts, selection/clones within population size, and factor in [0,1].")
    pop = population(population_size)
    scored = affin_antibodies(pop)
    best_score, initial_best = max(scored, key=lambda pair: pair[0])
    best = initial_best[:]
    history = [{"generation": 0, "current_best": best_score, "best_so_far": best_score}]
    for generation in range(1, generations+1):
        bests = selected(scored, selected_count)
        clones = cloning(clone_count, bests)
        pop = hypermutation(clones, factor)
        # Fresh antibodies maintain exploration. The exact clone budget keeps size constant.
        pop.extend(population(population_size-len(pop)))
        # Carry evaluated scores into the next generation instead of scoring unchanged pixels again.
        scored = affin_antibodies(pop)
        current_score, current_best = max(scored, key=lambda pair: pair[0])
        if current_score > best_score:
            best_score, best = current_score, current_best[:]
        history.append({"generation": generation, "current_best": current_score, "best_so_far": best_score})
    # The archive is for reporting; it is NOT inserted into the population as an elite.
    return {"population": pop, "best": best, "history": history}


def antibody_image(pixels):
    if len(pixels) != 11*11:
        raise ValueError("The digit image must contain exactly 121 pixels.")
    # Reshape all pixels at once; the notebook's slice loop accidentally drops row 11.
    return np.array(pixels).reshape(11, 11)


def plot_results(result):
    import matplotlib.pyplot as plt

    # Show the complete reference and archived result once, rather than opening 100 figures.
    figure, axes = plt.subplots(1, 2)
    for axis, pixels, title in zip(axes, (number, result["best"]), ("Target antigen", "Best observed antibody")):
        axis.imshow(antibody_image(pixels), cmap="gray", vmin=0, vmax=1)
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    figure, axis = plt.subplots()
    generations = [row["generation"] for row in result["history"]]
    axis.plot(generations, [row["current_best"] for row in result["history"]], label="Current population best")
    axis.plot(generations, [row["best_so_far"] for row in result["history"]], label="Best observed so far")
    axis.set(xlabel="Generation", ylabel="Matching pixels (out of 121)", ylim=(0, 121), title="Clonal selection affinity")
    axis.legend()
    figure.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Clonal selection toward a fixed 11 x 11 digit 8.")
    parser.add_argument("--no-plot", action="store_true", help="Print results without opening plot windows.")
    args = parser.parse_args()
    random.seed(7)  # Repeatable demo; change this seed to study another search trajectory.
    result = run_algorithm()
    for row in result["history"][::10]:
        print(f"Generation {row['generation']:3}: current best {row['current_best']}/121; "
              f"best observed {row['best_so_far']}/121")
    print("Best observed pattern:")
    print(antibody_image(result["best"]))
    if not args.no_plot:
        plot_results(result)


if __name__ == "__main__":
    # Importing the functions for tests or study must not run a search or open windows.
    main()

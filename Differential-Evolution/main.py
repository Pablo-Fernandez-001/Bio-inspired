"""Food mixing with the course's absolute-difference DE variant."""

# CASE STUDY: MATCH FOOD MIXTURES TO TARGET NUTRIENT PROPORTIONS
#
# PROBLEM AND INPUTS
# Choose grams of chicken, sweet potato, brown rice, egg, and beans.
# Target shares: 55% carbohydrates, 30% protein, and 15% lipids.
# These are shares of modeled nutrient MASS, not calories or whole-dish mass.
# Nutrient coefficients (grams per gram of food) are:
#     Food            Carbohydrates    Protein    Lipids
#     Chicken              0.050        0.230     0.050
#     Sweet potato         0.240        0.020     0.000
#     Brown rice           0.200        0.026     0.010
#     Egg                  0.015        0.130     0.089
#     Beans                0.290        0.095     0.014
#
# DEFAULT SEARCH PARAMETERS
# Five candidates; 150 generations; CR = 0.5; F = 0.8; random seed = 7.
# Initialization draws each quantity from [0, 200); later values are not capped.
# The course uses abs(B-C), rather than conventional signed DE differences.
#
# CANDIDATE FORMAT
#     [chicken_g, sweet_potato_g, brown_rice_g, egg_g, beans_g]
# Example: [100, 0, 0, 0, 0] describes 100 grams of chicken alone.
# Its nutrient totals are (5, 23, 5), giving error about 79.69697 points.
#
# OBJECTIVE AND EXPECTED RESULT
# Minimize abs(carbohydrate_share-55) + abs(protein_share-30)
#          + abs(lipid_share-15), measured in percentage points.
# Output contains the best vector, error, history, and objective-call count.
# Quantities must be finite/nonnegative with positive total nutrient mass.
# Proportions alone cannot determine portion size: scaling a mixture changes
# its weight but leaves its score unchanged. This is not a complete diet model.

import argparse
import math
import random


CR = 0.5
F = 0.8
FOODS = ("Chicken", "Sweet potato", "Brown rice", "Egg", "Beans")
# Rows give grams of each nutrient per gram of the five foods.
NUTRIENTS = (
    (0.05, 0.24, 0.20, 0.015, 0.29),
    (0.23, 0.02, 0.026, 0.13, 0.095),
    (0.05, 0.00, 0.01, 0.089, 0.014),
)
TARGET = (55.0, 30.0, 15.0)


def combination(rng=random):
    return [200 * rng.random() for _ in FOODS]


def population(num, rng=random):
    if not isinstance(num, int) or num < 1:
        raise ValueError("Population size must be a positive integer.")
    return [combination(rng) for _ in range(num)]


def nutrient_percentages(dish):
    if (len(dish) != len(FOODS)
            or any(not math.isfinite(value) or value < 0 for value in dish)):
        raise ValueError("Provide five finite, nonnegative food quantities.")
    totals = [math.fsum(amount * coefficient for amount, coefficient in zip(dish, row))
              for row in NUTRIENTS]
    total = math.fsum(totals)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("The dish must contain a positive, finite nutrient mass.")
    # Normalize modeled nutrient mass, not calories or total dish weight.
    return tuple(100 * (value / total) for value in totals)


def divergence(dish, show=False):
    percentages = nutrient_percentages(dish)
    error = math.fsum(abs(actual - target) for actual, target in zip(percentages, TARGET))
    if show:
        for label, value in zip(("Carbohydrates", "Protein", "Lipids"), percentages):
            print(f"{label}: {value:.3f}% of modeled macronutrient mass")
        print(f"Total food mass: {math.fsum(dish):.3f} g")
        print(f"Total absolute error: {error:.6f} percentage points")
    return error


def select3(parental, candidates, rng=random):
    # Equal-valued vectors can be distinct individuals; exclude the target by identity.
    if not any(candidate is parental for candidate in candidates):
        raise ValueError("The target must belong to the supplied population.")
    others = [candidate for candidate in candidates if candidate is not parental]
    if len(others) < 3:
        raise ValueError("Differential mutation needs three other individuals.")
    return rng.sample(others, 3)


def mutation(parental_vector, three, crossover_rate=CR, differential_weight=F, rng=random):
    if (not parental_vector or len(three) != 3
            or any(len(donor) != len(parental_vector) for donor in three)
            or not 0 <= crossover_rate <= 1
            or not math.isfinite(differential_weight) or differential_weight < 0):
        raise ValueError("Use three matching donors, valid crossover, and a finite nonnegative scale.")
    first, second, third = three
    # Keep the course's absolute difference and its independent crossover decisions.
    return [
        a + differential_weight * abs(b - c) if rng.random() < crossover_rate else original
        for original, a, b, c in zip(parental_vector, first, second, third)
    ]


def best_vector(candidates):
    if not candidates:
        raise ValueError("A nonempty population is required.")
    return min(candidates, key=divergence)[:]


def run(population_size=5, generations=150, seed=7):
    if (not isinstance(population_size, int) or population_size < 4
            or not isinstance(generations, int) or generations < 1):
        raise ValueError("Use at least four individuals and a positive integer generation count.")
    rng = random.Random(seed)
    current = population(population_size, rng)
    scores = [divergence(candidate) for candidate in current]
    history = [min(scores)]
    for _ in range(generations):
        # Snapshot semantics: replacing a target cannot skip another target or change its donors.
        following, following_scores = [], []
        for target, score in zip(current, scores):
            trial = mutation(target, select3(target, current, rng), rng=rng)
            trial_score = divergence(trial)
            if trial_score < score:
                following.append(trial)
                following_scores.append(trial_score)
            else:
                following.append(target)
                following_scores.append(score)
        current, scores = following, following_scores
        history.append(min(scores))
    best_index = min(range(population_size), key=scores.__getitem__)
    return {"best_vector": current[best_index][:], "best_value": scores[best_index],
            "history": history, "evaluations": population_size * (generations + 1)}


def plot_results(history):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots()
    axis.plot(range(len(history)), history)
    axis.set(xlabel="Generation", ylabel="Absolute error (percentage points)",
             title="Food proportions: course differential evolution")
    figure.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Optimize the course's modeled nutrient proportions.")
    parser.add_argument("--no-plot", action="store_true", help="Print results without opening a plot.")
    args = parser.parse_args()
    result = run()
    for food, amount in zip(FOODS, result["best_vector"]):
        print(f"{food:12}: {amount:.3f} g")
    divergence(result["best_vector"], show=True)
    print(f"Objective evaluations: {result['evaluations']}")
    if not args.no_plot:
        plot_results(result["history"])


if __name__ == "__main__":
    main()

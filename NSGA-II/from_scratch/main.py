# Independent teaching version; standard library only. See README.md.
"""NSGA-II survival and mating, with arithmetic crossover and Gaussian mutation.

Both objectives are minimized. Variation is an educational choice; this is not
the paper's SBX/polynomial-operator configuration. No external libraries needed.
Reference: https://doi.org/10.1109/4235.996017
"""

# CASE STUDY: PRESERVE TRADEOFFS BETWEEN TWO CONFLICTING OBJECTIVES
#
# PROBLEM AND INPUTS
# A candidate [x, y] is bounded by 0 <= x <= 2 and -2 <= y <= 2.
# Minimize both f1 = x^2 + y^2 and f2 = (x-2)^2 + y^2.
# Moving x toward 0 helps f1; moving it toward 2 helps f2.
# Nonzero y makes both objectives worse.
#
# DEFAULT SEARCH PARAMETERS
# Population: 60; generations: 60; random seed: 7.
# Use nondominated ranks, crowding distance, and parent-plus-child survival.
# Variation uses arithmetic crossover and Gaussian mutation in this example.
#
# CANDIDATE AND OBJECTIVE FORMATS
#     position = [1.0, 0.0]
#     objectives(position) = (1.0, 1.0)
# Other valid tradeoffs are [0, 0] -> (0, 4) and [2, 0] -> (4, 0).
# Neither endpoint dominates the other: each improves one objective.
#
# OBJECTIVE AND EXPECTED RESULT
# Return a set of nondominated tradeoffs, rather than a single scalar winner.
# The exact Pareto set is y=0 with x anywhere in [0, 2].
# Output includes pareto_positions, pareto_costs, population, history, evaluations.
# Reported mean y^2 measures proximity to that line, not coverage along it.
# Defaults use 3660 objective-vector calls; finite samples only approximate a front.

import math
import random


BOUNDS = [(0.0, 2.0), (-2.0, 2.0)]


def objectives(position):
    x, y = position
    # x trades off the objectives; nonzero y makes BOTH objectives worse.
    return (x*x + y*y, (x-2)**2 + y*y)


def dominates(first, second):
    # Ties are not dominance: be no worse everywhere and better somewhere.
    pairs = list(zip(first, second, strict=True))
    return all(a <= b for a, b in pairs) and any(a < b for a, b in pairs)


def nondominated_sort(values):
    """Return fronts as lists of indices; front zero has no dominating point."""
    beaten = [[] for _ in values]
    counts = [0] * len(values)
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            if dominates(values[i], values[j]):
                beaten[i].append(j)
                counts[j] += 1
            elif dominates(values[j], values[i]):
                beaten[j].append(i)
                counts[i] += 1
    current = [i for i, count in enumerate(counts) if count == 0]
    fronts = []
    while current:
        fronts.append(current)
        following = []
        for i in current:
            for j in beaten[i]:
                counts[j] -= 1
                if counts[j] == 0:
                    following.append(j)
        current = sorted(following)
    return fronts


def crowding_distance(front, values):
    """Approximate how much objective-space room surrounds each front member."""
    distances = {index: 0.0 for index in front}
    if not front:
        return distances
    for objective in range(len(values[front[0]])):
        ordered = sorted(front, key=lambda index: values[index][objective])
        span = values[ordered[-1]][objective] - values[ordered[0]][objective]
        # A constant axis contributes no spread and must not cause division by zero.
        if span == 0:
            continue
        distances[ordered[0]] = distances[ordered[-1]] = math.inf
        for before, index, after in zip(ordered, ordered[1:], ordered[2:]):
            distances[index] += (values[after][objective] - values[before][objective]) / span
    return distances


def select_survivors(population, values, size):
    selected = []
    for front in nondominated_sort(values):
        remaining = size - len(selected)
        if len(front) <= remaining:
            selected.extend(front)
        else:
            # Split only the last needed front; retain points with more room.
            distance = crowding_distance(front, values)
            selected.extend(sorted(front, key=lambda i: distance[i], reverse=True)[:remaining])
            break
        if len(selected) == size:
            break
    return [population[i][:] for i in selected], [values[i] for i in selected]


def run(population_size=60, generations=60, seed=7):
    if (not isinstance(population_size, int) or population_size < 2
            or not isinstance(generations, int) or generations < 1):
        raise ValueError("Use an integer population >= 2 and positive generations.")
    rng = random.Random(seed)
    population = [[rng.uniform(lo, hi) for lo, hi in BOUNDS] for _ in range(population_size)]
    values = [objectives(point) for point in population]
    history = []
    for _ in range(generations):
        ranks, distances = {}, {}
        for rank, front in enumerate(nondominated_sort(values)):
            ranks.update({i: rank for i in front})
            distances.update(crowding_distance(front, values))

        def tournament():
            # Prefer a lower front rank; within a front prefer less crowded points.
            a, b = rng.sample(range(population_size), 2)
            return population[min((a, b), key=lambda i: (ranks[i], -distances[i]))]

        children = []
        for _ in range(population_size):
            first, second = tournament(), tournament()
            child = []
            for a, b, (lo, hi) in zip(first, second, BOUNDS):
                alpha = rng.random()
                value = alpha*a + (1-alpha)*b
                # On average one coordinate is mutated per child; clipping enforces bounds.
                if rng.random() < 1 / len(BOUNDS):
                    value += rng.gauss(0, 0.1*(hi-lo))
                child.append(max(lo, min(hi, value)))
            children.append(child)
        # Parent+child competition is NSGA-II's elitist environmental selection.
        population, values = select_survivors(
            population + children, values + [objectives(point) for point in children], population_size
        )
        history.append(sum(point[1]**2 for point in population) / population_size)
    front = nondominated_sort(values)[0]
    ordered = sorted(front, key=lambda i: values[i][0])
    return {"population": population, "pareto_positions": [population[i][:] for i in ordered],
            "pareto_costs": [values[i] for i in ordered], "history": history,
            "evaluations": population_size*(generations+1)}


def main():
    result = run()
    print("NSGA-II: minimize x^2+y^2 and (x-2)^2+y^2")
    print("Known Pareto set: y=0 and 0 <= x <= 2; neither objective alone selects it all.")
    print(f"Nondominated points: {len(result['pareto_positions'])}; evaluations: {result['evaluations']}")
    print("      x          y          f1         f2")
    # Print representative tradeoffs rather than claiming a single winning point.
    step = max(1, len(result["pareto_positions"]) // 10)
    for point, cost in list(zip(result["pareto_positions"], result["pareto_costs"]))[::step]:
        print(f"{point[0]:10.5f} {point[1]:10.5f} {cost[0]:10.5f} {cost[1]:10.5f}")
    print(f"Final mean y^2 over population: {result['history'][-1]:.6e}")


if __name__ == "__main__":
    main()

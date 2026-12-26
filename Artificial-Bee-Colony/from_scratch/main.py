# Independent teaching version; standard library only. See README.md.
"""Artificial Bee Colony (ABC) for bounded continuous minimization.

Run this file to minimize the two-dimensional Rastrigin function.
The example uses only Python's standard library; see README.md for the equations.
Algorithm reference: https://abc.erciyes.edu.tr/pub/PsuedoCode.pdf
"""

# CASE STUDY: MINIMIZE A MULTIMODAL FUNCTION WITH ARTIFICIAL BEES
#
# PROBLEM AND INPUTS
# Search two continuous coordinates x and y in [-5.12, 5.12].
# The Rastrigin cost has many local wells:
#     f(position) = sum_j [position[j]^2 + 10*(1-cos(2*pi*position[j]))].
# The known global minimum is f([0, 0]) = 0.
#
# DEFAULT SEARCH PARAMETERS
# 30 food sources; 300 cycles; abandonment limit: 50 failed attempts.
# Each cycle makes 30 employed and 30 onlooker attempts, then at most one scout
# restart. The random seed is 7. Failure counts measure attempts, not cycles.
#
# CANDIDATE FORMAT
# A position is [x, y]; a food source also stores cached cost and trials:
#     {"position": [1.0, 0.0], "value": 1.0, "trials": 0}
# A neighbor changes one coordinate using another source as a reference.
# Proposed values are clipped to the coordinate bounds before evaluation.
#
# OBJECTIVE AND EXPECTED RESULT
# Minimize cost, recruit onlookers toward better sources, and restart a stagnant
# source as a scout. Preserve the best observed solution independently.
# Output contains best_position, best_value, history, evaluations, scout_resets.
# The optimizer can instead fit bounded parameters if given another objective;
# the directly executed demonstration uses Rastrigin, not observational data.

import math
import random


def rastrigin(position):
    """A landscape with many local minima; its global minimum is 0 at the origin."""
    # Writing each term this way reduces cancellation near the known minimum.
    return math.fsum(x*x + 10 * (1 - math.cos(2 * math.pi * x)) for x in position)


def evaluate(objective, position):
    """Reject invalid scores before they can corrupt selection and best memory."""
    value = float(objective(position))
    if not math.isfinite(value):
        raise ValueError("The objective must return a finite numerical value.")
    return value


def new_source(objective, bounds, rng):
    # A food source is a candidate vector, its cost, and its failed-attempt counter.
    position = [rng.uniform(lower, upper) for lower, upper in bounds]
    return {"position": position, "value": evaluate(objective, position), "trials": 0}


def selection_probabilities(sources):
    """Convert smaller objective values into larger, positive selection weights."""
    fitness = []
    for source in sources:
        value = source["value"]
        # The negative branch supports objectives whose minimum is below zero.
        fitness.append(1 / (1 + value) if value >= 0 else 1 + abs(value))
    # Scaling all weights equally leaves their ratios unchanged and avoids overflow
    # when several large fitness values would otherwise be added together.
    largest = max(fitness)
    scaled = [value / largest for value in fitness]
    total = math.fsum(scaled)
    return [value / total for value in scaled]


def neighbor(index, sources, bounds, rng):
    """Explore one coordinate using a different source as a reference."""
    # Draw from N-1 choices and skip our own index, guaranteeing partner != index.
    partner = rng.randrange(len(sources) - 1)
    if partner >= index:
        partner += 1
    coordinate = rng.randrange(len(bounds))
    phi = rng.uniform(-1, 1)
    candidate = sources[index]["position"][:]
    # Keep the signed difference: phi can move toward or away from the partner.
    candidate[coordinate] += phi * (
        candidate[coordinate] - sources[partner]["position"][coordinate]
    )
    # The proposal may leave the allowed range; clipping keeps every evaluation valid.
    lower, upper = bounds[coordinate]
    candidate[coordinate] = max(lower, min(upper, candidate[coordinate]))
    return candidate


def improve(index, sources, bounds, objective, rng):
    """Greedy replacement: accept strictly lower cost, otherwise count a failure."""
    candidate = neighbor(index, sources, bounds, rng)
    value = evaluate(objective, candidate)
    source = sources[index]
    if value < source["value"]:
        source.update(position=candidate, value=value, trials=0)
    else:
        # Equality also counts as stagnation; unchanged proposals do not make progress.
        source["trials"] += 1


def artificial_bee_colony(objective, bounds, food_sources=30, cycles=300, limit=50, seed=7):
    """Return the best point, best-cost history, evaluation count, and scout count.

    bounds contains one (lower, upper) pair per coordinate.
    objective must be deterministic, return a finite cost, and leave its input unchanged.
    The implementation uses N employed attempts, N onlooker attempts, and at most
    one scout replacement per cycle; the lowest objective value wins.
    """
    if (not all(isinstance(value, int) for value in (food_sources, cycles, limit))
            or food_sources < 2 or cycles < 1 or limit < 1):
        raise ValueError("Use integer counts: at least 2 sources, 1 cycle, and a positive limit.")
    if not bounds or any(
        not (math.isfinite(lower) and math.isfinite(upper)
             and lower < upper and math.isfinite(upper - lower))
        for lower, upper in bounds
    ):
        raise ValueError("Each coordinate needs finite bounds with lower < upper and finite width.")

    # A local generator makes repeated runs independent of global random state.
    rng = random.Random(seed)
    sources = [new_source(objective, bounds, rng) for _ in range(food_sources)]
    initial_best = min(sources, key=lambda source: source["value"])
    best_position = initial_best["position"][:]
    best_value = initial_best["value"]
    history = [best_value]
    evaluations = food_sources
    scout_resets = 0

    for _ in range(cycles):
        # 1. Employed bees: every source gets one local search attempt.
        # Updates are immediate, so later attempts can see earlier improvements.
        for index in range(food_sources):
            improve(index, sources, bounds, objective, rng)
        evaluations += food_sources

        # 2. Onlookers: promising sources are visited more often, with replacement.
        # Freeze probabilities at phase start; positions can still improve during it.
        probabilities = selection_probabilities(sources)
        for _ in range(food_sources):
            index = rng.choices(range(food_sources), weights=probabilities, k=1)[0]
            improve(index, sources, bounds, objective, rng)
        evaluations += food_sources

        # Save a COPY before scouts can discard a source, including the current best.
        current_best = min(sources, key=lambda source: source["value"])
        if current_best["value"] < best_value:
            best_position = current_best["position"][:]
            best_value = current_best["value"]

        # 3. Scout: abandon at most one source, choosing the largest failure counter.
        # limit counts failed attempts, not cycles; onlookers can add several failures.
        abandoned = max(range(food_sources), key=lambda index: sources[index]["trials"])
        if sources[abandoned]["trials"] >= limit:
            sources[abandoned] = new_source(objective, bounds, rng)
            evaluations += 1
            scout_resets += 1
            # A random discovery can be better too; do not wait until the next cycle.
            discovery = sources[abandoned]
            if discovery["value"] < best_value:
                best_position = discovery["position"][:]
                best_value = discovery["value"]
        history.append(best_value)

    return {"best_position": best_position, "best_value": best_value,
            "history": history, "evaluations": evaluations, "scout_resets": scout_resets}


def main():
    bounds = [(-5.12, 5.12)] * 2
    result = artificial_bee_colony(rastrigin, bounds)
    print("Artificial Bee Colony: minimize two-dimensional Rastrigin")
    print("30 food sources; 30 employed and 30 onlooker attempts per cycle")
    print("300 cycles; abandonment limit = 50 failed attempts; seed = 7")
    print("Known global optimum: [0, 0], objective = 0\n")
    print("Cycle | Best objective found so far")
    for cycle in range(0, len(result["history"]), 25):
        print(f"{cycle:5} | {result['history'][cycle]:.10e}")
    print("\nBest position:", [f"{x:.10e}" for x in result["best_position"]])
    print(f"Best objective: {result['best_value']:.10e}")
    print(f"Objective evaluations: {result['evaluations']}")
    print(f"Scout replacements: {result['scout_resets']}")
    # Near-zero cost verifies this benchmark run, not all future optimization tasks.
    print(f"Benchmark tolerance reached (cost < 1e-6): {result['best_value'] < 1e-6}")


if __name__ == "__main__":
    main()

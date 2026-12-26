"""Particle swarm search for the course's six-part time-allocation problem.

The objective and coefficients follow the notebook. Historical memory, a single
velocity per move, and explicit feasibility repair correct its implementation.
"""

# CASE STUDY: SHARE THIRTEEN HOURS ACROSS SIX TASKS
#
# PROBLEM AND INPUTS
# The same six-part allocation is compared with three requested-time profiles:
#     Profile    Task 1    Task 2    Task 3    Task 4    Task 5    Task 6
#        1         3         2         1         2         4        2.5
#        2         1         4         0         2         4        1.5
#        3        1.5       2.5        1         2        3.5       1.5
# Allocations must be nonnegative and their total must not exceed 13 hours.
#
# DEFAULT SEARCH PARAMETERS
# Swarm: 20 particles; iterations: 100; random seed: 7.
# Inertia: 0.8; cognitive coefficient: 0.5; social coefficient: 0.5.
# Initialize within [0, 4)^6, rejecting over-budget samples.
# Negative proposals are clipped; over-budget proposals are rescaled.
#
# CANDIDATE AND STATE FORMATS
#     position = [task_1_hours, ..., task_6_hours]
# A particle dictionary stores position, velocity, value, best_position, and
# best_value. Personal memory is a copied historical best, not the initial state.
# Example feasible allocation: [2, 2.5, 1, 2, 4, 1.5], totaling 13 hours.
#
# OBJECTIVE AND EXPECTED RESULT
# Maximize sum_profile sum_task min(allocated, requested) / 39.
# The denominator is all requested profile-hours, not the allocation budget.
# Six one-hour tasks score 17/39. The example above attains the known maximum,
# 71/78, but that reference allocation is not supplied to guide the optimizer.
# Output is best allocation, fitness, archived history, final swarm, and calls.
# A default run uses 2020 evaluations; reaching the exact optimum is not promised.

import argparse
import math
import random


PROFILES = (
    (3.0, 2.0, 1.0, 2.0, 4.0, 2.5),
    (1.0, 4.0, 0.0, 2.0, 4.0, 1.5),
    (1.5, 2.5, 1.0, 2.0, 3.5, 1.5),
)
DIMENSIONS = len(PROFILES[0])
TIME_BUDGET = 13.0
TOTAL_REQUESTED = math.fsum(value for profile in PROFILES for value in profile)
INERTIA = 0.8
COGNITIVE = 0.5
SOCIAL = 0.5


def evaluate(position):
    """Maximize credited time as a fraction of all 39 requested profile-hours."""
    if (len(position) != DIMENSIONS
            or any(not math.isfinite(value) or value < 0 for value in position)):
        raise ValueError("Provide six finite, nonnegative time allocations.")
    if math.fsum(position) > TIME_BUDGET:
        return 0.01
    credited = math.fsum(min(allocated, requested)
                         for profile in PROFILES
                         for allocated, requested in zip(position, profile))
    return credited / TOTAL_REQUESTED


def repair_position(proposal):
    """Clip negative times and proportionally reduce an over-budget allocation."""
    if (len(proposal) != DIMENSIONS
            or any(not math.isfinite(value) for value in proposal)):
        raise ValueError("A position proposal needs six finite coordinates.")
    position = [max(0.0, value) for value in proposal]
    total = math.fsum(position)
    if total > TIME_BUDGET:
        scale = TIME_BUDGET / total
        position = [value * scale for value in position]
        excess = math.fsum(position) - TIME_BUDGET
        if excess > 0:
            # One rounding correction prevents a feasible boundary point receiving the penalty.
            largest = max(range(DIMENSIONS), key=position.__getitem__)
            position[largest] = math.nextafter(position[largest] - excess, 0.0)
    return position


def particle(rng=random):
    while True:
        position = [4 * rng.random() for _ in range(DIMENSIONS)]
        if math.fsum(position) <= TIME_BUDGET:
            break
    value = evaluate(position)
    # Memory starts at the actual initial position, with independent list storage.
    return {"position": position, "velocity": [0.0] * DIMENSIONS,
            "value": value, "best_position": position[:], "best_value": value}


def population(quant, rng=random):
    if not isinstance(quant, int) or quant < 1:
        raise ValueError("Population size must be a positive integer.")
    return [particle(rng) for _ in range(quant)]


def pbest(particle):
    return particle["best_position"][:]


def gbest(swarm):
    """Return a copied global-memory record using already evaluated scores."""
    if not swarm:
        raise ValueError("A nonempty swarm is required.")
    leader = max(swarm, key=lambda item: item["best_value"])
    return {"position": pbest(leader), "value": leader["best_value"]}


def new_velocity(particle, global_best, rng=random):
    # Keep the course convention: two scalar draws shared across the six coordinates.
    r1, r2 = rng.random(), rng.random()
    return [
        INERTIA * velocity
        + COGNITIVE * r1 * (personal - current)
        + SOCIAL * r2 * (social - current)
        for velocity, personal, current, social in zip(
            particle["velocity"], particle["best_position"],
            particle["position"], global_best, strict=True)
    ]


def new_position(position, velocity):
    return repair_position([current + change
                            for current, change in zip(position, velocity, strict=True)])


def new_particle(particle, global_best, rng=random):
    proposed_velocity = new_velocity(particle, global_best, rng)
    position = new_position(particle["position"], proposed_velocity)
    # Store the displacement actually applied after repair, including boundary effects.
    velocity = [after - before for before, after in zip(particle["position"], position)]
    value = evaluate(position)
    if value > particle["best_value"]:
        best_position, best_value = position[:], value
    else:
        best_position, best_value = pbest(particle), particle["best_value"]
    return {"position": position, "velocity": velocity, "value": value,
            "best_position": best_position, "best_value": best_value}


def run(population_size=20, iterations=100, seed=7):
    if (not isinstance(population_size, int) or population_size < 1
            or not isinstance(iterations, int) or iterations < 1):
        raise ValueError("Swarm size and iteration count must be positive integers.")
    rng = random.Random(seed)
    swarm = population(population_size, rng)
    best = gbest(swarm)
    history = [best["value"]]
    for _ in range(iterations):
        # Every particle sees the same pre-move global memory during this iteration.
        swarm = [new_particle(item, best["position"], rng) for item in swarm]
        best = gbest(swarm)
        history.append(best["value"])
    return {"best_position": best["position"], "best_value": best["value"],
            "history": history, "population": swarm,
            "evaluations": population_size * (iterations + 1)}


def plot_results(history):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots()
    axis.plot(range(len(history)), history, label="Best observed fitness")
    axis.set(xlabel="Iteration", ylabel="Credited fraction of requested time",
             title="PSO time allocation")
    axis.legend()
    figure.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="PSO for six time allocations sharing a 13-hour budget.")
    parser.add_argument("--no-plot", action="store_true", help="Print results without opening a figure.")
    args = parser.parse_args()
    result = run()
    for iteration in range(0, len(result["history"]), 10):
        print(f"Iteration {iteration:3}: best observed fitness {result['history'][iteration]:.10f}")
    print("Best allocation:", [round(value, 6) for value in result["best_position"]])
    print(f"Allocated time: {math.fsum(result['best_position']):.10f} / {TIME_BUDGET:g}")
    print(f"Best fitness: {result['best_value']:.10f}")
    # This analytical reference is used for reporting only, never to guide the swarm.
    print(f"Known model optimum: {71 / 78:.10f}; gap: {71 / 78 - result['best_value']:.3e}")
    print(f"Objective evaluations: {result['evaluations']}")
    if not args.no_plot:
        plot_results(result["history"])


if __name__ == "__main__":
    main()

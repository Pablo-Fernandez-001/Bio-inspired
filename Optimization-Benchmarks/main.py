"""Compare bounded ABC and uniform random search at equal evaluation budgets.

No timing claims or statistical significance claims are made. Other example
representations are deliberately not forced into this scalar bounded comparison.
"""

import importlib.util
import math
from pathlib import Path
import random
import statistics


def load_abc():
    path = Path(__file__).resolve().parent.parent / "Artificial-Bee-Colony" / "main.py"
    spec = importlib.util.spec_from_file_location("bounded_abc", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BudgetExhausted(Exception):
    """Normal experimental stop; no new objective call is allowed."""


class BudgetedObjective:
    def __init__(self, objective, bounds, budget):
        if not isinstance(budget, int) or budget < 1 or not bounds or any(
            not (math.isfinite(lo) and math.isfinite(hi) and lo < hi) for lo, hi in bounds
        ):
            raise ValueError("Use positive integer budget and finite ordered bounds.")
        self.objective, self.bounds, self.budget = objective, bounds, budget
        self.evaluations = 0
        self.best_value, self.best_position = math.inf, None
        self.history = []

    def __call__(self, position):
        if self.evaluations >= self.budget:
            raise BudgetExhausted()
        if len(position) != len(self.bounds) or any(
            not lo <= x <= hi for x, (lo, hi) in zip(position, self.bounds)
        ):
            raise ValueError("Every evaluated point must obey the common bounds.")
        value = float(self.objective(position))
        if not math.isfinite(value):
            raise ValueError("The objective must be finite.")
        self.evaluations += 1
        if value < self.best_value:
            self.best_value, self.best_position = value, list(position)
        self.history.append(self.best_value)
        return value


def execute(algorithm, objective, bounds, budget=1000, seed=7):
    evaluator = BudgetedObjective(objective, bounds, budget)
    if algorithm == "Random":
        rng = random.Random(seed)
        for _ in range(budget):
            evaluator([rng.uniform(lo, hi) for lo, hi in bounds])
    elif algorithm == "ABC":
        # A long nominal run is interrupted exactly at the same objective-call cap.
        # The wrapper preserves all evaluated discoveries, even in a partial cycle.
        try:
            load_abc().artificial_bee_colony(evaluator, bounds, food_sources=10,
                                           cycles=budget, limit=20, seed=seed)
        except BudgetExhausted:
            pass
    else:
        raise ValueError("Choose Random or ABC.")
    return {"algorithm": algorithm, "seed": seed, "evaluations": evaluator.evaluations,
            "best_value": evaluator.best_value, "best_position": evaluator.best_position,
            "history": evaluator.history}


def main():
    abc = load_abc()

    def rotated(position):
        x, y = position
        return ((x+y)/math.sqrt(2))**2 + 100*((x-y)/math.sqrt(2))**2

    problems = {"Sphere": lambda p: sum(x*x for x in p),
                "Rotated ellipsoid": rotated, "Rastrigin": abc.rastrigin}
    seeds = (0, 1, 7, 42, 99)
    print("Common domain [-5.12,5.12]^2; exactly 1000 objective calls per run")
    print("Five seeds per method/problem. All three known optimum costs are zero.")
    print("Problem              Method     Median cost    IQR           Successes (<1e-6)")
    for name, objective in problems.items():
        for algorithm in ("Random", "ABC"):
            values = [execute(algorithm, objective, [(-5.12, 5.12)]*2, seed=seed)["best_value"] for seed in seeds]
            quartiles = statistics.quantiles(values, n=4, method="inclusive")
            successes = sum(value < 1e-6 for value in values)
            print(f"{name:20} {algorithm:8} {statistics.median(values):12.5e} "
                  f"{quartiles[2]-quartiles[0]:12.5e} {successes}/5")
    print("IQR is Q3-Q1; a small sample and a few toy objectives do not establish general superiority.")


if __name__ == "__main__":
    main()

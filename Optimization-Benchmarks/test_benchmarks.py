import importlib.util
from pathlib import Path
import unittest


def load():
    spec = importlib.util.spec_from_file_location("benchmarks_example", Path(__file__).with_name("main.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BenchmarkTests(unittest.TestCase):
    def test_budget_stops_before_an_extra_objective_call(self):
        benchmark = load()
        calls = []
        evaluator = benchmark.BudgetedObjective(lambda p: calls.append(p[:]) or p[0]**2, [(-2, 2)], 2)
        evaluator([1.0])
        evaluator([0.5])
        with self.assertRaises(benchmark.BudgetExhausted):
            evaluator([0.0])
        self.assertEqual(len(calls), 2)
        self.assertEqual(evaluator.best_position, [0.5])
        self.assertEqual(evaluator.history, [1.0, 0.25])

    def test_algorithms_receive_exactly_the_same_budget_and_bounds(self):
        benchmark = load()
        for algorithm in ("Random", "ABC"):
            first = benchmark.execute(algorithm, lambda p: sum(x*x for x in p), [(-2, 3)]*2, budget=123, seed=7)
            second = benchmark.execute(algorithm, lambda p: sum(x*x for x in p), [(-2, 3)]*2, budget=123, seed=7)
            self.assertEqual(first, second)
            self.assertEqual(first["evaluations"], 123)
            self.assertEqual(len(first["history"]), 123)
            self.assertEqual(first["history"], sorted(first["history"], reverse=True))
            self.assertAlmostEqual(first["best_value"], sum(x*x for x in first["best_position"]))

    def test_bad_budget_or_outside_point_is_rejected(self):
        benchmark = load()
        with self.assertRaises(ValueError):
            benchmark.BudgetedObjective(lambda p: 0, [(-1, 1)], 0)
        evaluator = benchmark.BudgetedObjective(lambda p: 0, [(-1, 1)], 5)
        with self.assertRaises(ValueError):
            evaluator([2])


if __name__ == "__main__":
    unittest.main()

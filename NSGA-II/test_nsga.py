import importlib.util
from pathlib import Path
import unittest


def load():
    spec = importlib.util.spec_from_file_location("nsga_example", Path(__file__).with_name("main.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NSGATests(unittest.TestCase):
    def setUp(self):
        self.abc = load()

    def test_dominance_requires_one_strict_improvement(self):
        self.assertTrue(self.abc.dominates((1, 2), (1, 3)))
        self.assertFalse(self.abc.dominates((1, 2), (1, 2)))
        self.assertFalse(self.abc.dominates((1, 3), (2, 2)))

    def test_fronts_include_all_indices_and_keep_tradeoffs(self):
        fronts = self.abc.nondominated_sort([(0, 3), (1, 2), (2, 1), (3, 3), (4, 4)])
        self.assertEqual(fronts, [[0, 1, 2], [3], [4]])
        self.assertEqual(self.abc.nondominated_sort([(1, 1)] * 3), [[0, 1, 2]])

    def test_crowding_preserves_extremes_and_ignores_constant_axes(self):
        values = [(0, 3), (1, 2), (2, 1), (3, 0)]
        distances = self.abc.crowding_distance(list(range(4)), values)
        self.assertEqual(distances[0], float("inf"))
        self.assertEqual(distances[3], float("inf"))
        self.assertAlmostEqual(distances[1], 4/3)
        self.assertEqual(self.abc.crowding_distance([0, 1, 2], [(1, 1)] * 3), {0: 0, 1: 0, 2: 0})

    def test_environmental_selection_uses_rank_then_spread(self):
        population = [[0], [1], [2], [3], [4]]
        selected, costs = self.abc.select_survivors(population, [(0, 3), (1, 2), (2, 1), (3, 0), (4, 4)], 2)
        self.assertEqual(selected, [[0], [3]])
        self.assertEqual(costs, [(0, 3), (3, 0)])
        selected[0][0] = 99
        self.assertEqual(population[0], [0])

    def test_run_is_bounded_repeatable_and_close_to_known_front(self):
        first = self.abc.run(population_size=40, generations=50, seed=7)
        self.assertEqual(first, self.abc.run(population_size=40, generations=50, seed=7))
        self.assertEqual(first["evaluations"], 40 * 51)
        self.assertGreater(len(first["pareto_positions"]), 10)
        self.assertLess(sum(p[1]**2 for p in first["pareto_positions"]) / len(first["pareto_positions"]), 0.02)
        for x, y in first["population"]:
            self.assertTrue(0 <= x <= 2 and -2 <= y <= 2)
        for i, cost in enumerate(first["pareto_costs"]):
            self.assertFalse(any(self.abc.dominates(other, cost) for j, other in enumerate(first["pareto_costs"]) if i != j))

    def test_invalid_population_is_rejected(self):
        with self.assertRaises(ValueError):
            self.abc.run(population_size=1)


if __name__ == "__main__":
    unittest.main()

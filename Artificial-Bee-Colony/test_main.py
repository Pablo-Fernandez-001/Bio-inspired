"""Run: python -B -m unittest discover -s Artificial-Bee-Colony -v."""

import importlib.util
import math
from pathlib import Path
import random
import unittest


def load_example():
    path = Path(__file__).with_name("main.py")
    spec = importlib.util.spec_from_file_location("abc_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FixedRandom:
    """Choose the first coordinate/partner and a known perturbation for unit checks."""

    def __init__(self, phi):
        self.phi = phi

    def randrange(self, stop):
        return 0

    def uniform(self, lower, upper):
        return self.phi


class BeeColonyTests(unittest.TestCase):
    def setUp(self):
        self.example = load_example()

    def test_rastrigin_has_known_reference_values(self):
        self.assertEqual(self.example.rastrigin([0.0, 0.0]), 0.0)
        self.assertAlmostEqual(self.example.rastrigin([1.0, -1.0]), 2.0)

    def test_probabilities_favor_lower_costs_and_handle_negative_values(self):
        sources = [{"value": value} for value in [0.0, 1.0, 5.0]]
        probabilities = self.example.selection_probabilities(sources)
        for actual, expected in zip(probabilities, [0.6, 0.3, 0.1]):
            self.assertAlmostEqual(actual, expected)
        sources = [{"value": value} for value in [-1e308, -2.0, 0.0, 1e308]]
        probabilities = self.example.selection_probabilities(sources)
        self.assertAlmostEqual(sum(probabilities), 1.0)
        self.assertTrue(all(math.isfinite(p) and p >= 0 for p in probabilities))
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))

    def test_neighbor_changes_one_coordinate_clips_and_keeps_parent(self):
        sources = [{"position": [1.0, 0.3]}, {"position": [-1.0, -0.4]}]
        candidate = self.example.neighbor(0, sources, [(-1.5, 1.5)] * 2, FixedRandom(0.5))
        self.assertEqual(candidate, [1.5, 0.3])
        self.assertEqual(sources[0]["position"], [1.0, 0.3])

    def test_greedy_selection_resets_or_increments_trials(self):
        sources = [
            {"position": [1.0], "value": 1.0, "trials": 4},
            {"position": [-1.0], "value": 1.0, "trials": 0},
        ]
        objective = lambda position: position[0] ** 2
        self.example.improve(0, sources, [(-2, 2)], objective, FixedRandom(-0.5))
        self.assertEqual(sources[0], {"position": [0.0], "value": 0.0, "trials": 0})
        self.example.improve(0, sources, [(-2, 2)], objective, FixedRandom(0.5))
        self.assertEqual(sources[0]["position"], [0.0])
        self.assertEqual(sources[0]["trials"], 1)
        self.example.improve(0, sources, [(-2, 2)], objective, FixedRandom(0.0))
        self.assertEqual(sources[0]["trials"], 2)

    def test_flat_landscape_triggers_scouts_without_losing_best_memory(self):
        bounds = [(-1, 1)] * 2
        rng = random.Random(7)
        initial_best = [rng.uniform(lower, upper) for lower, upper in bounds]
        result = self.example.artificial_bee_colony(
            lambda position: 1.0, bounds, food_sources=4, cycles=5, limit=1, seed=7
        )
        self.assertEqual(result["scout_resets"], 5)
        self.assertEqual(result["best_position"], initial_best)
        self.assertEqual(result["history"], [1.0] * 6)
        self.assertEqual(result["evaluations"], 4 + 2 * 4 * 5 + 5)

    def test_evaluations_respect_bounds_and_are_counted(self):
        evaluated = []
        bounds = [(-2, 3), (5, 8)]

        def objective(position):
            self.assertEqual(len(position), 2)
            for value, (lower, upper) in zip(position, bounds):
                self.assertTrue(lower <= value <= upper)
            evaluated.append(position[:])
            return sum(value ** 2 for value in position)

        result = self.example.artificial_bee_colony(
            objective, bounds, food_sources=6, cycles=20, limit=4
        )
        self.assertEqual(result["evaluations"], len(evaluated))
        self.assertAlmostEqual(result["best_value"], sum(x*x for x in result["best_position"]))
        self.assertEqual(result["history"], sorted(result["history"], reverse=True))

    def test_final_scout_discovery_can_become_the_returned_best(self):
        observed = []

        def flat_objective(position):
            observed.append(position[:])
            return 1.0

        settings = dict(food_sources=4, cycles=1, limit=1, seed=7)
        self.example.artificial_bee_colony(flat_objective, [(-1, 1)], **settings)
        scout_position = observed[-1]
        # All proposals tie until the last scout finds this special location.
        result = self.example.artificial_bee_colony(
            lambda position: 0.0 if position == scout_position else 1.0,
            [(-1, 1)], **settings
        )
        self.assertEqual(result["best_value"], 0.0)
        self.assertEqual(result["best_position"], scout_position)
        self.assertEqual(result["history"], [1.0, 0.0])

    def test_same_optimizer_can_fit_a_straight_line(self):
        data = [(-2, -3), (-1, -1), (0, 1), (1, 3), (2, 5)]

        def mean_squared_error(parameters):
            slope, intercept = parameters
            return sum((slope*x + intercept - y)**2 for x, y in data) / len(data)

        result = self.example.artificial_bee_colony(
            mean_squared_error, [(-5, 5)] * 2, cycles=100
        )
        self.assertLess(result["best_value"], 1e-8)
        self.assertAlmostEqual(result["best_position"][0], 2.0, places=4)
        self.assertAlmostEqual(result["best_position"][1], 1.0, places=4)

    def test_demo_reaches_small_error_reproducibly_without_global_rng_changes(self):
        state = random.getstate()
        first = self.example.artificial_bee_colony(self.example.rastrigin, [(-5.12, 5.12)] * 2)
        second = self.example.artificial_bee_colony(self.example.rastrigin, [(-5.12, 5.12)] * 2)
        self.assertEqual(first, second)
        self.assertEqual(random.getstate(), state)
        self.assertLess(first["best_value"], 1e-6)
        self.assertEqual(len(first["history"]), 301)

    def test_invalid_settings_and_nonfinite_objectives_are_rejected(self):
        for bounds in ([], [(1, 1)], [(2, 1)], [(0, math.inf)], [(0, math.nan)]):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                self.example.artificial_bee_colony(lambda position: 0, bounds)
        for setting in ({"food_sources": 1}, {"cycles": 0}, {"limit": 0},
                        {"food_sources": 2.5}, {"cycles": 1.5}, {"limit": 0.5}):
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                self.example.artificial_bee_colony(lambda position: 0, [(-1, 1)], **setting)
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.example.artificial_bee_colony(lambda position: value, [(-1, 1)])


if __name__ == "__main__":
    unittest.main()

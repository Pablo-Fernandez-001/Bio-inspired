"""Checks for the course's absolute-difference DE variant."""

import contextlib
import importlib.util
import io
from pathlib import Path
import random
import unittest
from unittest.mock import patch


class DifferentialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("de_course", Path(__file__).with_name("main.py"))
        cls.algorithm = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            spec.loader.exec_module(cls.algorithm)
        if output.getvalue():
            raise AssertionError("Importing must not run the experiment.")

    def test_nutrient_cost_is_silent_and_scale_invariant(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            cost = self.algorithm.divergence([100, 0, 0, 0, 0])
        self.assertEqual(output.getvalue(), "")
        self.assertAlmostEqual(cost, 79.6969696969697)
        self.assertAlmostEqual(cost, self.algorithm.divergence([200, 0, 0, 0, 0]))

    def test_invalid_food_quantities_are_rejected(self):
        for dish in ([0] * 5, [-1, 1, 1, 1, 1], [1, 2], [float("nan")] * 5):
            with self.subTest(dish=dish), self.assertRaises(ValueError):
                self.algorithm.divergence(dish)

    def test_donors_are_distinct_individuals_even_with_equal_values(self):
        population = [[1] * 5 for _ in range(4)]
        donors = self.algorithm.select3(population[0], population, rng=random.Random(7))
        self.assertEqual(len({id(donor) for donor in donors}), 3)
        self.assertTrue(all(donor is not population[0] for donor in donors))

    def test_variation_preserves_the_course_absolute_difference(self):
        rng = random.Random(7)
        with patch.object(rng, "random", return_value=0):
            child = self.algorithm.mutation([0, 0], [[2, 4], [5, 1], [1, 3]], rng=rng)
        self.assertEqual(child, [5.2, 5.6])

    def test_every_target_is_evaluated_once_per_generation(self):
        result = self.algorithm.run(population_size=5, generations=12, seed=7)
        self.assertEqual(result, self.algorithm.run(population_size=5, generations=12, seed=7))
        self.assertEqual(result["evaluations"], 65)
        self.assertEqual(len(result["history"]), 13)
        self.assertEqual(result["history"], sorted(result["history"], reverse=True))
        self.assertAlmostEqual(result["best_value"], self.algorithm.divergence(result["best_vector"]))
        self.assertTrue(all(value >= 0 for value in result["best_vector"]))


if __name__ == "__main__":
    unittest.main()

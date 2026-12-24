import importlib.util
from pathlib import Path
import unittest

import numpy as np


def load():
    spec = importlib.util.spec_from_file_location("cma_example", Path(__file__).with_name("main.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CMATests(unittest.TestCase):
    def test_rotated_objective_has_known_minimum(self):
        abc = load()
        self.assertEqual(abc.rotated_ellipsoid(np.zeros(2)), 0)
        self.assertAlmostEqual(abc.rotated_ellipsoid(np.array([1.0, 1.0])), 2.0)

    def test_sphere_converges_and_counts_evaluations(self):
        abc = load()
        result = abc.run(lambda x: float(x @ x), [3, -2], 1.0, generations=150, seed=7)
        self.assertLess(result["best_value"], 1e-10)
        self.assertEqual(result["evaluations"], 1 + 150*6)
        self.assertEqual(len(result["history"]), 151)
        self.assertEqual(result["history"], sorted(result["history"], reverse=True))
        self.assertTrue(np.all(np.linalg.eigvalsh(result["covariance"]) > 0))
        self.assertTrue(np.isfinite(result["sigma"]) and result["sigma"] > 0)
        self.assertAlmostEqual(result["best_value"], sum(x*x for x in result["best_position"]))

    def test_rotation_is_learned_and_results_repeat(self):
        abc = load()
        first = abc.run(abc.rotated_ellipsoid, [3, 3], 1.0, generations=100)
        second = abc.run(abc.rotated_ellipsoid, [3, 3], 1.0, generations=100)
        self.assertEqual(first["history"], second["history"])
        self.assertLess(first["best_value"], 1e-8)
        covariance = first["covariance"]
        self.assertGreater(abs(covariance[0, 1]), 0.3*np.sqrt(covariance[0, 0]*covariance[1, 1]))

    def test_invalid_inputs_and_scores_are_rejected(self):
        abc = load()
        for mean, sigma, generations in (([], 1, 2), ([1], 0, 2), ([float("nan")], 1, 2), ([1], 1, 0)):
            with self.assertRaises(ValueError):
                abc.run(lambda x: 0.0, mean, sigma, generations=generations)
        with self.assertRaises(ValueError):
            abc.run(lambda x: float("nan"), [1], 1)


if __name__ == "__main__":
    unittest.main()

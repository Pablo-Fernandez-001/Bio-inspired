"""Tests: python -B -m unittest discover -s Clonal-Selection-Algorithm -v"""

import importlib.util
from pathlib import Path
import random
import unittest


def load(kind):
    path = Path(__file__).with_name(f"[Extra]_{kind}_main.py")
    spec = importlib.util.spec_from_file_location(kind, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NegativeSelectionTests(unittest.TestCase):
    def test_detectors_reject_self_and_recognize_nonself(self):
        algorithm = load("negative_selection")
        random.seed(7)
        normal = [0] * 8
        detectors = algorithm.generate_detectors([normal], quant=12, radius=2)
        self.assertEqual(len(detectors), 12)
        self.assertTrue(all(algorithm.distance(d, normal) > 2 for d in detectors))
        self.assertFalse(algorithm.is_anomaly(normal, detectors, radius=2))
        self.assertTrue(algorithm.is_anomaly(detectors[0], detectors, radius=2))

    def test_impossible_detector_population_has_bounded_search(self):
        algorithm = load("negative_selection")
        with self.assertRaises(ValueError):
            algorithm.generate_detectors([[0], [1]], quant=1, radius=0,
                                         max_attempts=10)


class ImmuneNetworkTests(unittest.TestCase):
    def test_suppression_keeps_best_of_similar_antibodies(self):
        algorithm = load("immune_network")
        target = [1, 1, 1, 1]
        population = [[1, 1, 1, 0], target[:], [0, 0, 0, 0], target[:]]
        memory = algorithm.suppress(population, target, radius=1)
        self.assertEqual(memory, [target, [0, 0, 0, 0]])

    def test_network_preserves_best_and_does_not_change_antigen(self):
        algorithm = load("immune_network")
        random.seed(7)
        target = algorithm.number[:]
        memory, history = algorithm.run_network(target, generations=40)
        self.assertEqual(target, algorithm.number)
        self.assertEqual(history, sorted(history))
        self.assertGreater(history[-1], history[0])
        for i, antibody in enumerate(memory):
            for other in memory[i + 1:]:
                self.assertGreater(algorithm.distance(antibody, other), 3)


class DendriticCellTests(unittest.TestCase):
    def test_safe_and_dangerous_contexts(self):
        algorithm = load("dendritic_cells")
        random.seed(7)
        safe = algorithm.dendritic_algorithm([("normal", 0, 0, 1)] * 20)
        danger = algorithm.dendritic_algorithm([("altered", 1, 1, 0)] * 20)
        self.assertEqual(safe["normal"], 0)
        self.assertEqual(danger["altered"], 1)
        self.assertEqual(algorithm.dendritic_algorithm([]), {})

    def test_antigen_identity_does_not_determine_context(self):
        algorithm = load("dendritic_cells")
        random.seed(7)
        # The same antigen receives a different context depending on the signals.
        danger = algorithm.dendritic_algorithm([("eight", 1, 1, 0)])
        safe = algorithm.dendritic_algorithm([("eight", 0, 0, 1)])
        self.assertEqual(danger["eight"], 1)
        self.assertEqual(safe["eight"], 0)


if __name__ == "__main__":
    unittest.main()

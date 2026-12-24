"""Run from the repository root: python -B -m unittest discover -s NEAT -v."""

import importlib.util
from pathlib import Path
import unittest

import neat


def load_example():
    path = Path(__file__).with_name("main.py")
    spec = importlib.util.spec_from_file_location("neat_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NeatExampleTests(unittest.TestCase):
    def test_constant_half_output_scores_three(self):
        example = load_example()
        network = neat.nn.FeedForwardNetwork(
            [-1, -2], [0], [(0, lambda value: 0.5, sum, 0.0, 1.0, [])]
        )
        self.assertEqual(example.score_network(network), 3.0)

    def test_known_xor_network_gets_high_score_and_correct_classes(self):
        example = load_example()
        sigmoid = neat.activations.sigmoid_activation
        # OR and NAND feed an AND node, providing a known nonlinear XOR solution.
        network = neat.nn.FeedForwardNetwork([-1, -2], [0], [
            (1, sigmoid, sum, -0.5, 1.0, [(-1, 1.0), (-2, 1.0)]),
            (2, sigmoid, sum, 1.5, 1.0, [(-1, -1.0), (-2, -1.0)]),
            (0, sigmoid, sum, -1.5, 1.0, [(1, 1.0), (2, 1.0)]),
        ])
        self.assertGreater(example.score_network(network), 3.9)
        for inputs, expected in example.XOR_CASES:
            self.assertEqual(int(network.activate(inputs)[0] >= 0.5), expected)

    def test_real_population_can_evolve_and_scores_match_evaluator(self):
        example = load_example()
        winner, config = example.run(generations=2, seed=7, verbose=False)
        network = neat.nn.FeedForwardNetwork.create(winner, config)
        self.assertAlmostEqual(winner.fitness, example.score_network(network))
        self.assertGreaterEqual(winner.fitness, 0.0)
        self.assertLessEqual(winner.fitness, 4.0)
        self.assertEqual(config.genome_config.num_inputs, 2)
        self.assertEqual(config.genome_config.num_outputs, 1)


if __name__ == "__main__":
    unittest.main()

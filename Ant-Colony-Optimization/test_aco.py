"""Regression tests for both course graphs and their shared ACO implementation."""

import contextlib
import copy
import importlib
import importlib.util
import io
import math
from pathlib import Path
import random
import unittest
from unittest.mock import patch


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()) as output:
        spec.loader.exec_module(module)
    if output.getvalue():
        raise AssertionError("Importing an example must not run or print a search.")
    return module


class AntColonyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.four = load("aco_four", "main.py")
        cls.five = load("aco_five", "five_nodes_problem.py")
        cls.core = importlib.import_module("aco")

    def graph(self, example=None):
        example = self.four if example is None else example
        return self.core.prepare_graph(example.EDGE_DATA, "A", example.DESTINATION)

    def test_graphs_match_the_supplied_images(self):
        four, starters = self.graph()
        five, _ = self.graph(self.five)
        self.assertEqual(len(four), 7)
        self.assertEqual(len(five), 11)
        self.assertEqual(starters, ("AB", "AC", "AD"))
        self.assertEqual(four["AC"]["next"], ("CB", "CD"))
        self.assertEqual(four["BC"]["distance"], 9)
        self.assertEqual(four["CB"]["distance"], 9)
        self.assertNotIn("AD", five)
        self.assertEqual(five["BD"]["next"], ("DE", "DC"))

    def test_course_probabilities_have_the_exact_expected_ratios(self):
        four, starters = self.graph()
        probabilities = self.core.selection_probabilities(starters, four)
        for actual, expected in zip(probabilities, (77 / 149, 44 / 149, 28 / 149)):
            self.assertAlmostEqual(actual, expected)
        five, starters = self.graph(self.five)
        for actual, expected in zip(self.core.selection_probabilities(starters, five), (1 / 2, 5 / 12, 1 / 12)):
            self.assertAlmostEqual(actual, expected)

    def test_probability_calculation_handles_extreme_finite_ratios(self):
        records = (("AD", (), 1e-300, 1e300), ("AB", ("BD",), 1e300, 1e-300),
                   ("BD", (), 1, 1))
        graph, choices = self.core.prepare_graph(records, "A", "D")
        probabilities = self.core.selection_probabilities(choices, graph)
        self.assertTrue(all(math.isfinite(value) for value in probabilities))
        self.assertAlmostEqual(sum(probabilities), 1)

    def test_roulette_selection_handles_zero_and_near_one_draws(self):
        graph, choices = self.graph()
        rng = random.Random(7)
        with patch.object(rng, "random", return_value=0):
            self.assertEqual(self.core.choose_edge(choices, graph, rng), "AB")
        with patch.object(rng, "random", return_value=math.nextafter(1, 0)):
            self.assertEqual(self.core.choose_edge(choices, graph, rng), "AD")
        with self.assertRaises(ValueError):
            self.core.selection_probabilities(("missing",), graph)

    def test_every_generated_ant_reaches_the_destination(self):
        for example in (self.four, self.five):
            graph, starters = self.graph(example)
            rng = random.Random(12)
            for _ in range(100):
                path = self.core.ant(graph, starters, example.DESTINATION, rng)
                self.assertGreater(self.core.path_length(path, graph, "A", example.DESTINATION), 0)
                self.assertEqual(path[-1][-1], example.DESTINATION)

    def test_route_length_rejects_missing_disconnected_and_incomplete_routes(self):
        graph, _ = self.graph(self.five)
        self.assertEqual(self.core.path_length(["AB", "BD", "DE"], graph, "A", "E"), 15)
        # The image permits revisiting C via distinct edges; do not add a node tabu rule.
        self.assertEqual(self.core.path_length(["AC", "CB", "BD", "DC", "CE"], graph, "A", "E"), 50)
        for path in ([], ["AD"], ["AC", "BD", "DE"], ["AB", "BD"], ["BC", "CE"]):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.core.path_length(path, graph, "A", "E")

    def test_graph_validation_rejects_bad_data_before_search(self):
        bad_graphs = (
            (("AD", (), 0, 1),),
            (("AD", (), 1, math.nan),),
            (("AD", (), math.inf, 1),),
            (("AB", ("missing",), 1, 1),),
            (("AB", ("CD",), 1, 1), ("CD", (), 1, 1)),
            (("AB", (), 1, 1),),
            (("AD", (), 1, 1), ("AD", (), 2, 1)),
            (("AB", ("BD", "BD"), 1, 1), ("BD", (), 1, 1)),
            (("AB", ("BC",), 1, 1), ("BC", ("CB",), 1, 1),
             ("CB", ("BC", "BD"), 1, 1), ("BD", (), 1, 1)),
        )
        for records in bad_graphs:
            with self.subTest(records=records), self.assertRaises(ValueError):
                self.core.prepare_graph(records, "A", "D")

    def test_evaporation_and_route_deposits_match_the_equations(self):
        graph, _ = self.graph()
        self.core.evaporate(graph, 0.3)
        costs = self.core.update_pheromone([["AB", "BD"], ["AD"]], graph, "A", "D")
        self.assertEqual(costs, [16, 22])
        self.assertAlmostEqual(graph["AB"]["pheromone"], 0.7 + 1 / 16)
        self.assertAlmostEqual(graph["BD"]["pheromone"], 0.7 + 1 / 16)
        self.assertAlmostEqual(graph["AD"]["pheromone"], 0.7 + 1 / 22)
        self.assertAlmostEqual(graph["AC"]["pheromone"], 0.7)

    def test_invalid_route_does_not_partially_update_pheromones(self):
        graph, _ = self.graph()
        before = copy.deepcopy(graph)
        with self.assertRaises(ValueError):
            self.core.update_pheromone([["AB", "BD"], ["unknown"]], graph, "A", "D")
        self.assertEqual(graph, before)

    def test_results_do_not_depend_on_edge_storage_order(self):
        original = self.core.run(self.five.EDGE_DATA, destination="E", seed=11)
        reordered = self.core.run(tuple(reversed(self.five.EDGE_DATA)), destination="E", seed=11)
        self.assertEqual(original, reordered)

    def test_runs_repeat_without_mutating_data_or_global_random_state(self):
        global_state = random.getstate()
        for example, expected in ((self.four, 16), (self.five, 15)):
            before = copy.deepcopy(example.EDGE_DATA)
            result = example.run()
            self.assertEqual(result, example.run())
            self.assertEqual(example.EDGE_DATA, before)
            self.assertEqual(result["best_length"], expected)
            self.assertEqual(result["routes_evaluated"], 50)
            self.assertEqual(len(result["history"]), 10)
            self.assertEqual(result["history"], sorted(result["history"], reverse=True))
            self.assertEqual(len(result["last_paths"]), 5)
        self.assertEqual(random.getstate(), global_state)

    def test_invalid_run_counts_and_evaporation_are_rejected(self):
        for settings in ({"ants": 0}, {"iterations": 0}, {"ants": 1.5},
                         {"evaporation": -0.1}, {"evaporation": 1}, {"evaporation": math.nan}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.four.run(**settings)

    def test_displayed_paths_are_connected_and_complete(self):
        result = self.five.run()
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.core.print_results(result, "A")
        self.assertIn("A -> B -> D -> E", output.getvalue())
        self.assertIn("15", output.getvalue())


if __name__ == "__main__":
    unittest.main()

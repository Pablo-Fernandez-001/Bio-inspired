"""Regression checks for the course flight optimizer."""

import contextlib
import importlib.util
import io
from pathlib import Path
import random
import unittest


def load():
    spec = importlib.util.spec_from_file_location("genetic_course", Path(__file__).with_name("main.py"))
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()) as output:
        spec.loader.exec_module(module)
    if output.getvalue():
        raise AssertionError("Importing must not print or run the search.")
    return module


class GeneticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.algorithm = load()

    def test_included_data_loads_independently_of_working_directory(self):
        flights = self.algorithm.load_flights()
        self.assertIn(("BRU", "FCO"), flights)
        self.assertEqual(len(self.algorithm.flight_domain(flights)), 12)

    def test_cost_uses_separate_outbound_and_return_choices(self):
        flights = {}
        for _, origin in self.algorithm.PEOPLE:
            flights[(origin, "FCO")] = [("08:00", "09:00", 10), ("09:00", "10:00", 100)]
            flights[("FCO", origin)] = [("17:00", "18:00", 20), ("18:00", "19:00", 200)]
        schedule = [0, 1] + [1, 0] * 5
        # Tickets: 210 + 5*120; waiting: 60 on arrival and 60 before return.
        self.assertEqual(self.algorithm.fitness_function(schedule, flights), 930)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.algorithm.print_schedule(schedule, flights)
        self.assertIn("810", output.getvalue())

    def test_mutation_always_returns_an_independent_valid_schedule(self):
        domain = [(0, 9)] * 12
        parent = [9] * 12
        unchanged = self.algorithm.mutation(domain, parent, 0, rng=random.Random(7))
        self.assertEqual(unchanged, parent)
        self.assertIsNot(unchanged, parent)
        for value in (0, 9):
            child = self.algorithm.mutation(domain, [value] * 12, 1, rng=random.Random(7))
            self.assertTrue(all(0 <= gene <= 9 for gene in child))
            self.assertEqual(sum(a != b for a, b in zip(child, [value] * 12)), 1)
        self.assertEqual(parent, [9] * 12)

    def test_search_returns_best_evaluated_candidate_and_is_repeatable(self):
        evaluated = []

        def objective(candidate):
            cost = sum(candidate)
            evaluated.append(cost)
            return cost

        settings = dict(population_size=12, number_of_generations=10, seed=7)
        solution = self.algorithm.genetic_algorithm([(0, 9)] * 4, objective, **settings)
        self.assertEqual(sum(solution), min(evaluated))
        self.assertEqual(len(evaluated), 12 + 10 * (12 - 2))
        self.assertEqual(solution, self.algorithm.genetic_algorithm([(0, 9)] * 4, sum, **settings))

    def test_invalid_settings_and_nonfinite_objective_are_rejected(self):
        for settings in ({"population_size": 1}, {"elitism": 0}, {"number_of_generations": 0},
                         {"mutation_probability": 1.1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.algorithm.genetic_algorithm([(0, 1)] * 2, sum, **settings)
        with self.assertRaises(ValueError):
            self.algorithm.genetic_algorithm([(0, 1)] * 2, lambda _: float("nan"))


if __name__ == "__main__":
    unittest.main()

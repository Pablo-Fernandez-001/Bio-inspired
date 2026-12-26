"""Regression tests for the course time-allocation PSO."""

import contextlib
import importlib.util
import io
import math
from pathlib import Path
import random
import unittest
from unittest.mock import patch


class ParticleSwarmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("pso_course", Path(__file__).with_name("main.py"))
        cls.algorithm = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            spec.loader.exec_module(cls.algorithm)
        if output.getvalue():
            raise AssertionError("Importing must not initialize a swarm or print results.")

    def test_objective_matches_the_course_and_known_optimum(self):
        self.assertEqual([len(row) for row in self.algorithm.PROFILES], [6, 6, 6])
        self.assertAlmostEqual(self.algorithm.evaluate([1] * 6), 17 / 39)
        self.assertAlmostEqual(self.algorithm.evaluate([2, 2.5, 1, 2, 4, 1.5]), 71 / 78)
        self.assertEqual(self.algorithm.evaluate([0] * 6), 0)
        self.assertEqual(self.algorithm.evaluate([3] * 6), 0.01)

    def test_invalid_positions_and_counts_are_rejected(self):
        for position in ([1] * 7, [-1] * 6, [math.nan] * 6, [math.inf] * 6):
            with self.subTest(position=position), self.assertRaises(ValueError):
                self.algorithm.evaluate(position)
        for settings in ({"population_size": 0}, {"population_size": 2.5}, {"iterations": 0}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.algorithm.run(**settings)

    def test_initial_memory_is_an_independent_copy_of_the_initial_position(self):
        particle = self.algorithm.particle(rng=random.Random(7))
        self.assertEqual(particle["position"], particle["best_position"])
        self.assertIsNot(particle["position"], particle["best_position"])
        self.assertEqual(particle["velocity"], [0] * 6)
        self.assertEqual(particle["value"], particle["best_value"])

    def test_velocity_uses_its_own_state_and_course_scalar_random_factors(self):
        particle = {"position": [1.0] * 6, "velocity": [0.2] * 6,
                    "best_position": [0.5] * 6}
        rng = random.Random(7)
        with patch.object(rng, "random", side_effect=[0.2, 0.8]) as draws:
            velocity = self.algorithm.new_velocity(particle, [0.0] * 6, rng=rng)
        self.assertEqual(draws.call_count, 2)
        # .8*.2 + .5*.2*(.5-1) + .5*.8*(0-1) = -.29.
        self.assertTrue(all(math.isclose(value, -0.29) for value in velocity))

    def test_position_repair_enforces_nonnegative_time_and_total_budget(self):
        original = [-2.0, 10.0, 4.0, 2.0, 3.0, 1.0]
        repaired = self.algorithm.repair_position(original)
        self.assertEqual(original, [-2.0, 10.0, 4.0, 2.0, 3.0, 1.0])
        self.assertTrue(all(value >= 0 for value in repaired))
        self.assertLessEqual(math.fsum(repaired), 13)
        self.assertAlmostEqual(math.fsum(repaired), 13)
        self.assertEqual(self.algorithm.repair_position([0] * 6), [0] * 6)
        # Exercise rounding near the shared boundary without accepting penalized particles.
        rng = random.Random(11)
        for _ in range(500):
            proposal = [rng.uniform(-10, 100) for _ in range(6)]
            repaired = self.algorithm.repair_position(proposal)
            self.assertLessEqual(math.fsum(repaired), 13)
            self.assertNotEqual(self.algorithm.evaluate(repaired), 0.01)

    def test_a_move_computes_one_velocity_and_keeps_historical_personal_best(self):
        particle = self.algorithm.particle(rng=random.Random(7))
        particle["position"] = [1.0] * 6
        particle["value"] = self.algorithm.evaluate(particle["position"])
        particle["best_position"] = [2, 2.5, 1, 2, 4, 1.5]
        particle["best_value"] = 71 / 78
        with patch.object(self.algorithm, "new_velocity", return_value=[5.0] * 6) as update:
            child = self.algorithm.new_particle(particle, particle["best_position"])
        self.assertEqual(update.call_count, 1)
        self.assertEqual(particle["position"], [1.0] * 6)
        self.assertEqual(child["best_position"], particle["best_position"])
        self.assertIsNot(child["best_position"], particle["best_position"])
        for before, after, velocity in zip(particle["position"], child["position"], child["velocity"]):
            self.assertAlmostEqual(after, before + velocity)
        self.assertLessEqual(math.fsum(child["position"]), 13)

    def test_global_best_is_a_copy_of_historical_memory(self):
        swarm = self.algorithm.population(3, rng=random.Random(7))
        swarm[1]["best_position"] = [2, 2.5, 1, 2, 4, 1.5]
        swarm[1]["best_value"] = 71 / 78
        best = self.algorithm.gbest(swarm)
        self.assertAlmostEqual(best["value"], 71 / 78)
        best["position"][0] = 0
        self.assertEqual(swarm[1]["best_position"][0], 2)

    def test_run_is_repeatable_feasible_and_counts_only_new_evaluations(self):
        global_state = random.getstate()
        objective = self.algorithm.evaluate
        with patch.object(self.algorithm, "evaluate", wraps=objective) as evaluate:
            result = self.algorithm.run(population_size=12, iterations=30, seed=7)
        self.assertEqual(result, self.algorithm.run(population_size=12, iterations=30, seed=7))
        self.assertEqual(random.getstate(), global_state)
        self.assertEqual(evaluate.call_count, 12 * 31)
        self.assertEqual(result["evaluations"], evaluate.call_count)
        self.assertEqual(len(result["history"]), 31)
        self.assertEqual(result["history"], sorted(result["history"]))
        self.assertGreater(result["best_value"], result["history"][0])
        self.assertLessEqual(result["best_value"], 71 / 78 + 1e-12)
        self.assertAlmostEqual(result["best_value"], objective(result["best_position"]))
        for call in evaluate.call_args_list:
            self.assertTrue(all(value >= 0 for value in call.args[0]))
            self.assertLessEqual(math.fsum(call.args[0]), 13)

    def test_plot_reports_the_complete_archived_history(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        history = [0.5, 0.6, 0.7]
        try:
            with patch.object(plt, "show") as show:
                self.algorithm.plot_results(history)
            self.assertEqual(show.call_count, 1)
            axis = plt.gcf().axes[0]
            self.assertEqual(axis.lines[0].get_xdata().tolist(), [0, 1, 2])
            self.assertEqual(axis.lines[0].get_ydata().tolist(), history)
            self.assertEqual(axis.lines[0].get_label(), "Best observed fitness")
            plt.gcf().canvas.draw()
        finally:
            plt.close("all")


if __name__ == "__main__":
    unittest.main()

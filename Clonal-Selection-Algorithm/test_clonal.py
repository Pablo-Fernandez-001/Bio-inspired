"""Regression checks for the reviewed course transcription."""

import contextlib
import functools
import importlib.util
import io
from pathlib import Path
import random
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


@functools.cache
def load():
    path = Path(__file__).with_name("main.py")
    spec = importlib.util.spec_from_file_location("clonal_course", path)
    algorithm = importlib.util.module_from_spec(spec)
    output = io.StringIO()
    # Fail on plot side effects while keeping a regressed import safe in headless runs.
    with contextlib.redirect_stdout(output), patch.object(plt, "show", side_effect=lambda: plt.close("all")) as show:
        spec.loader.exec_module(algorithm)
    if show.called:
        raise AssertionError("Importing the module must not show figures.")
    return algorithm, output.getvalue()


class ClonalTests(unittest.TestCase):
    def setUp(self):
        self.algorithm, self.import_output = load()
        random.seed(7)

    def test_import_does_not_run_the_experiment(self):
        self.assertEqual(self.import_output, "")
        self.assertEqual(plt.get_fignums(), [])

    def test_affinity_rejects_mismatched_patterns(self):
        self.assertEqual(self.algorithm.affinity(self.algorithm.number, self.algorithm.number), 121)
        with self.assertRaises(ValueError):
            self.algorithm.affinity([0], [0, 1])

    def test_cloning_preserves_the_exact_budget_and_handles_zero_scores(self):
        bests = [[1, [0, 0]], [1, [0, 1]], [1, [1, 0]], [1, [1, 1]]]
        self.assertEqual(len(self.algorithm.cloning(2, bests)), 2)
        self.assertEqual(len(self.algorithm.cloning(17, bests)), 17)
        zeros = [[0, [0, 0]], [0, [1, 1]]]
        self.assertEqual(len(self.algorithm.cloning(5, zeros)), 5)

    def test_clones_do_not_share_pixel_lists_with_parents_or_each_other(self):
        parent = [0, 1]
        clones = self.algorithm.cloning(3, [[2, parent]])
        clones[0][1][0] = 1
        self.assertEqual(parent, [0, 1])
        self.assertEqual(clones[1][1], [0, 1])

    def test_zero_mutation_probability_never_flips_even_on_a_zero_draw(self):
        pattern = self.algorithm.number[:]
        clones = [[121, pattern]]
        with patch.object(self.algorithm.random, "random", return_value=0.0):
            mutated = self.algorithm.hypermutation(clones, 0.1)
        self.assertEqual(mutated, [pattern])
        mutated[0][0] = 1
        self.assertEqual(pattern[0], 0)

    def test_image_contains_every_row_and_pixel(self):
        image = self.algorithm.antibody_image(self.algorithm.number)
        self.assertEqual(image.shape, (11, 11))
        self.assertEqual(image.reshape(-1).tolist(), self.algorithm.number)

    def test_run_tracks_real_best_and_keeps_population_size(self):
        result = self.algorithm.run_algorithm()
        self.assertEqual(len(result["population"]), 30)
        self.assertEqual(len(result["history"]), 101)
        final_best = max(self.algorithm.affinity(item, self.algorithm.number) for item in result["population"])
        self.assertEqual(result["history"][-1]["current_best"], final_best)
        archived = [row["best_so_far"] for row in result["history"]]
        self.assertEqual(archived, sorted(archived))
        self.assertEqual(self.algorithm.affinity(result["best"], self.algorithm.number), archived[-1])
        self.assertGreater(archived[-1], archived[0])

    def test_plots_use_complete_images_and_labeled_histories(self):
        result = self.algorithm.run_algorithm(generations=2)
        try:
            with patch.object(plt, "show") as show:
                self.algorithm.plot_results(result)
            self.assertEqual(show.call_count, 1)
            images = [image for number in plt.get_fignums() for axis in plt.figure(number).axes for image in axis.images]
            self.assertEqual(len(images), 2)
            self.assertTrue(all(image.get_array().shape == (11, 11) for image in images))
            curves = {line.get_label(): line for number in plt.get_fignums()
                      for axis in plt.figure(number).axes for line in axis.lines}
            self.assertEqual(curves["Current population best"].get_ydata().tolist(),
                             [row["current_best"] for row in result["history"]])
            self.assertEqual(curves["Best observed so far"].get_ydata().tolist(),
                             [row["best_so_far"] for row in result["history"]])
            for number in plt.get_fignums():
                plt.figure(number).canvas.draw()
        finally:
            plt.close("all")

    def test_invalid_run_settings_and_mutation_factor(self):
        for settings in ({"population_size": 3, "selected_count": 4}, {"clone_count": 31}, {"generations": 0}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.algorithm.run_algorithm(**settings)
        with self.assertRaises(ValueError):
            self.algorithm.hypermutation([], 1.1)


if __name__ == "__main__":
    unittest.main()

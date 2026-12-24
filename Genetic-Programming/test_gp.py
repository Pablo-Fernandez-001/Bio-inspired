import importlib.util
from pathlib import Path
import random
import unittest


def load():
    spec = importlib.util.spec_from_file_location("gp_example", Path(__file__).with_name("main.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GPTests(unittest.TestCase):
    def test_known_expression_and_protected_division(self):
        gp = load()
        x = ("x",)
        target = ("add", ("mul", x, x), ("add", x, ("const", 1.0)))
        self.assertEqual(gp.mse(target, gp.TRAIN), 0)
        self.assertEqual(gp.evaluate(("div", x, ("const", 0)), 2), 1)
        self.assertIn("x", gp.format_tree(target))
        # Three operators and four terminals make seven nodes.
        self.assertEqual(gp.node_count(target), 7)

    def test_subtree_replacement_is_immutable(self):
        gp = load()
        tree = ("add", ("x",), ("const", 1))
        changed = gp.replace(tree, (1,), ("const", 2))
        self.assertEqual(gp.evaluate(changed, 3), 3)
        self.assertEqual(gp.evaluate(tree, 3), 4)
        self.assertEqual(gp.subtree(tree, (2,)), ("const", 1))

    def test_crossover_and_mutation_respect_maximum_depth(self):
        gp = load()
        rng = random.Random(7)
        a, b = gp.random_tree(rng, 4), gp.random_tree(rng, 4)
        for _ in range(100):
            a = gp.crossover(a, b, rng, 4)
            a = gp.mutate(a, rng, 4)
            self.assertLessEqual(gp.depth(a), 4)
            self.assertLessEqual(gp.node_count(a), 31)
        self.assertEqual(gp.depth(("x",)), 0)

    def test_training_finds_a_generalizing_formula_reproducibly(self):
        gp = load()
        first = gp.run()
        self.assertEqual(first, gp.run())
        self.assertLess(first["train_mse"], 1e-8)
        self.assertLess(first["test_mse"], 1e-8)
        self.assertEqual(first["history"], sorted(first["history"], reverse=True))
        self.assertLessEqual(gp.depth(first["tree"]), 5)
        self.assertEqual(first["evaluations"], 100*81)

    def test_invalid_settings(self):
        gp = load()
        with self.assertRaises(ValueError):
            gp.run(population_size=1)


if __name__ == "__main__":
    unittest.main()

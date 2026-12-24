import importlib.util
from pathlib import Path
import random
import unittest


def load():
    spec = importlib.util.spec_from_file_location("colosseum_example", Path(__file__).with_name("main.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fighter(name, genome):
    return {"id": name, "genome": genome[:], "parents": ()}


class ColosseumTests(unittest.TestCase):
    def test_duels_are_antisymmetric_and_demonstrate_a_cycle(self):
        arena = load()
        rock, paper, scissors = [12, 0, 0], [0, 12, 0], [0, 0, 12]
        self.assertEqual(arena.duel(rock, scissors), 1)
        self.assertEqual(arena.duel(scissors, paper), 1)
        self.assertEqual(arena.duel(paper, rock), 1)
        self.assertEqual(arena.duel(rock, paper), -arena.duel(paper, rock))
        self.assertAlmostEqual(arena.duel([6, 3, 3], [2, 8, 2]), -0.125)

    def test_uniform_policy_has_zero_exploitability(self):
        arena = load()
        self.assertEqual(arena.exploitability([4, 4, 4]), 0)
        self.assertEqual(arena.exploitability([12, 0, 0]), 1)
        for rival in ([12, 0, 0], [0, 12, 0], [0, 0, 12], [7, 3, 2]):
            self.assertAlmostEqual(arena.duel([4, 4, 4], rival), 0)

    def test_round_robin_has_equal_opponents_and_correct_scores(self):
        arena = load()
        population = [fighter("R", [12, 0, 0]), fighter("P", [0, 12, 0]), fighter("S", [0, 0, 12])]
        standings, matches = arena.league(population)
        self.assertEqual(len(matches), 3)
        for row in standings:
            self.assertEqual((row["wins"], row["draws"], row["losses"], row["points"]), (1, 0, 1, 3))
        standings[0]["fighter"]["genome"][0] = 99
        self.assertEqual(population[1]["genome"], [0, 12, 0])

    def test_knockout_supports_odd_sizes_and_logs_draw_lotteries(self):
        arena = load()
        population = [fighter(str(i), [4, 4, 4]) for i in range(5)]
        champion, bracket = arena.knockout(population, random.Random(7))
        played = [event for event in bracket if not event["bye"]]
        self.assertEqual(len(played), 4)
        self.assertTrue(all(event["tie_break"] for event in played))
        self.assertIn(champion["id"], {item["id"] for item in population})
        self.assertTrue(any(event["bye"] for event in bracket))

    def test_reproduction_preserves_budget_and_parents(self):
        arena = load()
        parents = [fighter("A", [8, 2, 2]), fighter("B", [2, 8, 2])]
        rng = random.Random(7)
        for i in range(50):
            child, event = arena.breed(parents[0], parents[1], f"C{i}", rng)
            self.assertEqual(sum(child["genome"]), 12)
            self.assertTrue(all(isinstance(value, int) and value >= 0 for value in child["genome"]))
            expected = event["before_mutation"][:]
            if event["transfer"] is not None:
                source, destination = event["transfer"]
                expected[source] -= 1
                expected[destination] += 1
            self.assertEqual(child["genome"], expected)
            self.assertEqual(child["parents"], ("A", "B"))
        self.assertEqual(parents[0]["genome"], [8, 2, 2])

    def test_run_is_repeatable_and_archive_is_only_a_diagnostic(self):
        arena = load()
        result = arena.run()
        self.assertEqual(result, arena.run())
        self.assertEqual(result["league_matches"], 21 * 12 * 11 // 2)
        self.assertEqual(result["archive_history"], sorted(result["archive_history"], reverse=True))
        self.assertEqual(len(result["population"]), 12)
        self.assertTrue(all(sum(item["genome"]) == 12 for item in result["population"]))

    def test_invalid_genomes_and_settings(self):
        arena = load()
        for genome in ([0, 0, 0], [-1, 1, 1], [1, 2], [1.5, 1, 1]):
            with self.assertRaises(ValueError):
                arena.policy(genome)
        with self.assertRaises(ValueError):
            arena.run(population_size=2)


if __name__ == "__main__":
    unittest.main()

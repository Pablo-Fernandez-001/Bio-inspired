import importlib.util
from pathlib import Path
import unittest


def load():
    spec = importlib.util.spec_from_file_location("islands_example", Path(__file__).with_name("main.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def individual(name, bits):
    return {"id": name, "genome": list(bits), "birth_island": 0, "parents": ()}


class IslandTests(unittest.TestCase):
    def test_ring_migration_is_simultaneous_and_copies_genomes(self):
        model = load()
        islands = [[individual(f"{i}-best", [1, 1, 1]),
                    individual(f"{i}-middle", [1, 0, 0]),
                    individual(f"{i}-worst", [0, 0, 0])] for i in range(3)]
        migrated, events = model.migrate(islands, 1)
        for i in range(3):
            incoming = f"{(i-1)%3}-best"
            self.assertIn(incoming, [item["id"] for item in migrated[i]])
            self.assertNotIn(f"{i}-worst", [item["id"] for item in migrated[i]])
            self.assertEqual(islands[i][2]["id"], f"{i}-worst")
        self.assertEqual(len(events), 3)
        migrated[1][2]["genome"][0] = 0
        self.assertEqual(islands[0][0]["genome"], [1, 1, 1])

    def test_two_migrants_preserve_population_sizes(self):
        model = load()
        islands = [[individual(f"{i}-{j}", [int(j > 0), int(j > 1)]) for j in range(4)] for i in range(3)]
        migrated, events = model.migrate(islands, 2)
        self.assertTrue(all(len(island) == 4 for island in migrated))
        self.assertTrue(all(len(event["migrants"]) == 2 for event in events))

    def test_reproduction_logs_explain_the_actual_child(self):
        model = load()
        result = model.run(generations=3, migration_interval=10)
        self.assertEqual(result["migration_log"], [])
        for event in result["reproduction_log"]:
            expected = event["first"][:event["cut"]] + event["second"][event["cut"]:]
            for index in event["flipped"]:
                expected[index] = 1-expected[index]
            self.assertEqual(expected, event["child"])
            self.assertTrue(all(parent.startswith(f"I{event['island']}-") for parent in event["parents"]))

    def test_migration_schedule_reproducibility_and_archive(self):
        model = load()
        result = model.run()
        self.assertEqual(result, model.run())
        self.assertEqual(len(result["migration_log"]), 4*6)
        self.assertEqual({e["generation"] for e in result["migration_log"]}, {5, 10, 15, 20, 25, 30})
        self.assertEqual(result["best_score"], 24)
        self.assertEqual(result["history"], sorted(result["history"]))
        self.assertTrue(all(len(island) == 12 for island in result["islands"]))

    def test_invalid_migrant_count(self):
        with self.assertRaises(ValueError):
            load().run(migrants=3)


if __name__ == "__main__":
    unittest.main()

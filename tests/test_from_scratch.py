"""Independent educational implementations must work without site-packages."""

import ast
import contextlib
import importlib.util
import io
import math
from pathlib import Path
import subprocess
import struct
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PROJECTS = (
    "Genetic-Algorithms", "Differential-Evolution", "Artifitial-Neural-Networks",
    "Clonal-Selection-Algorithm", "Particle-Swarm-Optimization",
    "Ant-Colony-Optimization", "Artificial-Bee-Colony", "NEAT", "NSGA-II",
    "CMA-ES", "Genetic-Programming", "Island-Model", "Colosseum-Model",
    "Optimization-Benchmarks",
)


def load(project):
    path = ROOT / project / "from_scratch" / "main.py"
    spec = importlib.util.spec_from_file_location("scratch_" + project.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()) as output:
        spec.loader.exec_module(module)
    if output.getvalue():
        raise AssertionError("Import must not execute the demonstration.")
    return module


class TeachingVersionsTests(unittest.TestCase):
    def test_every_project_has_an_independent_standard_library_implementation(self):
        for project in PROJECTS:
            folder = ROOT / project / "from_scratch"
            with self.subTest(project=project):
                self.assertTrue((folder / "main.py").is_file())
                self.assertTrue((folder / "README.md").is_file())
                local = {p.stem for p in folder.glob("*.py")}
                for path in folder.glob("*.py"):
                    tree = ast.parse(path.read_text(encoding="utf-8"))
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Import):
                            imports = [item.name.split(".")[0] for item in node.names]
                        elif isinstance(node, ast.ImportFrom):
                            imports = [(node.module or "").split(".")[0]]
                        else:
                            continue
                        self.assertTrue(all(name in sys.stdlib_module_names or name in local
                                            for name in imports), (path, imports))

    def test_all_entry_points_execute_without_site_packages_from_another_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            for project in PROJECTS:
                folder = ROOT / project / "from_scratch"
                scripts = [folder / "main.py"]
                if project == "Ant-Colony-Optimization":
                    scripts.append(folder / "five_nodes_problem.py")
                if project == "Clonal-Selection-Algorithm":
                    scripts.extend(folder.glob("[[]Extra[]]*_main.py"))
                for script in scripts:
                    with self.subTest(project=project, script=script.name):
                        result = subprocess.run(
                            [sys.executable, "-S", "-B", str(script)],
                            cwd=temporary, capture_output=True, text=True, timeout=90)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertTrue(result.stdout.strip())

    def test_clonal_lists_preserve_all_pixels_and_exact_clone_budget(self):
        module = load("Clonal-Selection-Algorithm")
        image = module.antibody_image(module.number)
        self.assertEqual(len(image), 11)
        self.assertEqual([bit for row in image for bit in row], module.number)
        clones = module.cloning(7, [[10, [1, 0]], [5, [0, 1]]])
        self.assertEqual(len(clones), 7)
        clones[0][1][0] = 0
        self.assertEqual(clones[1][1][0], 1)

    def test_dense_gradient_matches_finite_difference_and_adam_first_step(self):
        module = load("Artifitial-Neural-Networks")
        network = module.Network([2, 3, 2], seed=3)
        sample, label = [0.2, 0.7], 1
        loss, gradients = network.gradients(sample, label)
        self.assertTrue(math.isfinite(loss))
        epsilon = 1e-6
        for layer, rows in enumerate(network.weights):
            for neuron, row in enumerate(rows):
                for coordinate in range(len(row)):
                    original = row[coordinate]
                    row[coordinate] = original + epsilon
                    upper = network.loss(sample, label)
                    row[coordinate] = original - epsilon
                    lower = network.loss(sample, label)
                    row[coordinate] = original
                    self.assertAlmostEqual(gradients[layer][neuron][coordinate],
                                           (upper - lower) / (2 * epsilon), places=5)
        original = network.weights[0][0][0]
        gradient = gradients[0][0][0]
        network.apply_adam(gradients, rate=0.01)
        self.assertAlmostEqual(network.weights[0][0][0],
                               original - 0.01 * gradient / (abs(gradient) + 1e-8))

    def test_dense_training_reduces_loss_and_rejects_invalid_inputs(self):
        module = load("Artifitial-Neural-Networks")
        data = [([1.0, 0.0], 0), ([0.0, 1.0], 1)]
        network = module.Network([2, 4, 2], seed=7)
        initial = sum(network.loss(x, y) for x, y in data)
        history = network.fit(data, epochs=80, batch_size=2, rate=0.03)
        final = sum(network.loss(x, y) for x, y in data)
        self.assertLess(final, initial / 4)
        self.assertEqual(len(history), 80)
        for sample in ([1], [math.nan, 0]):
            with self.assertRaises(ValueError):
                network.predict(sample)
        with self.assertRaises(ValueError):
            network.loss([0, 1], 2)

    def test_local_mnist_loader_checks_headers_lengths_labels_and_scaling(self):
        module = load("Artifitial-Neural-Networks")
        with tempfile.TemporaryDirectory() as temporary:
            image_path, label_path = Path(temporary) / "images", Path(temporary) / "labels"
            images = struct.pack(">IIII", 2051, 1, 28, 28) + bytes([255, 128] + [0]*782)
            labels = struct.pack(">II", 2049, 1) + bytes([3])
            image_path.write_bytes(images)
            label_path.write_bytes(labels)
            data = module.load_idx_pair(image_path, label_path)
            self.assertEqual(len(data[0][0]), 784)
            self.assertEqual(data[0][1], 3)
            self.assertEqual(data[0][0][:2], [1.0, 128 / 255])
            for bad in (images[:10], images[:-1], struct.pack(">IIII", 2051, 1, 14, 56) + images[16:]):
                image_path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    module.load_idx_pair(image_path, label_path)
            image_path.write_bytes(images)
            label_path.write_bytes(labels[:-1] + bytes([10]))
            with self.assertRaises(ValueError):
                module.load_idx_pair(image_path, label_path)

    def test_course_numerical_versions_retain_the_reviewed_models(self):
        import random
        for project in ("Differential-Evolution", "Particle-Swarm-Optimization"):
            spec = importlib.util.spec_from_file_location("reference", ROOT / project / "main.py")
            reference = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(reference)
            self.assertEqual(load(project).run(), reference.run())
        clonal = load("Clonal-Selection-Algorithm")
        state = random.getstate()
        try:
            random.seed(7)
            result = clonal.run_algorithm()
            self.assertEqual(result["history"][0]["best_so_far"], 71)
            self.assertEqual(result["history"][-1]["best_so_far"], 121)
            self.assertEqual(result["best"], clonal.number)
        finally:
            random.setstate(state)

    def test_symmetric_eigensolver_reconstructs_rotated_and_diagonal_matrices(self):
        module = load("CMA-ES")
        for matrix in ([[2.0]], [[2, 1], [1, 2]], [[4, 1, 0], [1, 3, 1], [0, 1, 2]]):
            values, basis = module.symmetric_eigen(matrix)
            for i in range(len(matrix)):
                for j in range(len(matrix)):
                    reconstructed = sum(basis[i][k] * values[k] * basis[j][k]
                                        for k in range(len(matrix)))
                    self.assertAlmostEqual(reconstructed, matrix[i][j], places=9)
                    inner = sum(basis[k][i] * basis[k][j] for k in range(len(matrix)))
                    self.assertAlmostEqual(inner, float(i == j), places=9)

    def test_scratch_cma_converges_and_accounts_for_evaluations(self):
        module = load("CMA-ES")
        result = module.run(module.rotated_ellipsoid, [3, 3], generations=150)
        self.assertLess(result["best_value"], 1e-10)
        self.assertEqual(result["evaluations"], 901)
        self.assertEqual(result, module.run(module.rotated_ellipsoid, [3, 3], generations=150))
        self.assertTrue(all(a >= b for a, b in zip(result["history"], result["history"][1:])))

    def test_neat_innovations_split_crossover_and_cycle_prevention(self):
        import random
        module = load("NEAT")
        tracker, rng = module.Innovations(), random.Random(7)
        first = module.new_genome(tracker, rng)
        second = module.copy_genome(first)
        innovation = min(first["connections"])
        module.split_connection(first, innovation, tracker)
        module.split_connection(second, innovation, tracker)
        self.assertEqual(set(first["connections"]), set(second["connections"]))
        self.assertEqual(set(first["biases"]), set(second["biases"]))
        self.assertFalse(first["connections"][innovation]["enabled"])
        hidden = next(node for node in first["biases"] if node != 0)
        self.assertTrue(module.would_cycle(first, 0, hidden))
        first["fitness"], second["fitness"] = 3.5, 3.0
        child = module.crossover(first, second, rng)
        child["connections"][innovation]["weight"] += 1
        self.assertNotEqual(first["connections"][innovation]["weight"],
                            child["connections"][innovation]["weight"])
        self.assertEqual(module.compatibility(first, first), 0)

    def test_neat_evolves_a_real_population_without_injected_xor_solution(self):
        module = load("NEAT")
        result = module.run(population_size=80, generations=40, seed=7)
        self.assertGreaterEqual(result["best_fitness"], result["history"][0])
        self.assertAlmostEqual(result["best_fitness"], module.score(result["genome"]))
        self.assertEqual(len(result["history"]), len(result["species_history"]))
        self.assertGreater(result["evaluations"], 80)
        self.assertTrue(all(math.isfinite(module.activate(result["genome"], x))
                            for x, _ in module.XOR_CASES))


if __name__ == "__main__":
    unittest.main()

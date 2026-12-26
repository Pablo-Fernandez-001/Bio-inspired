"""Offline preprocessing checks; real model smoke test when TensorFlow is installed."""

import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("ann_course", Path(__file__).with_name("main.py"))
        cls.algorithm = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            spec.loader.exec_module(cls.algorithm)
        if output.getvalue():
            raise AssertionError("Importing must not download data or train a network.")

    def test_preprocessing_preserves_every_pixel_and_uses_float32(self):
        images = np.zeros((2, 28, 28), dtype=np.uint8)
        images[0, -1, -1] = 255
        prepared = self.algorithm.prepare_images(images)
        self.assertEqual(prepared.shape, (2, 784))
        self.assertEqual(prepared.dtype, np.float32)
        self.assertEqual(prepared[0, -1], 1)
        self.assertEqual(images[0, -1, -1], 255)

    def test_labels_keep_all_ten_classes_even_for_a_small_batch(self):
        labels = self.algorithm.prepare_labels(np.array([0, 9]))
        self.assertEqual(labels.shape, (2, 10))
        self.assertEqual(labels.argmax(axis=1).tolist(), [0, 9])
        np.testing.assert_array_equal(labels.sum(axis=1), [1, 1])

    def test_invalid_images_and_labels_are_rejected(self):
        for images in (np.zeros((1, 20, 20)), np.full((1, 28, 28), -1),
                       np.full((1, 28, 28), np.nan)):
            with self.assertRaises(ValueError):
                self.algorithm.prepare_images(images)
        for labels in (np.array([10]), np.array([1.5]), np.array([-1])):
            with self.assertRaises(ValueError):
                self.algorithm.prepare_labels(labels)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV is not installed")
    def test_external_image_uses_the_same_preprocessing(self):
        import cv2

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "digit.png"
            self.assertTrue(cv2.imwrite(str(path), np.full((40, 40), 255, dtype=np.uint8)))
            image = self.algorithm.load_image(path)
            self.assertEqual(image.shape, (1, 784))
            np.testing.assert_array_equal(image, np.ones((1, 784), dtype=np.float32))
            with self.assertRaises(FileNotFoundError):
                self.algorithm.load_image(Path(directory) / "missing.png")

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is not installed")
    def test_actual_model_keeps_the_course_architecture_and_trains_one_batch(self):
        model = self.algorithm.build_model()
        self.assertEqual(model.count_params(), 473631)
        self.assertEqual(model.output_shape, (None, 10))
        loss = model.train_on_batch(np.zeros((2, 784), dtype=np.float32),
                                    self.algorithm.prepare_labels(np.array([0, 1])))
        self.assertTrue(np.all(np.isfinite(loss)))


if __name__ == "__main__":
    unittest.main()

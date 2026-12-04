"""Kiểm thử nhanh các thành phần của thực nghiệm 3."""
import unittest
import numpy as np
import torch

from exp3.functions import f1_sin
from exp3.data import make_evaluation_grids, make_dataset
from exp3.model import FunctionApproximator
from exp3.evaluate import calculate_metrics


class TestExperiment3(unittest.TestCase):
    def test_sine_function(self):
        self.assertAlmostEqual(float(f1_sin(0.0)), 0.0, places=7)
        self.assertAlmostEqual(float(f1_sin(np.pi / 2)), 1.0, places=6)

    def test_dataset_shapes_and_shared_test(self):
        xv, yv, xt, yt = make_evaluation_grids(-np.pi, np.pi, 40, 100)
        d20 = make_dataset(20, 11, -np.pi, np.pi, xv, yv, xt, yt)
        d50 = make_dataset(50, 22, -np.pi, np.pi, xv, yv, xt, yt)
        self.assertEqual(tuple(d20.x_train.shape), (20, 1))
        self.assertEqual(tuple(d50.x_train.shape), (50, 1))
        self.assertTrue(torch.equal(d20.x_test, d50.x_test))
        self.assertTrue(torch.equal(d20.y_test, d50.y_test))

    def test_model_output_shape(self):
        model = FunctionApproximator(32)
        output = model(torch.zeros(7, 1))
        self.assertEqual(tuple(output.shape), (7, 1))

    def test_metrics_perfect_prediction(self):
        metrics = calculate_metrics([0, 1, -1], [0, 1, -1])
        self.assertAlmostEqual(metrics["MAE"], 0.0)
        self.assertAlmostEqual(metrics["RMSE"], 0.0)
        self.assertAlmostEqual(metrics["Max_Error"], 0.0)


if __name__ == "__main__":
    unittest.main()

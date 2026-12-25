# -*- coding: utf-8 -*-
"""C05：逻辑回归偏置梯度与优化行为回归测试。"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import supervised as SV  # noqa: E402


class TestLogisticRegressionGradient(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.X = rng.normal(0.0, 0.5, size=(7, 5))
        self.y = np.array([0, 1, 2, 0, 1, 2, 0])
        self.model = SV.LogisticRegression(lr=0.1, epochs=1, l2=0.2)
        self.model.n_cls_ = 3
        self.model.w_ = rng.normal(0.0, 0.1, size=(5, 3))
        self.model.b_ = rng.normal(0.0, 0.1, size=3)

    def test_weight_and_bias_gradients_match_finite_difference(self):
        loss, grad_w, grad_b = self.model._loss_and_gradients(self.X, self.y)
        self.assertTrue(np.isfinite(loss))

        eps = 1e-5
        numeric_w = np.zeros_like(grad_w)
        for i in range(grad_w.shape[0]):
            for j in range(grad_w.shape[1]):
                original = self.model.w_[i, j]
                self.model.w_[i, j] = original + eps
                plus = self.model._loss_and_gradients(self.X, self.y)[0]
                self.model.w_[i, j] = original - eps
                minus = self.model._loss_and_gradients(self.X, self.y)[0]
                self.model.w_[i, j] = original
                numeric_w[i, j] = (plus - minus) / (2 * eps)

        numeric_b = np.zeros_like(grad_b)
        for j in range(len(grad_b)):
            original = self.model.b_[j]
            self.model.b_[j] = original + eps
            plus = self.model._loss_and_gradients(self.X, self.y)[0]
            self.model.b_[j] = original - eps
            minus = self.model._loss_and_gradients(self.X, self.y)[0]
            self.model.b_[j] = original
            numeric_b[j] = (plus - minus) / (2 * eps)

        np.testing.assert_allclose(grad_w, numeric_w, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(grad_b, numeric_b, rtol=1e-4, atol=1e-5)

    def test_bias_gradient_uses_sum_over_samples(self):
        """偏置梯度应是 sum(P-Y)，不能是 mean(P-Y) 的缩放版本。"""
        P = SV._softmax(self.X @ self.model.w_ + self.model.b_)
        Y = SV._onehot(self.y, self.model.n_cls_)
        expected = (P - Y).sum(axis=0)
        _, _, grad_b = self.model._loss_and_gradients(self.X, self.y)
        np.testing.assert_allclose(grad_b, expected)
        self.assertFalse(np.allclose(grad_b, expected / len(self.y)))

    def test_fit_reduces_loss_and_separates_simple_binary_data(self):
        X = np.array(
            [
                [-2.0, -1.0],
                [-1.5, -0.5],
                [-1.0, -1.5],
                [1.0, 1.5],
                [1.5, 0.5],
                [2.0, 1.0],
            ]
        )
        y = np.array([0, 0, 0, 1, 1, 1])

        initial = SV.LogisticRegression(lr=0.5, epochs=0, l2=0.01).fit(X, y)
        initial_loss, _, _ = initial._loss_and_gradients(X, y)

        model = SV.LogisticRegression(lr=0.5, epochs=400, l2=0.01).fit(X, y)
        final_loss, _, _ = model._loss_and_gradients(X, y)

        self.assertLess(final_loss, initial_loss)
        self.assertGreaterEqual((model.predict(X) == y).mean(), 0.99)


if __name__ == "__main__":
    unittest.main()

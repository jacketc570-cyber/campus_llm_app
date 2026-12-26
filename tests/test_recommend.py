# -*- coding: utf-8 -*-
"""C19：SocialMF 社交正则方向与可复现性测试。"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import recommend as RC  # noqa: E402


def social_loss(P, W, alpha):
    diff = P[:, None, :] - P[None, :, :]
    return float(alpha * np.sum(W[:, :, None] * diff ** 2))


class TestSocialMFRegularization(unittest.TestCase):
    def test_social_regularizer_decreases_on_small_graph(self):
        R = np.zeros((3, 2))
        W = np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.5],
                [0.0, 0.5, 0.0],
            ]
        )
        before = RC.SocialMF(
            k=2, epochs=0, lr=0.05, lam=0.0, alpha=0.5, seed=11
        ).fit(R, W)
        after = RC.SocialMF(
            k=2, epochs=3, lr=0.05, lam=0.0, alpha=0.5, seed=11
        ).fit(R, W)
        self.assertLess(
            social_loss(after.P_, W, alpha=0.5),
            social_loss(before.P_, W, alpha=0.5),
        )

    def test_same_seed_is_reproducible(self):
        R = np.array(
            [
                [1, 0, 1],
                [0, 1, 0],
                [1, 1, 0],
                [0, 0, 1],
            ],
            dtype=float,
        )
        W = np.array(
            [
                [0.0, 0.8, 0.0, 0.3],
                [0.8, 0.0, 0.5, 0.0],
                [0.0, 0.5, 0.0, 0.2],
                [0.3, 0.0, 0.2, 0.0],
            ]
        )
        a = RC.SocialMF(k=3, epochs=5, seed=7).fit(R, W)
        b = RC.SocialMF(k=3, epochs=5, seed=7).fit(R, W)
        np.testing.assert_allclose(a.P_, b.P_)
        np.testing.assert_allclose(a.Q_, b.Q_)
        np.testing.assert_allclose(a.score(R), b.score(R))

    def test_zero_neighbor_user_has_finite_predictions(self):
        R = np.array([[1, 0], [0, 1]], dtype=float)
        W = np.zeros((2, 2))
        model = RC.SocialMF(k=2, epochs=2, seed=3).fit(R, W)
        self.assertTrue(np.isfinite(model.P_).all())
        self.assertTrue(np.isfinite(model.score(R)).all())


if __name__ == "__main__":
    unittest.main()
